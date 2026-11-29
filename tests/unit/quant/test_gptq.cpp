// GPTQ (quant/gptq.h) and the host linear algebra under it (quant/linalg.h): the Hessian product, the Cholesky factor
// and the products against plain loops; the LDL form against the paper's algorithm (an inverse of H, its upper
// Cholesky factor, the error of each column divided by its diagonal) on the same weights; round to nearest exactly
// when the inputs are uncorrelated; a lower objective than round to nearest when they are not.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "quant/gptq.h"
#include "quant/linalg.h"
#include "quant/quant.h"
#include "util/error.h"
#include "util/half.h"

using namespace xs;

namespace {

std::vector<float> random_values(size_t n, uint32_t seed, float range = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-range, range);
    std::vector<float> v(n);
    for (float& x : v)
        x = dist(rng);
    return v;
}

// Inputs [rows, cols] whose channels are correlated (each a mix of a few shared factors and noise) and of unequal
// scale (a few large ones, as a model's activations have): what makes GPTQ matter.
std::vector<float> correlated_inputs(int64_t rows, int64_t cols, uint32_t seed) {
    const std::vector<float> factors = random_values(static_cast<size_t>(rows * 4), seed);
    const std::vector<float> mix = random_values(static_cast<size_t>(4 * cols), seed + 1);
    const std::vector<float> noise = random_values(static_cast<size_t>(rows * cols), seed + 2, 0.3f);
    std::vector<float> x(static_cast<size_t>(rows * cols));
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t c = 0; c < cols; ++c) {
            float v = noise[static_cast<size_t>(t * cols + c)];
            for (int64_t f = 0; f < 4; ++f)
                v += factors[static_cast<size_t>(t * 4 + f)] * mix[static_cast<size_t>(f * cols + c)];
            x[static_cast<size_t>(t * cols + c)] = v * (c % 17 == 0 ? 8.0f : 1.0f);
        }
    }
    return x;
}

std::vector<float> hessian_of(const std::vector<float>& x, int64_t rows, int64_t cols) {
    std::vector<float> h(static_cast<size_t>(cols * cols), 0.0f);
    linalg::syrk_upper_add(x.data(), rows, cols, cols, h.data());
    linalg::mirror_upper(h.data(), cols);
    return h;
}

TensorView f32_view(const std::vector<float>& w, int64_t rows, int64_t cols) {
    return TensorView{DType::F32, {rows, cols}, w.data(), {}};
}

// The paper's GPTQ (IST-DASLab's reference code) in double: H damped by 1% of its mean diagonal, U = the upper
// Cholesky factor of H^-1, columns in order, a group's range from the updated weights at its first column, each
// column's error divided by U[c][c] and spread by U's row. Codes [rows, cols].
std::vector<uint8_t> paper_gptq(const std::vector<float>& w, int64_t rows, int64_t cols, const std::vector<float>& hf,
                                int64_t group, int64_t block) {
    const auto n = static_cast<size_t>(cols);
    std::vector<double> h(hf.begin(), hf.end());
    double mean = 0;
    for (size_t c = 0; c < n; ++c)
        mean += h[c * n + c];
    mean /= static_cast<double>(n);
    for (size_t c = 0; c < n; ++c)
        h[c * n + c] += 0.01 * mean;
    // H^-1 by Gauss-Jordan, then its upper Cholesky factor (H^-1 = U^T U).
    std::vector<double> inv(n * n, 0.0);
    for (size_t i = 0; i < n; ++i)
        inv[i * n + i] = 1;
    for (size_t i = 0; i < n; ++i) {
        const double p = h[i * n + i];
        for (size_t j = 0; j < n; ++j) {
            h[i * n + j] /= p;
            inv[i * n + j] /= p;
        }
        for (size_t k = 0; k < n; ++k) {
            if (k == i) continue;
            const double f = h[k * n + i];
            for (size_t j = 0; j < n; ++j) {
                h[k * n + j] -= f * h[i * n + j];
                inv[k * n + j] -= f * inv[i * n + j];
            }
        }
    }
    std::vector<double> u(n * n, 0.0);  // upper: inv = U^T U
    for (size_t i = 0; i < n; ++i) {
        double d = inv[i * n + i];
        for (size_t k = 0; k < i; ++k)
            d -= u[k * n + i] * u[k * n + i];
        u[i * n + i] = std::sqrt(d);
        for (size_t j = i + 1; j < n; ++j) {
            double s = inv[i * n + j];
            for (size_t k = 0; k < i; ++k)
                s -= u[k * n + i] * u[k * n + j];
            u[i * n + j] = s / u[i * n + i];
        }
    }
    std::vector<uint8_t> codes(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<double> x(w.begin() + r * cols, w.begin() + (r + 1) * cols);
        float bias = 0, scale = 0;
        for (int64_t b0 = 0; b0 < cols; b0 += block) {
            std::vector<double> err(static_cast<size_t>(block), 0.0);
            for (int64_t c = b0; c < b0 + block; ++c) {
                if (c % group == 0) {
                    const auto [lo, hi] = std::minmax_element(x.begin() + c, x.begin() + c + group);
                    bias = f16_to_f32(f32_to_f16(static_cast<float>(*lo)));
                    scale = f16_to_f32(f32_to_f16(static_cast<float>((*hi - *lo) / 15.0)));
                }
                const float v = static_cast<float>(x[static_cast<size_t>(c)]);
                const float code = scale > 0 ? std::clamp(std::round((v - bias) / scale), 0.0f, 15.0f) : 0.0f;
                codes[static_cast<size_t>(r * cols + c)] = static_cast<uint8_t>(code);
                const double e = (x[static_cast<size_t>(c)] - (scale * code + bias)) /
                                 u[static_cast<size_t>(c) * n + static_cast<size_t>(c)];
                err[static_cast<size_t>(c - b0)] = e;
                for (int64_t j = c + 1; j < b0 + block; ++j)
                    x[static_cast<size_t>(j)] -= e * u[static_cast<size_t>(c) * n + static_cast<size_t>(j)];
            }
            for (int64_t j = b0 + block; j < cols; ++j) {
                for (int64_t c = b0; c < b0 + block; ++c) {
                    x[static_cast<size_t>(j)] -=
                        err[static_cast<size_t>(c - b0)] * u[static_cast<size_t>(c) * n + static_cast<size_t>(j)];
                }
            }
        }
    }
    return codes;
}

uint8_t code_at(const quant::Quantized& q, int64_t r, int64_t c) {
    const uint8_t byte = q.codes[static_cast<size_t>((r * q.cols + c) / 2)];
    return c % 2 == 0 ? byte & 0x0F : byte >> 4;
}

}  // namespace

TEST_SUITE("quant") {
    TEST_CASE("linalg: x^T x, its Cholesky factor and products agree with plain loops, any size") {
        for (const int64_t n : {int64_t{5}, int64_t{70}, int64_t{200}}) {
            const int64_t rows = 3 * n + 7;
            const std::vector<float> x = random_values(static_cast<size_t>(rows * n), 7 + static_cast<uint32_t>(n));
            const std::vector<float> h = hessian_of(x, rows, n);
            double worst = 0;
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    double s = 0;
                    for (int64_t t = 0; t < rows; ++t)
                        s += static_cast<double>(x[t * n + i]) * x[t * n + j];
                    worst = std::max(worst, std::abs(s - h[static_cast<size_t>(i * n + j)]) / (1 + std::abs(s)));
                }
            }
            CHECK(worst < 1e-5);

            std::vector<double> a(h.begin(), h.end()), l = a;
            REQUIRE(linalg::cholesky_lower(l.data(), n));
            worst = 0;
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    if (j > i) CHECK(l[static_cast<size_t>(i * n + j)] == 0.0);
                    double s = 0;
                    for (int64_t k = 0; k <= std::min(i, j); ++k)
                        s += l[static_cast<size_t>(i * n + k)] * l[static_cast<size_t>(j * n + k)];
                    worst = std::max(worst, std::abs(s - a[static_cast<size_t>(i * n + j)]) /
                                                (1 + std::abs(a[static_cast<size_t>(i * n + j)])));
                }
            }
            CHECK(worst < 1e-9);

            const int64_t m = n + 3, k = n / 2 + 1;
            const std::vector<float> pa = random_values(static_cast<size_t>(m * k), 1),
                                     pb = random_values(static_cast<size_t>(k * n), 2);
            std::vector<float> c = random_values(static_cast<size_t>(m * n), 3), want = c;
            // Each sum in a double of its own: icpx 2026.2 at -O2 and above computes the same sum accumulated in place
            // (want[i * n + j] += ... over p) wrong, off by about the size of the values.
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    double sum = want[static_cast<size_t>(i * n + j)];
                    for (int64_t p = 0; p < k; ++p) {
                        sum += static_cast<double>(pa[static_cast<size_t>(i * k + p)]) *
                               pb[static_cast<size_t>(p * n + j)];
                    }
                    want[static_cast<size_t>(i * n + j)] = static_cast<float>(sum);
                }
            }
            linalg::gemm_add(pa.data(), k, pb.data(), n, c.data(), n, m, n, k);
            worst = 0;
            for (size_t i = 0; i < c.size(); ++i)
                worst = std::max(worst, static_cast<double>(std::abs(c[i] - want[i])));
            CHECK(worst < 1e-4);
        }
        std::vector<double> indefinite{1, 2, 2, 1};
        CHECK_FALSE(linalg::cholesky_lower(indefinite.data(), 2));
    }

    TEST_CASE("gptq: the LDL form gives the paper's codes; uncorrelated inputs give round to nearest exactly") {
        const int64_t rows = 24, cols = 128, group = 32;
        const std::vector<float> w = random_values(static_cast<size_t>(rows * cols), 3);
        const std::vector<float> x = correlated_inputs(512, cols, 9);
        const std::vector<float> h = hessian_of(x, 512, cols);
        quant::GptqOptions o;  // the paper's: columns in order, each group's minimum and maximum, 1% damping
        o.block = 64;
        o.act_order = false;
        o.range_search = false;
        o.damping = 0.01;
        const quant::GptqFactor f = quant::gptq_factor(h, cols, o);
        CHECK(f.damping == 0.01);
        quant::Quantized q = quant::allocate_q4({rows, cols}, group);
        quant::gptq_rows(f32_view(w, rows, cols), 0, rows, f, o, q);
        const std::vector<uint8_t> paper = paper_gptq(w, rows, cols, h, group, o.block);
        int64_t same = 0;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c)
                same += code_at(q, r, c) == paper[static_cast<size_t>(r * cols + c)];
        }
        MESSAGE("codes equal to the paper's algorithm: ", same, " of ", rows * cols);
        CHECK(same >= rows * cols * 995 / 1000);  // a target on a rounding boundary may land either side

        // A diagonal Hessian spreads nothing: round to nearest, byte for byte.
        std::vector<float> diag(static_cast<size_t>(cols * cols), 0.0f);
        for (int64_t c = 0; c < cols; ++c)
            diag[static_cast<size_t>(c * cols + c)] = 1.0f + static_cast<float>(c % 5);
        quant::Quantized d = quant::allocate_q4({rows, cols}, group);
        quant::gptq_rows(f32_view(w, rows, cols), 0, rows, quant::gptq_factor(diag, cols, o), o, d);
        const quant::Quantized rtn = quant::quantize(f32_view(w, rows, cols), DType::Q4, group);
        CHECK(d.codes == rtn.codes);
        CHECK(d.scales == rtn.scales);
        CHECK(d.biases == rtn.biases);
    }

    TEST_CASE("gptq: a lower objective than round to nearest, in order and by activation; an expert bank by rows") {
        const int64_t rows = 64, cols = 256;
        const std::vector<float> w = random_values(static_cast<size_t>(rows * cols), 4);
        const std::vector<float> x = correlated_inputs(1024, cols, 21);
        const std::vector<float> h = hessian_of(x, 1024, cols);
        const TensorView v = f32_view(w, rows, cols);
        for (const int64_t group : {int64_t{32}, int64_t{128}}) {
            const double rtn = quant::weighted_error(v, quant::quantize(v, DType::Q4, group), 0, rows, h);
            for (const bool act_order : {false, true}) {
                quant::GptqOptions o;
                o.act_order = act_order;
                quant::Quantized q = quant::allocate_q4({rows, cols}, group);
                quant::gptq_rows(v, 0, rows, quant::gptq_factor(h, cols, o), o, q);
                const double gptq = quant::weighted_error(v, q, 0, rows, h);
                MESSAGE("group ", group, std::string(act_order ? ", by activation" : ", in order"), ": objective ",
                        gptq / rtn, " of round to nearest's");
                CHECK(gptq < 0.75 * rtn);
            }
        }

        // A bank [2, 32, 256]: each expert's rows with a factor of its own; the rows of one expert do not touch the
        // other's.
        quant::Quantized bank = quant::allocate_q4({2, 32, cols}, 32);
        const TensorView bv{DType::F32, {2, 32, cols}, w.data(), {}};
        const quant::GptqFactor f = quant::gptq_factor(h, cols, {});
        quant::gptq_rows(bv, 0, 32, f, {}, bank);
        const auto first_half = bank.codes;
        quant::gptq_rows(bv, 32, 32, f, {}, bank);
        CHECK(std::equal(first_half.begin(), first_half.begin() + 32 * cols / 2, bank.codes.begin()));
        quant::Quantized whole = quant::allocate_q4({rows, cols}, 32);
        quant::gptq_rows(v, 0, rows, f, {}, whole);
        CHECK(whole.codes == bank.codes);

        CHECK_THROWS_WITH_AS(quant::gptq_factor(std::vector<float>(10), cols, {}), doctest::Contains("Hessian of 10"),
                             Error);
        quant::GptqOptions odd;
        odd.block = 48;
        CHECK_THROWS_WITH_AS(quant::gptq_rows(v, 0, rows, f, odd, whole), doctest::Contains("not whole groups"), Error);
    }
}

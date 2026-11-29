#include "quant/gptq.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "quant/linalg.h"
#include "util/error.h"
#include "util/half.h"
#include "util/parallel.h"

namespace xs::quant {

namespace {

// A q4 group's f16 bias and scale from the range [lo, hi], as quantize() rounds them; their float values.
struct Range {
    uint16_t bias16 = 0, scale16 = 0;
    float bias = 0, scale = 0;
};

Range q4_range(float lo, float hi) {
    Range r;
    r.bias16 = f32_to_f16(lo);
    r.scale16 = f32_to_f16((hi - lo) / 15.0f);
    r.bias = f16_to_f32(r.bias16);
    r.scale = f16_to_f32(r.scale16);
    XS_CHECK(std::isfinite(r.bias) && std::isfinite(r.scale), "gptq: a group's values are beyond the f16 range");
    return r;
}

uint8_t q4_code(float v, const Range& r) {
    return static_cast<uint8_t>(r.scale > 0.0f ? std::clamp(std::round((v - r.bias) / r.scale), 0.0f, 15.0f) : 0.0f);
}

// The range of x[0, n): its minimum and maximum, or with `weights` that range shrunk around its middle by the factor
// that rounds x with the least weighted error.
Range q4_range(const float* x, int64_t n, const float* weights) {
    float lo = x[0], hi = x[0];
    for (int64_t i = 1; i < n; ++i) {
        lo = std::min(lo, x[i]);
        hi = std::max(hi, x[i]);
    }
    if (weights == nullptr) return q4_range(lo, hi);
    const float mid = 0.5f * (lo + hi);
    Range best;
    double best_err = -1;
    for (const float f : {1.0f, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f}) {
        const Range r = q4_range(mid + (lo - mid) * f, mid + (hi - mid) * f);
        double err = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = (r.scale * static_cast<float>(q4_code(x[i], r)) + r.bias) - x[i];
            err += weights[i] * d * d;
        }
        if (best_err < 0 || err < best_err) {
            best_err = err;
            best = r;
        }
    }
    return best;
}

}  // namespace

GptqFactor gptq_factor(std::span<const float> hessian, int64_t cols, const GptqOptions& options) {
    XS_CHECK(cols > 0 && static_cast<int64_t>(hessian.size()) == cols * cols, "gptq: a Hessian of ", hessian.size(),
             " values for ", cols, " columns");
    GptqFactor f;
    f.cols = cols;
    f.order.resize(static_cast<size_t>(cols));
    std::iota(f.order.begin(), f.order.end(), 0);
    const auto diag = [&](int64_t c) { return hessian[static_cast<size_t>(c * cols + c)]; };
    if (options.act_order) {
        std::stable_sort(f.order.begin(), f.order.end(), [&](int32_t a, int32_t b) { return diag(a) > diag(b); });
    }
    f.diag.resize(static_cast<size_t>(cols));
    for (int64_t c = 0; c < cols; ++c)
        f.diag[static_cast<size_t>(c)] = std::max(diag(c), 0.0f);
    double mean = 0;
    for (int64_t c = 0; c < cols; ++c)
        mean += diag(c) > 0 ? diag(c) : 1.0;
    mean /= static_cast<double>(cols);

    // H in rounding order, reversed (row a is column order[cols - 1 - a]), so that its lower Cholesky factor L gives
    // the upper one of H: H = R R^T with R[i][k] = L[cols-1-i][cols-1-k].
    // Neither it nor U is cleared first: every entry read is written (a lower triangle, U's whole rows), in parallel,
    // where clearing gigabytes would take a thread a large share of the factorization's time.
    const std::unique_ptr<double[]> a(new double[static_cast<size_t>(cols * cols)]);
    for (double damping = options.damping;; damping *= 10) {
        XS_CHECK(damping <= 10.0, "gptq: the Hessian is not positive definite even damped");
        parallel_items((cols + 63) / 64, [&](int64_t block) {  // rows of a triangle: uneven, so taken as they free
            for (int64_t i = block * 64; i < std::min(cols, block * 64 + 64); ++i) {
                const auto hi = static_cast<int64_t>(f.order[static_cast<size_t>(cols - 1 - i)]);
                for (int64_t j = 0; j <= i; ++j) {
                    const auto hj = static_cast<int64_t>(f.order[static_cast<size_t>(cols - 1 - j)]);
                    double v = hessian[static_cast<size_t>(hi * cols + hj)];
                    if (i == j) v = (v > 0 ? v : 1.0) + damping * mean;  // a dead column: 1, as GPTQ sets it
                    a[static_cast<size_t>(i * cols + j)] = v;
                }
            }
        });
        if (linalg::cholesky_lower(a.get(), cols)) {
            f.damping = damping;
            break;
        }
    }
    // U = R diag(R)^-1 - I, strictly upper.
    std::vector<double> r_diag(static_cast<size_t>(cols));
    for (int64_t k = 0; k < cols; ++k)
        r_diag[static_cast<size_t>(k)] = a[static_cast<size_t>((cols - 1 - k) * (cols + 1))];
    f.u.reset(new float[static_cast<size_t>(cols * cols)]);
    parallel_items((cols + 63) / 64, [&](int64_t block) {
        for (int64_t i = block * 64; i < std::min(cols, block * 64 + 64); ++i) {
            std::fill(f.u.get() + i * cols, f.u.get() + i * cols + i + 1, 0.0f);
            const double* row = a.get() + (cols - 1 - i) * cols + (cols - 1);  // R[i][k] = row[-k]
            for (int64_t k = i + 1; k < cols; ++k) {
                const double r_ik = row[-k];
                const double r_kk = r_diag[static_cast<size_t>(k)];
                // Far from the diagonal the factor decays below float's normal range: a denormal operand slows
                // every product it enters many times over, and adds nothing.
                const double v = r_ik / r_kk;
                f.u[static_cast<size_t>(i * cols + k)] = std::abs(v) < 1e-20 ? 0.0f : static_cast<float>(v);
            }
        }
    });
    return f;
}

Quantized allocate_q4(const Dims& shape, int64_t group) {
    XS_CHECK(shape.size() >= 2, "gptq needs a weight of at least 2 dims, got ", dims_to_string(shape));
    Quantized q;
    q.format = DType::Q4;
    q.shape = shape;
    q.rows = matrix_rows(shape);
    q.cols = shape.back();
    q.group = group;
    if (const std::string why = unsupported_reason(DType::Q4, q.rows, q.cols, group); !why.empty()) fail("gptq: ", why);
    q.codes.assign(storage_bytes(DType::Q4, q.rows * q.cols), 0);
    q.scales.assign(static_cast<size_t>(q.rows * (q.cols / group)), 0);
    q.biases.assign(q.scales.size(), 0);
    return q;
}

void gptq_rows(const TensorView& w, int64_t first, int64_t count, const GptqFactor& factor, const GptqOptions& options,
               Quantized& q) {
    const int64_t cols = factor.cols;
    const int64_t group = q.group;
    const int64_t groups = cols / group;
    XS_CHECK(q.format == DType::Q4 && q.cols == cols && w.shape.back() == cols, "gptq: the weight has ", w.shape.back(),
             " columns, its factor ", cols, ", its storage ", q.cols);
    XS_CHECK(first >= 0 && count >= 0 && first + count <= q.rows, "gptq: rows ", first, " + ", count, " of ", q.rows);
    XS_CHECK(options.block > 0 && options.block % group == 0, "gptq: a block of ", options.block,
             " columns is not whole groups of ", group);
    const auto& order = factor.order;
    const float* u = factor.u.get();
    XS_CHECK(!options.range_search || static_cast<int64_t>(factor.diag.size()) == cols, "gptq: no diagonal to search");
    // A group's columns' weights in the range search (the group starts at column c, in order without act_order).
    const auto weights = [&](int64_t c) { return options.range_search ? factor.diag.data() + c : nullptr; };
    // A slice of rows at a time (memory), each block of columns over all its rows at once, a tile of rows a task: the
    // block's rows of U, which every row reads, stay in the shared cache while the rows go through it.
    constexpr int64_t kTile = 8;
    const int64_t slice = std::max<int64_t>(kTile, ((int64_t{1} << 26) / cols) / kTile * kTile);
    // The weight as stored and in rounding order, the targets: written whole before they are read, so not cleared.
    const size_t buffer = static_cast<size_t>(std::min(slice, count) * cols);
    const std::unique_ptr<float[]> natural(new float[buffer]), wp(new float[buffer]), t(new float[buffer]);
    std::vector<float> e;  // the errors of a block's columns
    std::vector<Range> ranges;
    for (int64_t s0 = first; s0 < first + count; s0 += slice) {
        const int64_t n = std::min(slice, first + count - s0);
        ranges.assign(static_cast<size_t>(n * groups), Range{});
        e.resize(static_cast<size_t>(n * options.block));
        parallel_ranges(n, [&](int64_t a, int64_t b) {
            read_rows(w, s0 + a, b - a, natural.get() + a * cols);
            for (int64_t r = a; r < b; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    wp[static_cast<size_t>(r * cols + c)] = natural[static_cast<size_t>(r * cols + order[c])];
                }
                std::copy(wp.get() + r * cols, wp.get() + (r + 1) * cols, t.get() + r * cols);
                if (!options.act_order) continue;
                for (int64_t g = 0; g < groups; ++g) {
                    ranges[static_cast<size_t>(r * groups + g)] =
                        q4_range(&natural[static_cast<size_t>(r * cols + g * group)], group, weights(g * group));
                }
            }
        });
        for (int64_t i1 = 0; i1 < cols; i1 += options.block) {
            const int64_t i2 = std::min(cols, i1 + options.block);
            parallel_items((n + kTile - 1) / kTile, [&](int64_t tile) {
                const int64_t ra = tile * kTile, rb = std::min(n, ra + kTile);
                std::vector<float> ahead(static_cast<size_t>(group)), current(static_cast<size_t>(group));
                for (int64_t r = ra; r < rb; ++r) {
                    float* tr = &t[static_cast<size_t>(r * cols)];
                    const float* wr = &wp[static_cast<size_t>(r * cols)];
                    uint8_t* codes = q.codes.data() + (s0 + r) * cols / 2;
                    for (int64_t c = i1; c < i2; ++c) {
                        const int64_t orig = order[static_cast<size_t>(c)];
                        Range& range = ranges[static_cast<size_t>(r * groups + orig / group)];
                        if (!options.act_order && orig % group == 0) {
                            // The paper takes a group's range from its columns as GPTQ has updated them so far: the
                            // targets here hold only the updates their own turn will have, the rest of the optimal
                            // update is (t - w) (I + U_gg)^-1 over the group's block of U, unit upper triangular.
                            for (int64_t j = 0; j < group; ++j) {
                                float y = tr[c + j] - wr[c + j];
                                for (int64_t i = 0; i < j; ++i)
                                    y -= ahead[static_cast<size_t>(i)] * u[(c + i) * cols + c + j];
                                ahead[static_cast<size_t>(j)] = y;
                                current[static_cast<size_t>(j)] = wr[c + j] + y;
                            }
                            range = q4_range(current.data(), group, weights(c));
                        }
                        const uint8_t code = q4_code(tr[c], range);
                        codes[orig / 2] = static_cast<uint8_t>(orig % 2 == 0 ? (codes[orig / 2] & 0xF0) | code
                                                                             : (codes[orig / 2] & 0x0F) | (code << 4));
                        const float err = wr[c] - (range.scale * static_cast<float>(code) + range.bias);
                        e[static_cast<size_t>(r * options.block + (c - i1))] = err;
                        const float* uc = u + c * cols;
                        for (int64_t j = c + 1; j < i2; ++j)
                            tr[j] += err * uc[j];
                    }
                }
                linalg::gemm_add_serial(e.data() + ra * options.block, options.block, u + i1 * cols + i2, cols,
                                        t.get() + ra * cols + i2, cols, rb - ra, cols - i2, i2 - i1);
            });
        }
        for (int64_t r = 0; r < n; ++r) {
            for (int64_t g = 0; g < groups; ++g) {
                const Range& range = ranges[static_cast<size_t>(r * groups + g)];
                q.scales[static_cast<size_t>((s0 + r) * groups + g)] = range.scale16;
                q.biases[static_cast<size_t>((s0 + r) * groups + g)] = range.bias16;
            }
        }
    }
}

double weighted_error(const TensorView& w, const Quantized& q, int64_t first, int64_t count,
                      std::span<const float> hessian) {
    const int64_t cols = q.cols;
    XS_CHECK(static_cast<int64_t>(hessian.size()) == cols * cols, "weighted_error: a Hessian of ", hessian.size(),
             " values for ", cols, " columns");
    const TensorView v = q.view();
    std::vector<float> ref(static_cast<size_t>(cols)), deq(static_cast<size_t>(cols)), d(static_cast<size_t>(cols));
    double total = 0;
    for (int64_t r = first; r < first + count; ++r) {  // a row at a time, its product with H over every thread
        read_rows(w, r, 1, ref.data());
        dequantize_rows(v, r, 1, deq.data());
        for (int64_t c = 0; c < cols; ++c)
            d[static_cast<size_t>(c)] = deq[static_cast<size_t>(c)] - ref[static_cast<size_t>(c)];
        std::vector<double> part(static_cast<size_t>(detail::pool_threads()), 0.0);
        const int64_t per = (cols + static_cast<int64_t>(part.size()) - 1) / static_cast<int64_t>(part.size());
        parallel_items(static_cast<int64_t>(part.size()), [&](int64_t t) {
            double s = 0;
            for (int64_t a = t * per; a < std::min(cols, (t + 1) * per); ++a) {
                const float* h = hessian.data() + a * cols;
                float hd = 0;  // in float, so it vectorizes; a row of H times d stays well inside its range
                for (int64_t b = 0; b < cols; ++b)
                    hd += h[b] * d[static_cast<size_t>(b)];
                s += static_cast<double>(d[static_cast<size_t>(a)]) * hd;
            }
            part[static_cast<size_t>(t)] = s;
        });
        total += std::accumulate(part.begin(), part.end(), 0.0);
    }
    return total;
}

}  // namespace xs::quant

// A q8 head's argmax in two stages (TwoStageHead, sycl_head.h): a q4 copy of the head gives every row's logit and a
// bound above the q8 head's logit there (the copy's error per group of 32 columns times the group's |x|, and the
// rounding of both products), the 1,023 columns of the largest bounds are rescored with the q8 head's own row loop
// (gemv_quant_t's, so their logits are the bits the q8 head gives them), and the best of them is the q8 head's argmax
// when it lies above the 1,024th bound: every other column's q8 logit is below that bound. Else the row is not
// certified (`ok` 0) and the caller runs the q8 head.

#include <cmath>
#include <cstdint>
#include <limits>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_onemkl.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"
#include "backend/sycl/head/sycl_head.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

constexpr int64_t kGroup = 32;               // columns a group, of the q8 head and of its copy
constexpr int kGroupsPerLane = 32;           // a row's groups a lane holds while making the copy (K up to 16,384)
constexpr int kRescored = kTwoStageTop - 1;  // columns rescored; the next one's bound is the certificate's
constexpr int kRowsPerGroup = 16;            // rows a work-group makes the copy of, a sub-group each

int64_t groups_of(int64_t k) { return k / kGroup; }

struct Layout {
    size_t codes, scales, biases, err, rows, total;
};
Layout layout(int64_t n, int64_t k) {
    const auto g = static_cast<size_t>(n * groups_of(k));
    Layout l{};
    l.codes = 0;
    l.scales = align_up(static_cast<size_t>(n * k / 2));
    l.biases = l.scales + align_up(g * sizeof(half));
    l.err = l.biases + align_up(g * sizeof(half));
    l.rows = l.err + align_up(g);
    l.total = l.rows + align_up(static_cast<size_t>(n) * 2 * sizeof(float));
    return l;
}

// The scratch of a call: each x row's group sums of |x| and its |x| (groups + 1 floats), the bounds [m, n], the
// selection's values and ids [m, kTwoStageTop] and its own scratch, the rescored logits [m, kRescored].
struct Scratch {
    size_t xg, ub, top_v, top_i, l8, select, total;
};
Scratch scratch_layout(int64_t m, int64_t n, int64_t k) {
    Scratch s{};
    s.xg = 0;
    s.ub = align_up(static_cast<size_t>(m * (groups_of(k) + 1)) * sizeof(float));
    s.top_v = s.ub + align_up(static_cast<size_t>(m * n) * sizeof(float));
    s.top_i = s.top_v + align_up(static_cast<size_t>(m * kTwoStageTop) * sizeof(float));
    s.l8 = s.top_i + align_up(static_cast<size_t>(m * kTwoStageTop) * sizeof(int32_t));
    s.select = s.l8 + align_up(static_cast<size_t>(m * kRescored) * sizeof(float));
    s.total = s.select + candidates_scratch(m, n);
    return s;
}

// The order-preserving bits of a value (NaN the lowest) over the inverted index: one unsigned order, the larger value
// first, the lower index among equals.
inline uint64_t pick_key(float v, int64_t index) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    const uint32_t o = v != v ? 0u : (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(o) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(index));
}

// The bound's rounding allowance: how far a computed dot product of K terms in these kernels' orders can be from the
// exact one, over (largest |w|) |x|_1 (a sum of at most 64 + K / 64 additions deep, with the q4 copy's form
// 16 s (u . x) + (b - 16 s) sum(x) at most 8 times the magnitudes of its terms).
inline float rounding_allowance(int64_t k) {
    return static_cast<float>(8.0 * (64.0 + static_cast<double>(k) / 64.0) * std::ldexp(1.0, -24));
}

// UB[r][j] for M rows of x: row j of the q4 copy against x (gemv_quant_t's row loop over the whole K), plus the bound.
template <int M>
void bounded_gemv(sycl::queue& q, const float* x, const TwoStageHead& h, const float* xg, float* ub, int64_t n,
                  int64_t k) {
    using Shape = QuantGemvShape<true, M>;
    constexpr int R = Shape::kRows;
    const int64_t groups = groups_of(k);
    const int64_t wgs = ceil_div(n, kQSgPerWg * R);
    const QuantWeight w = h.q4;
    const uint8_t* err = h.err;
    const float* rows_info = h.rows;
    const float allowance = rounding_allowance(k);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(wgs * kQSgPerWg * kSubGroup), kQSgPerWg * kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t row0 = (static_cast<int64_t>(it.get_group(0)) * kQSgPerWg + sg.get_group_linear_id()) * R;
        int64_t rows[R];
        for (int r = 0; r < R; ++r) rows[r] = sycl::min<int64_t>(row0 + r, n - 1);
        const float* xs[M];
        for (int mm = 0; mm < M; ++mm) xs[mm] = x + mm * k;
        float acc[R][M] = {};
        quant_rows_dot<QuantCode::Q4, false, M, R, Shape::kBytes>(w, rows, xs, lane, k, 0, k, acc);
        float bound[R][M] = {};
        for (int64_t g = lane; g < groups; g += kSubGroup) {
            for (int r = 0; r < R; ++r) {
                const auto e = static_cast<float>(err[rows[r] * groups + g]);
                for (int mm = 0; mm < M; ++mm) bound[r][mm] += e * xg[mm * (groups + 1) + g];
            }
        }
        for (int r = 0; r < R; ++r) {
            const float e_max = rows_info[rows[r] * 2], w_max = rows_info[rows[r] * 2 + 1];
            for (int mm = 0; mm < M; ++mm) {
                const float l4 = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                const float b = sycl::reduce_over_group(sg, bound[r][mm], sycl::plus<float>());
                if (lane != 0 || row0 + r >= n) continue;
                const float norm = xg[mm * (groups + 1) + groups];
                // e_max / 255 per unit of err, sums of positive terms rounded at most 2^-16 down over all
                const float slack = allowance * (w_max + e_max) * norm + 0x1p-20f * sycl::fabs(l4);
                ub[mm * n + row0 + r] = l4 + (b * (e_max / 255.0f) * (1.0f + 0x1p-16f) + slack) * (1.0f + 0x1p-20f);
            }
        }
    });
}

// The q8 logits of the rescored columns: gemv_quant_t's row loop of a q8 weight at one x row, two rows a sub-group.
void rescore(sycl::queue& q, const float* x, const QuantWeight& w8, const int32_t* ids, float* l8, int64_t m,
             int64_t k) {
    using Shape = QuantGemvShape<false, 1>;
    constexpr int R = Shape::kRows;
    const int64_t pairs = ceil_div(kRescored, R);
    const int64_t wgs = ceil_div(pairs, kQSgPerWg);
    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(wgs * kQSgPerWg * kSubGroup)},
                                           {1, static_cast<size_t>(kQSgPerWg * kSubGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int64_t c0 = (static_cast<int64_t>(it.get_group(1)) * kQSgPerWg + sg.get_group_linear_id()) * R;
        if (c0 >= kRescored) return;
        int64_t rows[R];
        for (int r = 0; r < R; ++r)
            rows[r] = ids[mm * kTwoStageTop + sycl::min<int64_t>(c0 + r, int64_t{kRescored} - 1)];
        const float* xs[1] = {x + mm * k};
        float acc[R][1] = {};
        quant_rows_dot<QuantCode::Q8, false, 1, R, Shape::kBytes>(w8, rows, xs, lane, k, 0, k, acc);
        for (int r = 0; r < R; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && c0 + r < kRescored) l8[mm * kRescored + c0 + r] = sum;
        }
    });
}

}  // namespace

size_t two_stage_head_bytes(int64_t n, int64_t k) { return layout(n, k).total; }

bool two_stage_head_fits(const QuantWeight& w8, int64_t n, int64_t k) {
    return w8.block == nullptr && !w8.q4 && w8.input_scales == nullptr && w8.group == kGroup && k % kGroup == 0 &&
           groups_of(k) <= static_cast<int64_t>(kSubGroup) * kGroupsPerLane && n >= kTwoStageMinRows &&
           candidates_fit(n, kTwoStageTop) && n < std::numeric_limits<int32_t>::max();
}

void two_stage_head_make(sycl::queue& q, const QuantWeight& w8, int64_t n, int64_t k, void* storage,
                         TwoStageHead& h) {
    XS_CHECK(two_stage_head_fits(w8, n, k), "sycl two-stage head: a q8 weight of ", n, " x ", k, " it does not take");
    const Layout l = layout(n, k);
    char* base = static_cast<char*>(storage);
    auto* codes = reinterpret_cast<uint8_t*>(base + l.codes);
    auto* scales = reinterpret_cast<half*>(base + l.scales);
    auto* biases = reinterpret_cast<half*>(base + l.biases);
    auto* err = reinterpret_cast<uint8_t*>(base + l.err);
    auto* rows_info = reinterpret_cast<float*>(base + l.rows);
    h.q4 = QuantWeight{true, codes, scales, biases, nullptr, kGroup, nullptr};
    h.err = err;
    h.rows = rows_info;
    h.n = n;
    h.k = k;
    const int64_t groups = groups_of(k);
    const QuantWeight w = w8;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(ceil_div(n, kRowsPerGroup) * kRowsPerGroup * kSubGroup),
                                           static_cast<size_t>(kRowsPerGroup * kSubGroup)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t j = static_cast<int64_t>(it.get_group(0)) * kRowsPerGroup + sg.get_group_linear_id();
        if (j >= n) return;
        // Each of the lane's groups: the q8 values (exact in f32: an f16 scale times a code of 8 bits), the q4 copy
        // rounded to nearest against its f16 scale and bias, its largest error in f64.
        double e[kGroupsPerLane];
        double e_max = 0.0;
        float w_max = 0.0f;
        for (int i = 0; i < kGroupsPerLane; ++i) {
            e[i] = 0.0;
            const int64_t g = lane + static_cast<int64_t>(i) * kSubGroup;
            if (g >= groups) continue;
            const auto s8 = static_cast<float>(w.scales[j * groups + g]);
            float v[kGroup];
            float lo = std::numeric_limits<float>::infinity(), hi = -lo;
            for (int c = 0; c < kGroup; ++c) {
                v[c] = s8 * static_cast<float>(static_cast<int8_t>(w.codes[j * k + g * kGroup + c]));
                lo = sycl::fmin(lo, v[c]);
                hi = sycl::fmax(hi, v[c]);
                w_max = sycl::fmax(w_max, sycl::fabs(v[c]));
            }
            const half s4h = static_cast<half>((hi - lo) / 15.0f), b4h = static_cast<half>(lo);
            const auto s4 = static_cast<float>(s4h), b4 = static_cast<float>(b4h);
            uint8_t packed[kGroup / 2];
            for (int c = 0; c < kGroup; ++c) {
                const float qc = s4 > 0.0f ? sycl::clamp(sycl::rint((v[c] - b4) / s4), 0.0f, 15.0f) : 0.0f;
                const double recon = static_cast<double>(s4) * qc + static_cast<double>(b4);
                e[i] = sycl::fmax(e[i], sycl::fabs(static_cast<double>(v[c]) - recon));
                const auto code = static_cast<uint8_t>(qc);
                if (c % 2 == 0) {
                    packed[c / 2] = code;
                } else {
                    packed[c / 2] = static_cast<uint8_t>(packed[c / 2] | (code << 4));
                }
            }
            for (int c = 0; c < kGroup / 2; ++c) codes[j * (k / 2) + g * (kGroup / 2) + c] = packed[c];
            scales[j * groups + g] = s4h;
            biases[j * groups + g] = b4h;
            e_max = sycl::fmax(e_max, e[i]);
        }
        e_max = sycl::reduce_over_group(sg, e_max, sycl::maximum<double>());
        w_max = sycl::reduce_over_group(sg, w_max, sycl::maximum<float>());
        // The row's largest error as an f32 at or above it, each group's as 255ths of it rounded up.
        float e_row = static_cast<float>(e_max);
        if (static_cast<double>(e_row) < e_max) e_row = sycl::nextafter(e_row, std::numeric_limits<float>::infinity());
        for (int i = 0; i < kGroupsPerLane; ++i) {
            const int64_t g = lane + static_cast<int64_t>(i) * kSubGroup;
            if (g >= groups) continue;
            const double units = e_row > 0.0f ? sycl::ceil(e[i] / static_cast<double>(e_row) * 255.0) : 0.0;
            err[j * groups + g] = static_cast<uint8_t>(sycl::fmin(units, 255.0));
        }
        if (lane == 0) {
            rows_info[j * 2] = e_row;
            rows_info[j * 2 + 1] = w_max;
        }
    });
}

size_t two_stage_head_scratch(int64_t m, int64_t n, int64_t k) { return scratch_layout(m, n, k).total; }

void two_stage_head_argmax(sycl::queue& q, const float* x, const QuantWeight& w8, const TwoStageHead& h, int64_t m,
                           float* values, int32_t* indices, int32_t* ok, void* scratch) {
    const int64_t n = h.n, k = h.k, groups = groups_of(k);
    XS_CHECK(m >= 1 && m <= kTwoStageMaxRows, "sycl two-stage head: ", m, " rows (1 to ", kTwoStageMaxRows, ")");
    XS_CHECK(scratch != nullptr && reinterpret_cast<uintptr_t>(scratch) % 64 == 0, "sycl two-stage head: no scratch");
    const Scratch s = scratch_layout(m, n, k);
    char* base = static_cast<char*>(scratch);
    auto* xg = reinterpret_cast<float*>(base + s.xg);
    auto* ub = reinterpret_cast<float*>(base + s.ub);
    auto* top_v = reinterpret_cast<float*>(base + s.top_v);
    auto* top_i = reinterpret_cast<int32_t*>(base + s.top_i);
    auto* l8 = reinterpret_cast<float*>(base + s.l8);
    // Each x row's |x| by group and over the row (the groups' in order), an f32 sum of 32 at most 2^-16 below.
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(m * kSubGroup), kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const float* xr = x + mm * k;
        float total = 0.0f;
        for (int64_t g0 = 0; g0 < groups; g0 += kSubGroup) {
            const int64_t g = g0 + lane;
            float sum = 0.0f;
            if (g < groups) {
                for (int c = 0; c < kGroup; ++c) sum += sycl::fabs(xr[g * kGroup + c]);
                xg[mm * (groups + 1) + g] = sum;
            }
            total += sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        }
        if (lane == 0) xg[mm * (groups + 1) + groups] = total * (1.0f + 0x1p-16f);
    });
    m == 1 ? bounded_gemv<1>(q, x, h, xg, ub, n, k) : bounded_gemv<2>(q, x, h, xg, ub, n, k);
    topk_select(q, ub, top_v, top_i, m, n, kTwoStageTop, base + s.select);
    rescore(q, x, w8, top_i, l8, m, k);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(m * 256), 256), [=](sycl::nd_item<1> it) {
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        uint64_t best = 0;
        for (int64_t c = lid; c < kRescored; c += 256) {
            const uint64_t key = pick_key(l8[mm * kRescored + c], top_i[mm * kTwoStageTop + c]);
            best = key > best ? key : best;
        }
        best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        if (lid != 0) return;
        const int64_t at = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
        const auto o = static_cast<uint32_t>(best >> 32);  // the value's bits back from its order
        const float value = sycl::bit_cast<float>((o & 0x80000000u) != 0 ? (o & 0x7FFFFFFFu) : ~o);
        values[mm] = value;
        indices[mm] = static_cast<int32_t>(at);
        ok[mm] = value > top_v[mm * kTwoStageTop + kRescored] ? 1 : 0;  // above every other column's bound
    });
}

}  // namespace xs::sycl_be

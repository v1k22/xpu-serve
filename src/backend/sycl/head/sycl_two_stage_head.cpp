// A q8 head's argmax in two stages (TwoStageHead, sycl_head.h), optimized via xpu-serve Kernel Lab
// (k24_two_stage_head): single-pass fused Q4+error bounded GEMV (8 rows/sub-group, computing both upper and lower
// bounds in one K-pass and tracking max lower bound via atomic max), compact candidate gather (ub >= max_lb),
// sparse Q8 rescore, and certified exact argmax (with ok=0 fallback when candidates exceed cap).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_onemkl.h"
#include "backend/sycl/head/sycl_head.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

constexpr int64_t kGroup = 32;        // columns a group, of the q8 head and of its copy
constexpr int kGroupsPerLane = 32;    // a row's groups a lane holds while making the copy (K up to 16,384)
constexpr int kRowsPerGroup = 16;     // rows a work-group makes the copy of, a sub-group each
constexpr int64_t kCandCap = 16384;   // max survivors rescored before falling back to full q8 head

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

struct Scratch {
    size_t xg, ub, seed, thr, cnt, cand, l8, total;
    int64_t cap;
};
Scratch scratch_layout(int64_t m, int64_t n, int64_t k) {
    Scratch s{};
    s.cap = std::min<int64_t>(n, kCandCap);
    s.xg = 0;
    s.ub = align_up(static_cast<size_t>(m * (groups_of(k) + 1)) * sizeof(float));
    s.seed = s.ub + align_up(static_cast<size_t>(m * n) * sizeof(uint32_t));
    s.thr = s.seed + 64;
    s.cnt = s.thr + 64;
    s.cand = s.cnt + 64;
    s.l8 = s.cand + align_up(static_cast<size_t>(m * s.cap) * sizeof(int32_t));
    s.total = s.l8 + align_up(static_cast<size_t>(m * s.cap) * sizeof(float));
    return s;
}

inline uint32_t ordered_f32(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    if (v != v) return 0u;
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

inline float from_ordered_f32(uint32_t o) {
    return sycl::bit_cast<float>((o & 0x80000000u) != 0 ? (o & 0x7FFFFFFFu) : ~o);
}

// Order-preserving bits of a value (NaN lowest) over inverted index: larger value first, lower index on ties.
inline uint64_t pick_key(float v, int32_t index) {
    return (static_cast<uint64_t>(ordered_f32(v)) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(index));
}

inline float q4_unit(uint32_t word, int j) {
    const uint32_t m = (4 * j <= 19) ? (word << (19 - 4 * j)) : (word >> (4 * j - 19));
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

inline float rounding_allowance(int64_t k) {
    return static_cast<float>(8.0 * (64.0 + static_cast<double>(k) / 64.0) * std::ldexp(1.0, -24));
}

template <int M, int kRows>
void fused_bounded_gemv(sycl::queue& q, const float* __restrict__ x, const TwoStageHead& h,
                        const float* __restrict__ xg, uint32_t* __restrict__ ub_ord, uint64_t* __restrict__ seed,
                        int64_t n, int64_t k) {
    constexpr int kSgPerWg = 8;
    const int64_t groups = groups_of(k);
    const int64_t row_bytes = k / 2;
    const int64_t wgs = ceil_div(n, static_cast<int64_t>(kSgPerWg) * kRows);
    const float allowance = rounding_allowance(k);
    const uint8_t* __restrict__ q4_codes = h.q4.codes;
    const half* __restrict__ q4_scales = h.q4.scales;
    const half* __restrict__ q4_biases = h.q4.biases;
    const uint8_t* __restrict__ err = h.err;
    const float* __restrict__ rows_info = h.rows;

    syclex::nd_launch(q,
                      sycl::nd_range<1>(static_cast<size_t>(wgs * kSgPerWg * kSubGroup),
                                        static_cast<size_t>(kSgPerWg * kSubGroup)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t row0 = (static_cast<int64_t>(it.get_group(0)) * kSgPerWg + sg.get_group_linear_id()) * kRows;
        int64_t rows[kRows];
        for (int r = 0; r < kRows; ++r) rows[r] = sycl::min<int64_t>(row0 + r, n - 1);

        float acc[kRows][M] = {};
        float bnd[kRows][M] = {};

        for (int64_t g = lane; g < groups; g += kSubGroup) {
            const int64_t k0 = g * kGroup;
            float xv[M][kGroup];
            float xsum[M];
            float xgn[M];
#pragma unroll
            for (int mm = 0; mm < M; ++mm) {
                const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + mm * k + k0);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const sycl::vec<float, 4> v = xp[i];
                    xv[mm][4 * i + 0] = v[0];
                    xv[mm][4 * i + 1] = v[1];
                    xv[mm][4 * i + 2] = v[2];
                    xv[mm][4 * i + 3] = v[3];
                    s += (v[0] + v[1]) + (v[2] + v[3]);
                }
                xsum[mm] = s;
                xgn[mm] = xg[mm * (groups + 1) + g];
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
                    q4_codes + rows[r] * row_bytes + g * (kGroup / 2));
                const float sc = static_cast<float>(q4_scales[rows[r] * groups + g]);
                const float bi = static_cast<float>(q4_biases[rows[r] * groups + g]);
                const float er = static_cast<float>(err[rows[r] * groups + g]);
#pragma unroll
                for (int mm = 0; mm < M; ++mm) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = c[i];
#pragma unroll
                        for (int j = 0; j < 8; ++j) dot = sycl::fma(q4_unit(u, j), xv[mm][8 * i + j], dot);
                    }
                    acc[r][mm] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum[mm], acc[r][mm]));
                    bnd[r][mm] = sycl::fma(er, xgn[mm], bnd[r][mm]);
                }
            }
        }

        uint64_t best_l4[M];
#pragma unroll
        for (int mm = 0; mm < M; ++mm) best_l4[mm] = 0u;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float e_max = rows_info[rows[r] * 2];
            const float w_max = rows_info[rows[r] * 2 + 1];
#pragma unroll
            for (int mm = 0; mm < M; ++mm) {
                const float l4 = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                const float b = sycl::reduce_over_group(sg, bnd[r][mm], sycl::plus<float>());
                if (lane == 0 && row0 + r < n) {
                    const float norm = xg[mm * (groups + 1) + groups];
                    const float slack = allowance * (w_max + e_max) * norm + 0x1p-20f * sycl::fabs(l4);
                    const float d = (b * (e_max / 255.0f) * (1.0f + 0x1p-16f) + slack) * (1.0f + 0x1p-20f);
                    ub_ord[mm * n + row0 + r] = ordered_f32(l4 + d);
                    const uint64_t key = pick_key(l4, static_cast<int32_t>(row0 + r));
                    if (key > best_l4[mm]) best_l4[mm] = key;
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            const uint64_t m = sycl::reduce_over_group(it.get_group(), best_l4[mm], sycl::maximum<uint64_t>());
            if (it.get_local_id(0) == 0 && m > 0u) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(seed[mm])
                    .fetch_max(m);
            }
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
    auto* ub_ord = reinterpret_cast<uint32_t*>(base + s.ub);
    auto* seed = reinterpret_cast<uint64_t*>(base + s.seed);
    auto* thr = reinterpret_cast<uint32_t*>(base + s.thr);
    auto* cnt = reinterpret_cast<uint32_t*>(base + s.cnt);
    auto* cand = reinterpret_cast<int32_t*>(base + s.cand);
    auto* l8 = reinterpret_cast<float*>(base + s.l8);
    const int64_t cap = s.cap;

    // Stage 0: group |x|_1 sums + init atomic seed/threshold/counter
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
        if (lane == 0) {
            xg[mm * (groups + 1) + groups] = total * (1.0f + 0x1p-16f);
            seed[mm] = 0u;
            thr[mm] = 0u;
            cnt[mm] = 0u;
        }
    });

    // Stage 1: Fused 8-row/SG bounded Q4 GEMV + track argmax(l4) seed row
    if (m == 1) {
        fused_bounded_gemv<1, 8>(q, x, h, xg, ub_ord, seed, n, k);
    } else {
        fused_bounded_gemv<2, 8>(q, x, h, xg, ub_ord, seed, n, k);
    }

    // Stage 1b: Evaluate exact Q8 logit of argmax(l4) seed row -> tight certified lower bound thr[mm] = l8(seed)
    {
        const auto* w8_codes = reinterpret_cast<const int8_t*>(w8.codes);
        const half* w8_scales = w8.scales;
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(m * kSubGroup), kSubGroup),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const auto mm = static_cast<int64_t>(it.get_group(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const uint64_t sk = seed[mm];
            const int64_t j = sk != 0u ? static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(sk)) : 0;
            const float* xr = x + mm * k;
            const int8_t* wr = w8_codes + j * k;
            const half* sr = w8_scales + j * groups;
            float acc = 0.0f;
            for (int64_t k0 = static_cast<int64_t>(lane) * 16; k0 < k; k0 += kSubGroup * 16) {
                const float sc = static_cast<float>(sr[k0 >> 5]);
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + k0);
                const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr + k0);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = c[i];
                    const sycl::vec<float, 4> xv = xp[i];
                    dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), xv[0], dot);
                    dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), xv[1], dot);
                    dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv[2], dot);
                    dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), xv[3], dot);
                }
                acc = sycl::fma(sc, dot, acc);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) thr[mm] = ordered_f32(acc);
        });
    }

    // Stage 2: Gather rows whose upper bound >= max lower bound
    {
        const int64_t total = m * n;
        const int64_t gsz = ceil_div(total, 256) * 256;
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(gsz), 256), [=](sycl::nd_item<1> it) {
            const auto idx = static_cast<int64_t>(it.get_global_id(0));
            if (idx >= total) return;
            const int64_t mm = idx / n;
            const int64_t j = idx - mm * n;
            if (ub_ord[idx] >= thr[mm]) {
                const uint32_t pos =
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(cnt[mm])
                        .fetch_add(1u);
                if (pos < static_cast<uint32_t>(cap)) cand[mm * cap + pos] = static_cast<int32_t>(j);
            }
        });
    }

    // Stage 3: Sparse Q8 rescore of surviving candidates
    {
        constexpr int kResSgPerWg = 8;
        constexpr int kResWgs = 64;
        const auto* w8_codes = reinterpret_cast<const int8_t*>(w8.codes);
        const half* w8_scales = w8.scales;
        syclex::nd_launch(q,
                          sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(kResWgs * kResSgPerWg * kSubGroup)},
                                            {1, static_cast<size_t>(kResSgPerWg * kSubGroup)}),
                          [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const auto mm = static_cast<int64_t>(it.get_group(0));
            const int64_t sgid = static_cast<int64_t>(it.get_group(1)) * kResSgPerWg + sg.get_group_linear_id();
            const int64_t nsg = static_cast<int64_t>(kResWgs) * kResSgPerWg;
            const int64_t raw_cnt = static_cast<int64_t>(cnt[mm]);
            if (raw_cnt == 0 || raw_cnt > cap) return;
            const float* xr = x + mm * k;
            for (int64_t ci = sgid; ci < raw_cnt; ci += nsg) {
                const int64_t j = cand[mm * cap + ci];
                const int8_t* wr = w8_codes + j * k;
                const half* sr = w8_scales + j * groups;
                float acc = 0.0f;
                for (int64_t k0 = static_cast<int64_t>(lane) * 16; k0 < k; k0 += kSubGroup * 16) {
                    const float sc = static_cast<float>(sr[k0 >> 5]);
                    const auto c = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + k0);
                    const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr + k0);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = c[i];
                        const sycl::vec<float, 4> xv = xp[i];
                        dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u & 0xFFu)), xv[0], dot);
                        dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)), xv[1], dot);
                        dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv[2], dot);
                        dot = sycl::fma(static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)), xv[3], dot);
                    }
                    acc = sycl::fma(sc, dot, acc);
                }
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) l8[mm * cap + ci] = acc;
            }
        });
    }

    // Stage 4: Certified argmax reduction
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(m * 256), 256), [=](sycl::nd_item<1> it) {
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        const int64_t raw_cnt = static_cast<int64_t>(cnt[mm]);
        const bool cert = raw_cnt > 0 && raw_cnt <= cap;
        uint64_t best = 0;
        if (cert) {
            for (int64_t c = lid; c < raw_cnt; c += 256) {
                const uint64_t key = pick_key(l8[mm * cap + c], cand[mm * cap + c]);
                if (key > best) best = key;
            }
            best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
        }
        if (lid == 0) {
            if (cert) {
                values[mm] = from_ordered_f32(static_cast<uint32_t>(best >> 32));
                indices[mm] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
                ok[mm] = 1;
            } else {
                values[mm] = 0.0f;
                indices[mm] = 0;
                ok[mm] = 0;
            }
        }
    });
}

}  // namespace xs::sycl_be

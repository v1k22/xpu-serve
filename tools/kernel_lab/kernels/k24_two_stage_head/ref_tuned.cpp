#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

// Tuned two-stage reference:
//  1. Compute per-group |x|_1 norms into scratch.
//  2. Fused Q4 bounded GEMV (2 rows/sub-group, vectorized uint4 code loads, err * xg in the same K loop)
//     writing upper bounds ub[M, N].
//  3. Exact 4-pass 8-bit radix selection on ordered float bits to find the 1024th bound and gather
//     the top-1023 candidate vocab IDs.
//  4. Vectorized Q8 rescore of the top-1023 candidates + certified argmax check.
namespace {

constexpr int kGroup = 32;
constexpr int kSg = 16;
constexpr int kTopK = 1024;
constexpr int kRescored = kTopK - 1;

inline size_t align64(size_t n) { return (n + 63) & ~size_t{63}; }

inline uint32_t ordered_f32(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    if (v != v) return 0u;
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

inline float from_ordered_f32(uint32_t o) {
    return sycl::bit_cast<float>((o & 0x80000000u) != 0 ? (o & 0x7FFFFFFFu) : ~o);
}

inline uint64_t pick_key(float v, int32_t idx) {
    return (static_cast<uint64_t>(ordered_f32(v)) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(idx));
}

inline float q4_unit(uint32_t word, int j) {
    const uint32_t m = (4 * j <= 19) ? (word << (19 - 4 * j)) : (word >> (4 * j - 19));
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

inline float rounding_allowance(int64_t k) {
    return static_cast<float>(8.0 * (64.0 + static_cast<double>(k) / 64.0) * std::ldexp(1.0, -24));
}

template <int M>
void launch_fused_bounded_gemv(
    sycl::queue& q,
    const float* __restrict__ x,
    const uint8_t* __restrict__ q4_codes,
    const sycl::half* __restrict__ q4_scales,
    const sycl::half* __restrict__ q4_biases,
    const uint8_t* __restrict__ err,
    const float* __restrict__ rows_info,
    const float* __restrict__ xg,
    uint32_t* __restrict__ ub_ord,
    int64_t N,
    int64_t K) {
    constexpr int kSgPerWg = 8;
    constexpr int kRows = 2;
    const int64_t groups = K / kGroup;
    const int64_t row_bytes = K / 2;
    const int64_t wgs = (N + kSgPerWg * kRows - 1) / (kSgPerWg * kRows);
    const float allowance = rounding_allowance(K);

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(wgs * kSgPerWg * kSg), static_cast<size_t>(kSgPerWg * kSg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t row0 = (static_cast<int64_t>(it.get_group(0)) * kSgPerWg + sg.get_group_linear_id()) * kRows;
            int64_t rows[kRows];
            for (int r = 0; r < kRows; ++r) rows[r] = sycl::min<int64_t>(row0 + r, N - 1);

            float acc[kRows][M] = {};
            float bnd[kRows][M] = {};

            for (int64_t g = lane; g < groups; g += kSg) {
                const int64_t k0 = g * kGroup;
                float xv[M][kGroup];
                float xsum[M];
                float xgn[M];
                #pragma unroll
                for (int mm = 0; mm < M; ++mm) {
                    const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + mm * K + k0);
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
                            for (int j = 0; j < 8; ++j) {
                                dot = sycl::fma(q4_unit(u, j), xv[mm][8 * i + j], dot);
                            }
                        }
                        acc[r][mm] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum[mm], acc[r][mm]));
                        bnd[r][mm] = sycl::fma(er, xgn[mm], bnd[r][mm]);
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float e_max = rows_info[rows[r] * 2];
                const float w_max = rows_info[rows[r] * 2 + 1];
                #pragma unroll
                for (int mm = 0; mm < M; ++mm) {
                    const float l4 = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                    const float b = sycl::reduce_over_group(sg, bnd[r][mm], sycl::plus<float>());
                    if (lane == 0 && row0 + r < N) {
                        const float norm = xg[mm * (groups + 1) + groups];
                        const float slack = allowance * (w_max + e_max) * norm + 0x1p-20f * sycl::fabs(l4);
                        const float ub = l4 + (b * (e_max / 255.0f) * (1.0f + 0x1p-16f) + slack) * (1.0f + 0x1p-20f);
                        ub_ord[mm * N + row0 + r] = ordered_f32(ub);
                    }
                }
            }
        });
}

}  // namespace

void launch_two_stage_head_argmax(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K) {
    const int64_t groups = K / kGroup;
    char* base = static_cast<char*>(scratch);
    size_t off = 0;
    auto* xg = reinterpret_cast<float*>(base + off);
    off += align64(static_cast<size_t>(M) * (groups + 1) * sizeof(float));
    auto* ub_ord = reinterpret_cast<uint32_t*>(base + off);
    off += align64(static_cast<size_t>(M) * N * sizeof(uint32_t));
    auto* state = reinterpret_cast<uint32_t*>(base + off);  // [M, 4]: prefix, rem, count_gt, count_eq
    off += align64(static_cast<size_t>(M) * 4 * sizeof(uint32_t));
    auto* hist = reinterpret_cast<uint32_t*>(base + off);  // [M, 256]
    off += align64(static_cast<size_t>(M) * 256 * sizeof(uint32_t));
    auto* top_i = reinterpret_cast<int32_t*>(base + off);
    off += align64(static_cast<size_t>(M) * kRescored * sizeof(int32_t));
    auto* l8 = reinterpret_cast<float*>(base + off);

    // Stage 0: group |x|_1 sums + init radix state
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * kSg, kSg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const float* xr = x + mm * K;
            float total = 0.0f;
            for (int64_t g0 = 0; g0 < groups; g0 += kSg) {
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
                state[mm * 4 + 0] = 0u;
                state[mm * 4 + 1] = static_cast<uint32_t>(kTopK);  // 1-indexed rank of 1024th largest
                state[mm * 4 + 2] = 0u;
                state[mm * 4 + 3] = 0u;
            }
        });

    // Stage 1: Fused Q4 bounded GEMV
    if (M == 1) {
        launch_fused_bounded_gemv<1>(q, x, q4_codes, q4_scales, q4_biases, err, rows_info, xg, ub_ord, N, K);
    } else {
        launch_fused_bounded_gemv<2>(q, x, q4_codes, q4_scales, q4_biases, err, rows_info, xg, ub_ord, N, K);
    }

    // Stage 2: Exact 4-pass 8-bit radix selection of the 1024th largest ordered bound
    constexpr int kRadixWgs = 64;
    constexpr int kRadixWgSize = 256;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));

        q.memset(hist, 0, static_cast<size_t>(M) * 256 * sizeof(uint32_t));

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> lhist(256, h);
            h.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(kRadixWgs * kRadixWgSize)},
                                  {1, static_cast<size_t>(kRadixWgSize)}),
                [=](sycl::nd_item<2> it) {
                    const int64_t mm = static_cast<int64_t>(it.get_group(0));
                    const int lid = static_cast<int>(it.get_local_id(1));
                    const int gid = static_cast<int>(it.get_group(1));
                    lhist[lid] = 0u;
                    sycl::group_barrier(it.get_group());

                    const uint32_t pref = state[mm * 4 + 0];
                    const uint32_t* row = ub_ord + mm * N;
                    const int64_t stride = static_cast<int64_t>(kRadixWgs) * kRadixWgSize;
                    for (int64_t j = static_cast<int64_t>(gid) * kRadixWgSize + lid; j < N; j += stride) {
                        const uint32_t v = row[j];
                        if ((v & mask) == pref) {
                            const uint32_t b = (v >> shift) & 0xFFu;
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(lhist[b])
                                .fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    const uint32_t c = lhist[lid];
                    if (c > 0u) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(hist[mm * 256 + lid])
                            .fetch_add(c);
                    }
                });
        });

        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M), 1),
            [=](sycl::nd_item<1> it) {
                const int64_t mm = static_cast<int64_t>(it.get_group(0));
                uint32_t rem = state[mm * 4 + 1];
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = hist[mm * 256 + b];
                    if (rem <= c) {
                        chosen = static_cast<uint32_t>(b);
                        break;
                    }
                    rem -= c;
                }
                state[mm * 4 + 0] |= (chosen << shift);
                state[mm * 4 + 1] = rem;
            });
    }

    // Gather top-1023 indices: all j with ub_ord > thresh, plus ties == thresh until 1023 filled
    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(kRadixWgs * kRadixWgSize)},
                          {1, static_cast<size_t>(kRadixWgSize)}),
        [=](sycl::nd_item<2> it) {
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(1));
            const int gid = static_cast<int>(it.get_group(1));
            const uint32_t thresh = state[mm * 4 + 0];
            const uint32_t* row = ub_ord + mm * N;
            const int64_t stride = static_cast<int64_t>(kRadixWgs) * kRadixWgSize;
            for (int64_t j = static_cast<int64_t>(gid) * kRadixWgSize + lid; j < N; j += stride) {
                if (row[j] > thresh) {
                    const uint32_t pos =
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(state[mm * 4 + 2])
                            .fetch_add(1u);
                    if (pos < static_cast<uint32_t>(kRescored)) {
                        top_i[mm * kRescored + pos] = static_cast<int32_t>(j);
                    }
                }
            }
        });

    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(kRadixWgs * kRadixWgSize)},
                          {1, static_cast<size_t>(kRadixWgSize)}),
        [=](sycl::nd_item<2> it) {
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(1));
            const int gid = static_cast<int>(it.get_group(1));
            if (state[mm * 4 + 2] >= static_cast<uint32_t>(kRescored)) return;
            const uint32_t thresh = state[mm * 4 + 0];
            const uint32_t* row = ub_ord + mm * N;
            const int64_t stride = static_cast<int64_t>(kRadixWgs) * kRadixWgSize;
            for (int64_t j = static_cast<int64_t>(gid) * kRadixWgSize + lid; j < N; j += stride) {
                if (row[j] == thresh) {
                    const uint32_t pos =
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(state[mm * 4 + 2])
                            .fetch_add(1u);
                    if (pos < static_cast<uint32_t>(kRescored)) {
                        top_i[mm * kRescored + pos] = static_cast<int32_t>(j);
                    }
                }
            }
        });

    // Stage 3: Vectorized Q8 rescore of top-1023 candidates
    constexpr int kResSgPerWg = 8;
    const int64_t res_wgs = (kRescored + kResSgPerWg - 1) / kResSgPerWg;
    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(res_wgs * kResSgPerWg * kSg)},
                          {1, static_cast<size_t>(kResSgPerWg * kSg)}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int64_t ci = static_cast<int64_t>(it.get_group(1)) * kResSgPerWg + sg.get_group_linear_id();
            if (ci >= kRescored) return;
            const int64_t j = top_i[mm * kRescored + ci];
            const float* xr = x + mm * K;
            const int8_t* wr = w8_codes + j * K;
            const sycl::half* sr = w8_scales + j * groups;
            float acc = 0.0f;
            for (int64_t k0 = static_cast<int64_t>(lane) * 16; k0 < K; k0 += kSg * 16) {
                const int64_t g = k0 >> 5;
                const float sc = static_cast<float>(sr[g]);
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
            if (lane == 0) l8[mm * kRescored + ci] = acc;
        });

    // Stage 4: Certified argmax reduction
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
        [=](sycl::nd_item<1> it) {
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
            uint64_t best = 0;
            for (int64_t c = lid; c < kRescored; c += 256) {
                const uint64_t key = pick_key(l8[mm * kRescored + c], top_i[mm * kRescored + c]);
                if (key > best) best = key;
            }
            best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
            if (lid == 0) {
                const int32_t at = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
                const float val = from_ordered_f32(static_cast<uint32_t>(best >> 32));
                const float bound_1024 = from_ordered_f32(state[mm * 4 + 0]);
                values[mm] = val;
                indices[mm] = at;
                ok[mm] = (val > bound_1024) ? 1 : 0;
            }
        });
}

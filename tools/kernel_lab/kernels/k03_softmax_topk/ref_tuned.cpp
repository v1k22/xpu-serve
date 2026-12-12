#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel:
// - Small/router rows (width <= 512): 1 sub-group (16 lanes) per row, 8 sub-groups per WG.
//   Entire row is cached in per-lane registers (<= 32 floats/lane, ZERO SLM, ZERO barriers, 1 global read!).
// - Wide vocab rows (width > 512): 1 WG of 512 threads per row, vectorized float4 loads,
//   single-pass online softmax (max, sum) fused with per-thread top-6 register tracking.
//   Exactness certificate: if every thread's 6th-best element is strictly worse than the k-th
//   selected value from the 512*6 SLM candidate pool, then 0 elements outside the pool can enter
//   the true top-k -> 100% mathematically exact in a SINGLE global memory read!
//   Clean exact thresholded fallback if an adversarial distribution puts >= 6 top-k items on one lane.

namespace {

constexpr int kSg = 16;

inline bool better(float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Fast register-resident path for MoE routers & small widths (width <= 512):
// 1 sub-group (16 lanes) per row, up to 32 values per lane kept in registers.
void launch_small_router_sg(
    sycl::queue& q,
    const float* __restrict__ logits,
    float* __restrict__ values,
    int32_t* __restrict__ indices,
    int rows,
    int width,
    int k) {
    constexpr int kSgsPerWg = 8;
    constexpr int kWg = kSgsPerWg * kSg;  // 128
    constexpr int kMaxPerLane = 32;       // 32 * 16 = 512
    const int wgs = (rows + kSgsPerWg - 1) / kSgsPerWg;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int sgid = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int r = static_cast<int>(it.get_group_linear_id()) * kSgsPerWg + sgid;
                if (r >= rows) return;

                const float* __restrict__ x = logits + static_cast<size_t>(r) * width;
                float reg[kMaxPerLane];
                int n_local = 0;

                float lm = -std::numeric_limits<float>::infinity();
                for (int c = lane; c < width; c += kSg) {
                    const float v = x[c];
                    reg[n_local++] = v;
                    lm = sycl::fmax(lm, v);
                }
                const float row_max = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());

                float ls = 0.0f;
                for (int e = 0; e < n_local; ++e) {
                    ls += sycl::native::exp(reg[e] - row_max);
                }
                const float inv_sum = 1.0f / sycl::reduce_over_group(sg, ls, sycl::plus<float>());

                for (int t = 0; t < k; ++t) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = width;
                    int best_e = -1;
                    for (int e = 0; e < n_local; ++e) {
                        const float v = reg[e];
                        const int32_t c = lane + e * kSg;
                        if (better(v, c, bv, bi)) {
                            bv = v;
                            bi = c;
                            best_e = e;
                        }
                    }
                    const float gmax = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                    const int32_t cand_i = (bv == gmax) ? bi : width;
                    const int32_t win_i = sycl::reduce_over_group(sg, cand_i, sycl::minimum<int32_t>());
                    if (best_e >= 0 && bi == win_i) {
                        reg[best_e] = -std::numeric_limits<float>::infinity();
                    }
                    if (lane == 0) {
                        indices[static_cast<size_t>(r) * k + t] = win_i;
                        values[static_cast<size_t>(r) * k + t] = sycl::exp(gmax - row_max) * inv_sum;
                    }
                }
            });
    });
}

// Wide rows (width > 512): 1 WG of 512 threads per row, single-pass exact top-k via per-thread top-6!
void launch_wide_single_pass(
    sycl::queue& q,
    const float* __restrict__ logits,
    float* __restrict__ values,
    int32_t* __restrict__ indices,
    int rows,
    int width,
    int k) {
    constexpr int kWg = 512;
    constexpr int kNumSg = kWg / kSg;  // 32
    constexpr int kLocalK = 6;

    const bool can_vec4 = ((width & 3) == 0) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_max(sycl::range<1>(kNumSg), h);
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(kNumSg), h);
        sycl::local_accessor<float, 1> cand_v(sycl::range<1>(kWg * kLocalK), h);
        sycl::local_accessor<int32_t, 1> cand_i(sycl::range<1>(kWg * kLocalK), h);
        sycl::local_accessor<int32_t, 1> s_flag(sycl::range<1>(1), h);
        sycl::local_accessor<int32_t, 1> picked(sycl::range<1>(64), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int sgid = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int r = static_cast<int>(it.get_group_linear_id());

                const float* __restrict__ x = logits + static_cast<size_t>(r) * width;

                float tv[kLocalK];
                int32_t ti[kLocalK];
                #pragma unroll
                for (int j = 0; j < kLocalK; ++j) {
                    tv[j] = -std::numeric_limits<float>::infinity();
                    ti[j] = width;
                }

                auto insert_local = [&](float v, int32_t idx) {
                    if (better(v, idx, tv[kLocalK - 1], ti[kLocalK - 1])) {
                        tv[kLocalK - 1] = v;
                        ti[kLocalK - 1] = idx;
                        #pragma unroll
                        for (int j = kLocalK - 1; j > 0; --j) {
                            if (better(tv[j], ti[j], tv[j - 1], ti[j - 1])) {
                                const float tmpv = tv[j - 1]; tv[j - 1] = tv[j]; tv[j] = tmpv;
                                const int32_t tmpi = ti[j - 1]; ti[j - 1] = ti[j]; ti[j] = tmpi;
                            }
                        }
                    }
                };

                // Single pass: online softmax (max, sum) + per-thread top-6 in registers
                float lm = -std::numeric_limits<float>::infinity();
                float ls = 0.0f;
                int seen = 0;

                if (can_vec4) {
                    using float4 = sycl::vec<float, 4>;
                    const int n4 = width >> 2;
                    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
                    for (int v = tid; v < n4; v += kWg) {
                        const float4 vals = x4[v];
                        const int base_c = v << 2;
                        const float bmax = sycl::fmax(sycl::fmax(vals[0], vals[1]), sycl::fmax(vals[2], vals[3]));
                        if (bmax > lm) {
                            if (lm > -std::numeric_limits<float>::infinity()) {
                                ls *= sycl::native::exp(lm - bmax);
                            }
                            lm = bmax;
                        }
                        ls += (sycl::native::exp(vals[0] - lm) + sycl::native::exp(vals[1] - lm)) +
                              (sycl::native::exp(vals[2] - lm) + sycl::native::exp(vals[3] - lm));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            insert_local(vals[j], base_c + j);
                        }
                        seen += 4;
                    }
                } else {
                    for (int c = tid; c < width; c += kWg) {
                        const float v = x[c];
                        if (v > lm) {
                            if (lm > -std::numeric_limits<float>::infinity()) {
                                ls *= sycl::native::exp(lm - v);
                            }
                            lm = v;
                        }
                        ls += sycl::native::exp(v - lm);
                        insert_local(v, c);
                        seen += 1;
                    }
                }

                // Merge online softmax (lm, ls) across sub-group then work-group (32 sub-groups = 2 per lane)
                const float sg_m = sycl::reduce_over_group(sg, lm, sycl::maximum<float>());
                const float adj_s = (lm > -std::numeric_limits<float>::infinity()) ? (ls * sycl::exp(lm - sg_m)) : 0.0f;
                const float sg_s = sycl::reduce_over_group(sg, adj_s, sycl::plus<float>());
                if (lane == 0) {
                    s_max[sgid] = sg_m;
                    s_sum[sgid] = sg_s;
                }

                // Store per-thread top-6 into SLM pool
                #pragma unroll
                for (int j = 0; j < kLocalK; ++j) {
                    cand_v[j * kWg + tid] = tv[j];
                    cand_i[j * kWg + tid] = ti[j];
                }
                if (tid == 0) s_flag[0] = 0;
                sycl::group_barrier(it.get_group());

                if (sgid == 0) {
                    const float m0 = s_max[lane];
                    const float m1 = s_max[lane + 16];
                    const float row_m = sycl::reduce_over_group(sg, sycl::fmax(m0, m1), sycl::maximum<float>());
                    float s_in = 0.0f;
                    if (m0 > -std::numeric_limits<float>::infinity()) s_in += s_sum[lane] * sycl::exp(m0 - row_m);
                    if (m1 > -std::numeric_limits<float>::infinity()) s_in += s_sum[lane + 16] * sycl::exp(m1 - row_m);
                    const float row_s = sycl::reduce_over_group(sg, s_in, sycl::plus<float>());
                    if (lane == 0) {
                        s_max[0] = row_m;
                        s_sum[0] = 1.0f / row_s;
                    }
                }
                sycl::group_barrier(it.get_group());
                const float row_max = s_max[0];
                const float inv_sum = s_sum[0];

                // Extract top-k from the 512*6 SLM pool in k parallel steps.
                // Each thread tracks its current head cursor `head` in its sorted top-6 -> O(1) per step!
                int head = 0;
                float kth_val = -std::numeric_limits<float>::infinity();
                int32_t kth_idx = width;

                const float my_last_v = tv[kLocalK - 1];
                const int32_t my_last_i = ti[kLocalK - 1];
                const bool my_overflow_possible = (seen > kLocalK);

                auto wg_argmax = [&](float bv, int32_t bi, float& out_v, int32_t& out_i) {
                    const float sg_bv = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
                    const int32_t sg_bi = sycl::reduce_over_group(sg, (bv == sg_bv) ? bi : width, sycl::minimum<int32_t>());
                    if (lane == 0) {
                        s_max[sgid] = sg_bv;
                        s_sum[sgid] = sycl::bit_cast<float>(sg_bi);
                    }
                    sycl::group_barrier(it.get_group());
                    if (sgid == 0) {
                        const float v0 = s_max[lane];
                        const int32_t i0 = sycl::bit_cast<int32_t>(s_sum[lane]);
                        const float v1 = s_max[lane + 16];
                        const int32_t i1 = sycl::bit_cast<int32_t>(s_sum[lane + 16]);
                        const bool take0 = better(v0, i0, v1, i1);
                        const float mv = take0 ? v0 : v1;
                        const int32_t mi = take0 ? i0 : i1;
                        const float gm = sycl::reduce_over_group(sg, mv, sycl::maximum<float>());
                        const int32_t gi = sycl::reduce_over_group(sg, (mv == gm) ? mi : width, sycl::minimum<int32_t>());
                        if (lane == 0) {
                            s_max[0] = gm;
                            s_sum[0] = sycl::bit_cast<float>(gi);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    out_v = s_max[0];
                    out_i = sycl::bit_cast<int32_t>(s_sum[0]);
                };

                for (int t = 0; t < k; ++t) {
                    const float bv = (head < kLocalK) ? cand_v[head * kWg + tid] : -std::numeric_limits<float>::infinity();
                    const int32_t bi = (head < kLocalK) ? cand_i[head * kWg + tid] : width;
                    float win_v;
                    int32_t win_i;
                    wg_argmax(bv, bi, win_v, win_i);
                    if (head < kLocalK && bi == win_i) {
                        ++head;
                    }
                    if (tid == 0) {
                        picked[t] = win_i;
                        indices[static_cast<size_t>(r) * k + t] = win_i;
                        values[static_cast<size_t>(r) * k + t] = sycl::exp(win_v - row_max) * inv_sum;
                    }
                    kth_val = win_v;
                    kth_idx = win_i;
                    sycl::group_barrier(it.get_group());
                }

                // Exactness certificate: if my 6th-best is strictly worse than (kth_val, kth_idx),
                // then no unseen element on my stride can beat (kth_val, kth_idx).
                if (my_overflow_possible && !better(kth_val, kth_idx, my_last_v, my_last_i)) {
                    s_flag[0] = 1;
                }
                sycl::group_barrier(it.get_group());
                if (s_flag[0] == 0) return;

                // Rare exact fallback (adversarial distribution where >= 6 of top-k hit one stride):
                // Thresholded by kth_val (guaranteed lower bound <= true global k-th!).
                for (int t = 0; t < k; ++t) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = width;
                    for (int c = tid; c < width; c += kWg) {
                        const float v = x[c];
                        if (v < kth_val) continue;
                        bool used = false;
                        for (int p = 0; p < t; ++p) {
                            if (picked[p] == c) { used = true; break; }
                        }
                        if (!used && better(v, c, bv, bi)) { bv = v; bi = c; }
                    }
                    float win_v;
                    int32_t win_i;
                    wg_argmax(bv, bi, win_v, win_i);
                    if (tid == 0) {
                        picked[t] = win_i;
                        indices[static_cast<size_t>(r) * k + t] = win_i;
                        values[static_cast<size_t>(r) * k + t] = sycl::exp(win_v - row_max) * inv_sum;
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
    });
}

}  // namespace

void launch_softmax_topk(
    sycl::queue& q,
    const float* logits,
    float* values,
    int32_t* indices,
    int rows,
    int width,
    int k) {
    if (rows <= 0 || width <= 0 || k <= 0) return;
    if (width <= 512) {
        launch_small_router_sg(q, logits, values, indices, rows, width, k);
    } else {
        launch_wide_single_pass(q, logits, values, indices, rows, width, k);
    }
}

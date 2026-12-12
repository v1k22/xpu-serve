#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

// Naive baseline (20-point reference anchor):
// 1 work-group of 128 threads per row doing 2 global passes (max + sum) and then k iterative
// global scans to pick the next largest remaining element.
void launch_softmax_topk(
    sycl::queue& q,
    const float* logits,
    float* values,
    int32_t* indices,
    int rows,
    int width,
    int k) {
    if (rows <= 0 || width <= 0 || k <= 0) return;

    constexpr int kWg = 128;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_v(sycl::range<1>(kWg), h);
        sycl::local_accessor<int32_t, 1> smem_i(sycl::range<1>(kWg), h);
        sycl::local_accessor<int32_t, 1> picked(sycl::range<1>(64), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
                const int r = static_cast<int>(it.get_group_linear_id());
                const int tid = static_cast<int>(it.get_local_linear_id());
                const float* x = logits + static_cast<size_t>(r) * width;

                // Pass 1: row max
                float lm = -std::numeric_limits<float>::infinity();
                for (int c = tid; c < width; c += kWg) lm = sycl::fmax(lm, x[c]);
                smem_v[tid] = lm;
                sycl::group_barrier(it.get_group());
                for (int s = kWg / 2; s > 0; s >>= 1) {
                    if (tid < s) smem_v[tid] = sycl::fmax(smem_v[tid], smem_v[tid + s]);
                    sycl::group_barrier(it.get_group());
                }
                const float row_max = smem_v[0];

                // Pass 2: exp sum
                float ls = 0.0f;
                for (int c = tid; c < width; c += kWg) ls += sycl::exp(x[c] - row_max);
                smem_v[tid] = ls;
                sycl::group_barrier(it.get_group());
                for (int s = kWg / 2; s > 0; s >>= 1) {
                    if (tid < s) smem_v[tid] += smem_v[tid + s];
                    sycl::group_barrier(it.get_group());
                }
                const float inv_sum = 1.0f / smem_v[0];

                // Pass 3: k iterative global argmax scans (slow for large k * width)
                for (int t = 0; t < k; ++t) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int32_t best_i = width;
                    for (int c = tid; c < width; c += kWg) {
                        bool used = false;
                        for (int p = 0; p < t; ++p) {
                            if (picked[p] == c) { used = true; break; }
                        }
                        if (!used) {
                            const float v = x[c];
                            if (v > best_v || (v == best_v && c < best_i)) {
                                best_v = v;
                                best_i = c;
                            }
                        }
                    }
                    smem_v[tid] = best_v;
                    smem_i[tid] = best_i;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg / 2; s > 0; s >>= 1) {
                        if (tid < s) {
                            const float ov = smem_v[tid + s];
                            const int32_t oi = smem_i[tid + s];
                            if (ov > smem_v[tid] || (ov == smem_v[tid] && oi < smem_i[tid])) {
                                smem_v[tid] = ov;
                                smem_i[tid] = oi;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        picked[t] = smem_i[0];
                        indices[static_cast<size_t>(r) * k + t] = smem_i[0];
                        values[static_cast<size_t>(r) * k + t] = sycl::exp(smem_v[0] - row_max) * inv_sum;
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
    });
}

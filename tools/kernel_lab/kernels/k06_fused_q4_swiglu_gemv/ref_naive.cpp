#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

// Naive baseline (20-point reference anchor):
// 1 WG of 64 threads per output row n, scalar byte-by-byte unpacking for gate & up, plain SLM reduction.
void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    constexpr int kWg = 64;
    const int groups = K / group;
    const int row_bytes = K / 2;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_g(sycl::range<1>(kWg), h);
        sycl::local_accessor<float, 1> sm_u(sycl::range<1>(kWg), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(N) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
                const int n = static_cast<int>(it.get_group_linear_id());
                const int tid = static_cast<int>(it.get_local_linear_id());
                const uint8_t* gc = g_codes + static_cast<size_t>(n) * row_bytes;
                const sycl::half* gs = g_scales + static_cast<size_t>(n) * groups;
                const sycl::half* gb = g_biases ? (g_biases + static_cast<size_t>(n) * groups) : nullptr;
                const uint8_t* uc = u_codes + static_cast<size_t>(n) * row_bytes;
                const sycl::half* us = u_scales + static_cast<size_t>(n) * groups;
                const sycl::half* ub = u_biases ? (u_biases + static_cast<size_t>(n) * groups) : nullptr;

                for (int m = 0; m < M; ++m) {
                    const float* xr = x + static_cast<size_t>(m) * K;
                    float sg = 0.0f, su = 0.0f;
                    for (int kb = tid; kb < row_bytes; kb += kWg) {
                        const int k0 = kb * 2;
                        const int g = k0 / group;
                        const float x0 = xr[k0], x1 = xr[k0 + 1];

                        const float gsc = static_cast<float>(gs[g]);
                        const float gbi = gb ? static_cast<float>(gb[g]) : (-8.0f * gsc);
                        const uint8_t gby = gc[kb];
                        sg += x0 * (gsc * static_cast<float>(gby & 0x0Fu) + gbi) +
                              x1 * (gsc * static_cast<float>((gby >> 4) & 0x0Fu) + gbi);

                        const float usc = static_cast<float>(us[g]);
                        const float ubi = ub ? static_cast<float>(ub[g]) : (-8.0f * usc);
                        const uint8_t uby = uc[kb];
                        su += x0 * (usc * static_cast<float>(uby & 0x0Fu) + ubi) +
                              x1 * (usc * static_cast<float>((uby >> 4) & 0x0Fu) + ubi);
                    }
                    sm_g[tid] = sg;
                    sm_u[tid] = su;
                    sycl::group_barrier(it.get_group());
                    for (int s = kWg / 2; s > 0; s >>= 1) {
                        if (tid < s) {
                            sm_g[tid] += sm_g[tid + s];
                            sm_u[tid] += sm_u[tid + s];
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        const float gv = sm_g[0];
                        const float uv = sm_u[0];
                        y[static_cast<size_t>(m) * N + n] = (gv / (1.0f + sycl::exp(-gv))) * uv;
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
    });
}

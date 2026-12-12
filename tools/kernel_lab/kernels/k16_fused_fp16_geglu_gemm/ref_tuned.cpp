#include "kernel_api.hpp"
#include <cmath>

// Tuned standalone SYCL 2020 tiled SLM + register-blocked GeGLU GEMM (no Xe2-private intrinsics).
// Work-group of 16x16 threads computes a 64x64 output tile (4x4 per thread) for both Gate and Up
// simultaneously, sharing X tiles across both projections and fusing gelu_tanh(g) * u in registers.
void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* Wg,
    const sycl::half* Wu,
    sycl::half* Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int TM = 4;
    constexpr int TN = 4;
    constexpr int WG_M = BM / TM;  // 16
    constexpr int WG_N = BN / TN;  // 16

    const int gm = (M + BM - 1) / BM;
    const int gn = (N + BN - 1) / BN;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 2> sX(sycl::range<2>(BM, BK + 2), h);
        sycl::local_accessor<sycl::half, 2> sG(sycl::range<2>(BN, BK + 2), h);
        sycl::local_accessor<sycl::half, 2> sU(sycl::range<2>(BN, BK + 2), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gm) * WG_M, static_cast<size_t>(gn) * WG_N),
                              sycl::range<2>(WG_M, WG_N)),
            [=](sycl::nd_item<2> it) {
                const int bm = static_cast<int>(it.get_group(0)) * BM;
                const int bn = static_cast<int>(it.get_group(1)) * BN;
                const int lm = static_cast<int>(it.get_local_id(0));
                const int ln = static_cast<int>(it.get_local_id(1));
                const int tid = lm * WG_N + ln;  // 0..255

                float accG[TM][TN];
                float accU[TM][TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        accG[i][j] = 0.0f;
                        accU[i][j] = 0.0f;
                    }

                for (int k0 = 0; k0 < K; k0 += BK) {
                    // Load BM x BK of X, BN x BK of Wg and Wu (1024 halves each = 4 per thread)
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const int idx = tid + step * 256;
                        const int r = idx / BK;
                        const int c = idx % BK;
                        const int gx = bm + r;
                        const int gn_row = bn + r;
                        const int gk = k0 + c;
                        sX[r][c] = (gx < M && gk < K) ? X[static_cast<size_t>(gx) * K + gk] : sycl::half(0.0f);
                        sG[r][c] = (gn_row < N && gk < K) ? Wg[static_cast<size_t>(gn_row) * K + gk] : sycl::half(0.0f);
                        sU[r][c] = (gn_row < N && gk < K) ? Wu[static_cast<size_t>(gn_row) * K + gk] : sycl::half(0.0f);
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    #pragma unroll
                    for (int kk = 0; kk < BK; ++kk) {
                        float rx[TM];
                        float rg[TN];
                        float ru[TN];
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) rx[i] = static_cast<float>(sX[lm * TM + i][kk]);
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            rg[j] = static_cast<float>(sG[ln * TN + j][kk]);
                            ru[j] = static_cast<float>(sU[ln * TN + j][kk]);
                        }
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) {
                                accG[i][j] = sycl::fma(rx[i], rg[j], accG[i][j]);
                                accU[i][j] = sycl::fma(rx[i], ru[j], accU[i][j]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                constexpr float a = 2.0f * 1.4426950408889634f * 0.7978845608028654f;
                constexpr float b = a * 0.044715f;
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int gm_row = bm + lm * TM + i;
                    if (gm_row >= M) continue;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int gn_col = bn + ln * TN + j;
                        if (gn_col >= N) continue;
                        const float g = accG[i][j];
                        const float u = accU[i][j];
                        const float t = g * sycl::fma(b, g * g, a);
                        const float out = g * u * sycl::native::recip(1.0f + sycl::native::exp2(-t));
                        Y[static_cast<size_t>(gm_row) * N + gn_col] = static_cast<sycl::half>(out);
                    }
                }
            });
    });
}

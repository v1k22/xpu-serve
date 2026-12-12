#include "kernel_api.hpp"

// Naive baseline (20-point reference anchor):
// Textbook 16x16 SLM-tiled FP16 GEMM (FP32 accumulate), no register blocking, no XMX.
void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    constexpr int TS = 16;
    const size_t gm = static_cast<size_t>((M + TS - 1) / TS) * TS;
    const size_t gn = static_cast<size_t>((N + TS - 1) / TS) * TS;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 2> tileA(sycl::range<2>(TS, TS), h);
        sycl::local_accessor<sycl::half, 2> tileB(sycl::range<2>(TS, TS), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(TS, TS)),
            [=](sycl::nd_item<2> it) {
                const int lm = static_cast<int>(it.get_local_id(0));
                const int ln = static_cast<int>(it.get_local_id(1));
                const int row = static_cast<int>(it.get_global_id(0));
                const int col = static_cast<int>(it.get_global_id(1));

                float acc = 0.0f;
                for (int k0 = 0; k0 < K; k0 += TS) {
                    const int ka = k0 + ln;
                    tileA[lm][ln] = (row < M && ka < K) ? A[static_cast<size_t>(row) * K + ka] : sycl::half(0.0f);
                    // B is [N, K], load B[col_tile + lm, k0 + ln] -> store transposed as tileB[ln][lm] or tileB[lm][ln]
                    const int nb = static_cast<int>(it.get_group(1)) * TS + lm;
                    const int kb = k0 + ln;
                    tileB[lm][ln] = (nb < N && kb < K) ? B[static_cast<size_t>(nb) * K + kb] : sycl::half(0.0f);

                    sycl::group_barrier(it.get_group());
                    for (int t = 0; t < TS; ++t) {
                        acc = sycl::fma(static_cast<float>(tileA[lm][t]), static_cast<float>(tileB[ln][t]), acc);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (row < M && col < N) {
                    C[static_cast<size_t>(row) * N + col] = acc;
                }
            });
    });
}

#include "kernel_api.hpp"
#include <cstdint>

// Naive baseline (20-point reference anchor):
// 16x16 SLM-tiled W4A16 GEMM, dequantizing Q4 nibbles into SLM tileB per K-step, scalar FMA.
void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    constexpr int TS = 16;
    const int groups = K / group;
    const int row_bytes = K / 2;
    const size_t gm = static_cast<size_t>((M + TS - 1) / TS) * TS;
    const size_t gn = static_cast<size_t>((N + TS - 1) / TS) * TS;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> tileA(sycl::range<2>(TS, TS), h);
        sycl::local_accessor<float, 2> tileB(sycl::range<2>(TS, TS), h);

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
                    tileA[lm][ln] = (row < M && ka < K) ? static_cast<float>(x[static_cast<size_t>(row) * K + ka]) : 0.0f;

                    const int nb = static_cast<int>(it.get_group(1)) * TS + lm;
                    const int kb = k0 + ln;
                    float wval = 0.0f;
                    if (nb < N && kb < K) {
                        const uint8_t byte = codes[static_cast<size_t>(nb) * row_bytes + (kb >> 1)];
                        const int qv = (kb & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
                        const int g = kb / group;
                        const float sc = static_cast<float>(scales[static_cast<size_t>(nb) * groups + g]);
                        const float bi = biases ? static_cast<float>(biases[static_cast<size_t>(nb) * groups + g]) : (-8.0f * sc);
                        wval = sc * static_cast<float>(qv) + bi;
                    }
                    tileB[lm][ln] = wval;

                    sycl::group_barrier(it.get_group());
                    for (int t = 0; t < TS; ++t) {
                        acc = sycl::fma(tileA[lm][t], tileB[ln][t], acc);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (row < M && col < N) {
                    y[static_cast<size_t>(row) * N + col] = acc;
                }
            });
    });
}

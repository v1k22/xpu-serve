#include "kernel_api.hpp"
#include <cmath>

void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* Wg,
    const sycl::half* Wu,
    sycl::half* Y,
    int M,
    int N,
    int K) {
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int m = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const sycl::half* xr = X + static_cast<size_t>(m) * K;
        const sycl::half* gr = Wg + static_cast<size_t>(n) * K;
        const sycl::half* ur = Wu + static_cast<size_t>(n) * K;
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float xv = static_cast<float>(xr[k]);
            g += xv * static_cast<float>(gr[k]);
            u += xv * static_cast<float>(ur[k]);
        }
        constexpr float c = 0.7978845608028654f;
        const float gelu = 0.5f * g * (1.0f + sycl::tanh(c * (g + 0.044715f * g * g * g)));
        Y[static_cast<size_t>(m) * N + n] = static_cast<sycl::half>(gelu * u);
    });
}

#include "kernel_api.hpp"

void launch_xmx_gemv_verify(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* /*scratch*/,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K,
    int group_size) {
    const int groups = K / group_size;
    const bool affine = (biases != nullptr);
    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)),
        [=](sycl::id<2> idx) {
            const int m = static_cast<int>(idx[0]);
            const int n = static_cast<int>(idx[1]);
            const float* xr = x + static_cast<size_t>(m) * K;
            const uint8_t* cr = codes + static_cast<size_t>(n) * (K / 2);
            const sycl::half* sr = scales + static_cast<size_t>(n) * groups;
            const sycl::half* br = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const float s = static_cast<float>(sr[g]);
                const float b = affine ? static_cast<float>(br[g]) : (-8.0f * s);
                const int k0 = g * group_size;
                float sum_q = 0.0f, sum_x = 0.0f;
                for (int j = 0; j < group_size; j += 2) {
                    const uint8_t byte = cr[(k0 + j) >> 1];
                    const float x0 = xr[k0 + j];
                    const float x1 = xr[k0 + j + 1];
                    sum_q += x0 * static_cast<float>(byte & 0x0Fu) + x1 * static_cast<float>(byte >> 4);
                    sum_x += x0 + x1;
                }
                acc += s * sum_q + b * sum_x;
            }
            out[static_cast<size_t>(m) * N + n] = acc;
        });
}

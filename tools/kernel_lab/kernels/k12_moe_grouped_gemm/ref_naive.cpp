#include "kernel_api.hpp"
#include <cstdint>

// Naive ungrouped baseline (20-pt anchor):
// 1 work-item per (pair, n) directly reading expert W[expert_idx[pair], n, :] without grouping or XMX.
void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* /*scratch*/,
    size_t /*scratch_bytes*/,
    int tokens,
    int top_k,
    int /*E*/,
    int N,
    int K,
    int group_size) {
    const int pairs = tokens * top_k;
    if (pairs <= 0 || N <= 0 || K <= 0) return;

    const int groups = K / group_size;
    const size_t row_bytes = static_cast<size_t>(K) / 2;
    const bool affine = (biases != nullptr);

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(pairs), static_cast<size_t>(N)),
        [=](sycl::item<2> it) {
            const int p = static_cast<int>(it[0]);
            const int n = static_cast<int>(it[1]);
            const int t = p / top_k;
            const int e = expert_idx[p];

            const float* xr = x + static_cast<size_t>(t) * K;
            const size_t wrow = static_cast<size_t>(e) * N + n;
            const uint8_t* cptr = codes + wrow * row_bytes;
            const sycl::half* sptr = scales + wrow * groups;
            const sycl::half* bptr = affine ? (biases + wrow * groups) : nullptr;

            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const float sc = static_cast<float>(sptr[g]);
                const float bi = affine ? static_cast<float>(bptr[g]) : (-8.0f * sc);
                const int k0 = g * group_size;
                for (int j = 0; j < group_size; j += 2) {
                    const uint8_t byte = cptr[(k0 + j) >> 1];
                    const float w0 = sc * static_cast<float>(byte & 0x0Fu) + bi;
                    const float w1 = sc * static_cast<float>((byte >> 4) & 0x0Fu) + bi;
                    acc += xr[k0 + j] * w0 + xr[k0 + j + 1] * w1;
                }
            }
            out[static_cast<size_t>(p) * N + n] = acc;
        });
}

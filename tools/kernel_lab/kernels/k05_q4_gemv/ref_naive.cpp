#include "kernel_api.hpp"
#include <cstdint>

// Naive baseline (20-point reference anchor):
// 1 work-group of 64 threads per output row n, scalar byte-by-byte Q4 unpacking,
// plain SLM tree reduction across K, looping over M rows.
void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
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
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(N) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
                const int n = static_cast<int>(it.get_group_linear_id());
                const int tid = static_cast<int>(it.get_local_linear_id());
                const uint8_t* c_row = codes + static_cast<size_t>(n) * row_bytes;
                const sycl::half* s_row = scales + static_cast<size_t>(n) * groups;
                const sycl::half* b_row = biases ? (biases + static_cast<size_t>(n) * groups) : nullptr;

                for (int m = 0; m < M; ++m) {
                    const float* x_row = x + static_cast<size_t>(m) * K;
                    float sum = 0.0f;
                    for (int kb = tid; kb < row_bytes; kb += kWg) {
                        const int k0 = kb * 2;
                        const int g = k0 / group;
                        const float sc = static_cast<float>(s_row[g]);
                        const float bi = b_row ? static_cast<float>(b_row[g]) : (-8.0f * sc);
                        const uint8_t byte = c_row[kb];
                        const float w0 = sc * static_cast<float>(byte & 0x0Fu) + bi;
                        const float w1 = sc * static_cast<float>((byte >> 4) & 0x0Fu) + bi;
                        sum += x_row[k0] * w0 + x_row[k0 + 1] * w1;
                    }
                    smem[tid] = sum;
                    sycl::group_barrier(it.get_group());
                    for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                        if (tid < stride) smem[tid] += smem[tid + stride];
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        y[static_cast<size_t>(m) * N + n] = smem[0];
                    }
                    sycl::group_barrier(it.get_group());
                }
            });
    });
}

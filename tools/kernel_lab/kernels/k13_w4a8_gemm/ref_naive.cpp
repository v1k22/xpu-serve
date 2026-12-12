#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Naive scalar baseline (20-pt anchor):
// Pass 1: 1 thread per (row, group) quantizing x -> xq, x_scales, x_sums.
// Pass 2: 1 thread per (m, n) computing scalar INT8 x INT4 dot product over K.
namespace {
size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }
}

void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K,
    int group_size) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int groups = K / group_size;
    const size_t row_bytes = static_cast<size_t>(K) / 2;
    const bool affine = (biases != nullptr);

    char* base = static_cast<char*>(scratch);
    auto* xq = reinterpret_cast<int8_t*>(base);
    const size_t xq_bytes = align64(static_cast<size_t>(M) * K);
    const size_t sc_bytes = align64(static_cast<size_t>(M) * groups * sizeof(float));
    auto* x_scales = reinterpret_cast<float*>(base + xq_bytes);
    auto* x_sums = reinterpret_cast<float*>(base + xq_bytes + sc_bytes);

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(groups)),
        [=](sycl::item<2> it) {
            const int r = static_cast<int>(it[0]);
            const int g = static_cast<int>(it[1]);
            const float* src = x + static_cast<size_t>(r) * K + static_cast<size_t>(g) * group_size;
            float amax = 0.0f;
            float sum = 0.0f;
            for (int j = 0; j < group_size; ++j) {
                const float v = src[j];
                amax = sycl::fmax(amax, sycl::fabs(v));
                sum += v;
            }
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            x_scales[static_cast<size_t>(r) * groups + g] = sc;
            x_sums[static_cast<size_t>(r) * groups + g] = sum;
            int8_t* dst = xq + static_cast<size_t>(r) * K + static_cast<size_t>(g) * group_size;
            for (int j = 0; j < group_size; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(src[j] * inv)), -127, 127);
                dst[j] = static_cast<int8_t>(qi);
            }
        });

    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)),
        [=](sycl::item<2> it) {
            const int r = static_cast<int>(it[0]);
            const int n = static_cast<int>(it[1]);
            const int8_t* xqr = xq + static_cast<size_t>(r) * K;
            const uint8_t* cptr = codes + static_cast<size_t>(n) * row_bytes;
            const sycl::half* sptr = scales + static_cast<size_t>(n) * groups;
            const sycl::half* bptr = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const float xs = x_scales[static_cast<size_t>(r) * groups + g];
                const float xm = x_sums[static_cast<size_t>(r) * groups + g];
                const float ws = static_cast<float>(sptr[g]);
                const float wb_c = affine ? (static_cast<float>(bptr[g]) + 8.0f * ws) : 0.0f;
                int32_t dot = 0;
                const int k0 = g * group_size;
                for (int j = 0; j < group_size; j += 2) {
                    const uint8_t byte = cptr[(k0 + j) >> 1];
                    const int32_t q0 = static_cast<int32_t>(byte & 0x0Fu) - 8;
                    const int32_t q1 = static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8;
                    dot += static_cast<int32_t>(xqr[k0 + j]) * q0 + static_cast<int32_t>(xqr[k0 + j + 1]) * q1;
                }
                acc += (static_cast<float>(dot) * xs) * ws + xm * wb_c;
            }
            y[static_cast<size_t>(r) * N + n] = acc;
        });
}

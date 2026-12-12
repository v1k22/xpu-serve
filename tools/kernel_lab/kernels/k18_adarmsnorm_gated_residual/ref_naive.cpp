#include "kernel_api.hpp"
#include <cmath>

void launch_adarmsnorm_gated_residual(
    sycl::queue& q,
    const float* h,
    const float* o,
    const float* gate,
    const float* scale,
    const float* shift,
    float* h_out,
    sycl::half* y,
    int rows,
    int width,
    float eps) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
        const int r = static_cast<int>(idx[0]);
        const size_t base = static_cast<size_t>(r) * width;
        float sq = 0.0f;
        for (int c = 0; c < width; ++c) {
            const float v = h[base + c] + o[base + c] * gate[c];
            h_out[base + c] = v;
            sq += v * v;
        }
        const float inv = sycl::rsqrt(sq / static_cast<float>(width) + eps);
        for (int c = 0; c < width; ++c) {
            y[base + c] = static_cast<sycl::half>(h_out[base + c] * inv * (1.0f + scale[c]) + shift[c]);
        }
    });
}

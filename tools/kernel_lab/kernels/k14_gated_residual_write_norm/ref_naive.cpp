#include "kernel_api.hpp"
#include <cmath>
#include <cstddef>

// Naive unfused baseline (20-pt anchor):
// Pass 1: write r_out = r + gain * sigmoid(scale * v) * y
// Pass 2: re-read r_out to compute RMSNorm and write normed (FP16)
void launch_gated_write_norm(
    sycl::queue& q,
    const float* r,
    const float* v,
    const float* y,
    const float* w,
    float* r_out,
    sycl::half* normed,
    int rows,
    int s,
    int d,
    int w_rows,
    float scale,
    float gain,
    float eps) {
    const size_t total_streams = static_cast<size_t>(rows) * s;
    const size_t total_elems = total_streams * d;
    if (total_elems == 0) return;

    q.parallel_for(sycl::range<1>(total_elems), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const size_t row_s = i / d;
        const size_t c = i % d;
        const size_t t = row_s / s;
        const float gate = gain / (1.0f + sycl::exp(-scale * v[row_s]));
        r_out[i] = r[i] + gate * y[t * d + c];
    });

    constexpr size_t kWg = 128;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_streams * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const size_t row_s = it.get_group_linear_id();
            const size_t lid = it.get_local_linear_id();
            const float* rr = r_out + row_s * d;
            float sum = 0.0f;
            for (size_t c = lid; c < static_cast<size_t>(d); c += kWg) {
                const float x = rr[c];
                sum += x * x;
            }
            const float total = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(total / static_cast<float>(d) + eps);
            const size_t w_idx = (row_s % s) % w_rows;
            const float* wr = w + w_idx * d;
            sycl::half* dst = normed + row_s * d;
            for (size_t c = lid; c < static_cast<size_t>(d); c += kWg) {
                dst[c] = static_cast<sycl::half>(rr[c] * inv * wr[c]);
            }
        });
}

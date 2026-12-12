#include "kernel_api.hpp"
#include <cmath>

// Tuned standalone SYCL 2020 baseline:
// One work-group per row with 128-bit sycl::vec<float, 4> loads/stores when width % 8 == 0
// (keeping 8 values per work-item in registers across the group reduction), general fallback otherwise.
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
    if (width % 8 == 0 && width <= 8192) {
        const size_t wg = static_cast<size_t>(width / 8);
        const int half_w = width / 2;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                using V4 = sycl::vec<float, 4>;
                using H4 = sycl::vec<sycl::half, 4>;
                const int r = static_cast<int>(it.get_group_linear_id());
                const int c = static_cast<int>(it.get_local_linear_id()) * 4;
                const size_t at = static_cast<size_t>(r) * width + c;

                const V4 x0 = *reinterpret_cast<const V4*>(h + at) +
                              *reinterpret_cast<const V4*>(o + at) * *reinterpret_cast<const V4*>(gate + c);
                const V4 x1 = *reinterpret_cast<const V4*>(h + at + half_w) +
                              *reinterpret_cast<const V4*>(o + at + half_w) * *reinterpret_cast<const V4*>(gate + c + half_w);
                *reinterpret_cast<V4*>(h_out + at) = x0;
                *reinterpret_cast<V4*>(h_out + at + half_w) = x1;

                const V4 sqv = x0 * x0 + x1 * x1;
                const float sq = sqv[0] + sqv[1] + sqv[2] + sqv[3];
                const float total = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>{});
                const float inv = sycl::rsqrt(total / static_cast<float>(width) + eps);

                const V4 s0 = *reinterpret_cast<const V4*>(scale + c);
                const V4 s1 = *reinterpret_cast<const V4*>(scale + c + half_w);
                const V4 b0 = *reinterpret_cast<const V4*>(shift + c);
                const V4 b1 = *reinterpret_cast<const V4*>(shift + c + half_w);

                const V4 y0 = x0 * inv * (V4(1.0f) + s0) + b0;
                const V4 y1 = x1 * inv * (V4(1.0f) + s1) + b1;
                *reinterpret_cast<H4*>(y + at) = y0.convert<sycl::half>();
                *reinterpret_cast<H4*>(y + at + half_w) = y1.convert<sycl::half>();
            });
        return;
    }

    constexpr size_t kWg = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int r = static_cast<int>(it.get_group_linear_id());
            const int lid = static_cast<int>(it.get_local_linear_id());
            const size_t base = static_cast<size_t>(r) * width;
            float sq = 0.0f;
            for (int c = lid; c < width; c += static_cast<int>(kWg)) {
                const float v = h[base + c] + o[base + c] * gate[c];
                h_out[base + c] = v;
                sq += v * v;
            }
            const float total = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>{});
            const float inv = sycl::rsqrt(total / static_cast<float>(width) + eps);
            for (int c = lid; c < width; c += static_cast<int>(kWg)) {
                y[base + c] = static_cast<sycl::half>(h_out[base + c] * inv * (1.0f + scale[c]) + shift[c]);
            }
        });
}

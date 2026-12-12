#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (mirrors xpu-serve gated_write_norm):
// - Fast path (d % 8 == 0, d <= 8192, aligned):
//   Single-pass fusion with 1 WG per (row, stream) of d/8 work-items (reqd_sub_group_size(16)).
//   Each work-item owns 8 values in two float4 chunks separated by d/2 -> 256-byte contiguous
//   sub-group reads/writes on Xe2; r_out stays in registers through reduction and normalization
//   so r_out is NEVER re-read from GDDR6!
// - General fallback (any d, any alignment): single-pass fused with register-tiled or 2-pass SLM/register.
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
    if (total_streams == 0 || d <= 0) return;

    auto aligned = [](const void* p, size_t a) {
        return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0;
    };

    const bool fast_ok = (d % 128 == 0) && (d <= 8192) &&
                         aligned(r, 16) && aligned(y, 16) && aligned(w, 16) &&
                         aligned(r_out, 16) && aligned(normed, 8);

    if (fast_ok) {
        using V4 = sycl::vec<float, 4>;
        using H4 = sycl::vec<sycl::half, 4>;
        const size_t wg = static_cast<size_t>(d / 8);  // multiple of 16, <= 1024
        const int half_d = d / 2;

        q.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_streams * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const size_t row_s = it.get_group_linear_id();
                const int c = static_cast<int>(it.get_local_linear_id()) * 4;
                const size_t at = row_s * static_cast<size_t>(d) + static_cast<size_t>(c);
                const float* __restrict__ yr = y + (row_s / static_cast<size_t>(s)) * static_cast<size_t>(d) + c;
                const float gate = gain / (1.0f + sycl::native::exp(-scale * v[row_s]));

                const V4 x0 = *reinterpret_cast<const V4*>(r + at) + gate * *reinterpret_cast<const V4*>(yr);
                const V4 x1 = *reinterpret_cast<const V4*>(r + at + half_d) + gate * *reinterpret_cast<const V4*>(yr + half_d);

                *reinterpret_cast<V4*>(r_out + at) = x0;
                *reinterpret_cast<V4*>(r_out + at + half_d) = x1;

                const V4 sq = x0 * x0 + x1 * x1;
                const float part = (sq[0] + sq[1]) + (sq[2] + sq[3]);
                const float sum = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>());
                const float inv = sycl::rsqrt(sum / static_cast<float>(d) + eps);

                const size_t w_idx = (row_s % static_cast<size_t>(s)) % static_cast<size_t>(w_rows);
                const float* __restrict__ wr = w + w_idx * static_cast<size_t>(d) + c;
                const V4 o0 = x0 * inv * *reinterpret_cast<const V4*>(wr);
                const V4 o1 = x1 * inv * *reinterpret_cast<const V4*>(wr + half_d);

                *reinterpret_cast<H4*>(normed + at) = o0.template convert<sycl::half>();
                *reinterpret_cast<H4*>(normed + at + half_d) = o1.template convert<sycl::half>();
            });
        return;
    }

    // General path for arbitrary d (including odd/unaligned or d > 8192)
    constexpr size_t kWg = 256;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_streams * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t row_s = it.get_group_linear_id();
            const size_t lid = it.get_local_linear_id();
            const size_t t = row_s / static_cast<size_t>(s);
            const size_t base = row_s * static_cast<size_t>(d);
            const float* __restrict__ rr = r + base;
            const float* __restrict__ yt = y + t * static_cast<size_t>(d);
            float* __restrict__ ro = r_out + base;
            const float gate = gain / (1.0f + sycl::exp(-scale * v[row_s]));

            float sq = 0.0f;
            for (size_t c = lid; c < static_cast<size_t>(d); c += kWg) {
                const float val = rr[c] + gate * yt[c];
                ro[c] = val;
                sq += val * val;
            }
            const float total = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(total / static_cast<float>(d) + eps);

            const size_t w_idx = (row_s % static_cast<size_t>(s)) % static_cast<size_t>(w_rows);
            const float* __restrict__ wr = w + w_idx * static_cast<size_t>(d);
            sycl::half* __restrict__ dst = normed + base;
            for (size_t c = lid; c < static_cast<size_t>(d); c += kWg) {
                dst[c] = static_cast<sycl::half>(ro[c] * inv * wr[c]);
            }
        });
}

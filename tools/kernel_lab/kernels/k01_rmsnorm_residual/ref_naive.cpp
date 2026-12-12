#include "kernel_api.hpp"
#include <cmath>

// Baseline parallel SYCL implementation (20-point reference anchor):
// Straightforward 1-work-group-per-row scalar SYCL with plain SLM tree reduction,
// no vectorization, no register caching (2 global passes over out_resid), no subgroup ops.
void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps) {
    constexpr int kWg = 128;
    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(rows) * kWg),
        sycl::range<1>(kWg));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group_linear_id();
            const int tid = static_cast<int>(it.get_local_linear_id());
            const size_t base = r * static_cast<size_t>(hidden);

            float sum_sq = 0.0f;
            for (int c = tid; c < hidden; c += kWg) {
                float val = static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]);
                out_resid[base + c] = static_cast<sycl::half>(val);
                sum_sq += val * val;
            }
            smem[tid] = sum_sq;
            sycl::group_barrier(it.get_group());

            for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                if (tid < stride) smem[tid] += smem[tid + stride];
                sycl::group_barrier(it.get_group());
            }
            const float inv_rms = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);

            for (int c = tid; c < hidden; c += kWg) {
                float val = static_cast<float>(out_resid[base + c]);
                float w = static_cast<float>(weight[c]);
                out_norm[base + c] = static_cast<sycl::half>(val * inv_rms * w);
            }
        });
    });
}

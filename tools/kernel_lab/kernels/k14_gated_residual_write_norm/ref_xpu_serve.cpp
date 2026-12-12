#include "kernel_api.hpp"
#include "backend/sycl/residual/sycl_residual.h"

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k14_gated_residual_write_norm).
// Mirrors sycl_backend.cpp: fused gated_write_norm when it fits, unfused gated_stream_write + rms_norm otherwise.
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
    if (xs::sycl_be::gated_write_norm_fits(d, r, y, w, r_out, normed)) {
        xs::sycl_be::gated_write_norm<sycl::half>(q, r, v, y, w, r_out, normed, rows, s, d, w_rows, scale, gain, eps);
        return;
    }
    xs::sycl_be::gated_stream_write(q, r, v, y, r_out, rows, s, d, scale, gain);
    xs::sycl_be::rms_norm<sycl::half>(q, r_out, w, nullptr, normed, static_cast<int64_t>(rows) * s, d, eps, w_rows);
}

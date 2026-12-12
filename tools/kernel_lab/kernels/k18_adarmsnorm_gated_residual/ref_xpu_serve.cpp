#include "kernel_api.hpp"
#include "backend/sycl/residual/sycl_residual.h"

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k18_adarmsnorm_gated_residual).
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
    xs::sycl_be::adarmsnorm_gated_residual<sycl::half>(
        q, h, o, gate, scale, shift, h_out, y, rows, width, eps, true);
}

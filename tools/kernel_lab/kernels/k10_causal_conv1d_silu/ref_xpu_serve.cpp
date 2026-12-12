#include "kernel_api.hpp"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k10_causal_conv1d_silu).
void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu) {
    xs::sycl_be::causal_conv(q, x, w, state_in, state_out, y, tokens, channels, kernel, silu);
}

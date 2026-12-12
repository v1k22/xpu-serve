#include "kernel_api.hpp"
#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/residual/sycl_residual.h"
#include <cstdint>

namespace {

float* ensure_tmp(sycl::queue& q, size_t elems) {
    static sycl::queue* cached_q = nullptr;
    static float* buf = nullptr;
    static size_t cap = 0;
    if (cached_q != &q || elems > cap) {
        if (buf && cached_q) sycl::free(buf, *cached_q);
        cap = elems;
        buf = static_cast<float*>(sycl::aligned_alloc_device(64, cap * sizeof(float), q));
        cached_q = &q;
    }
    return buf;
}

}  // namespace

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k18_adarmsnorm_gated_residual).
// Mirrors pi05_policy.cpp's current unfused SYCL execution:
//   tmp = o * gate (binary_period Mul)
//   h_out = h + tmp (binary_same Add)
//   one_plus = 1 + scale (precomputed host-side in pi05; computed once per width here)
//   y = rms_norm(h_out, one_plus, shift) -> half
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
    const int64_t n = int64_t{rows} * width;
    float* tmp = ensure_tmp(q, static_cast<size_t>(n + width));
    float* one_plus = tmp + n;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(width)), [=](sycl::id<1> i) {
        one_plus[i] = 1.0f + scale[i];
    });
    xs::sycl_be::binary_period<float>(q, xs::sycl_be::BinaryOp::Mul, o, gate, tmp, n, width);
    xs::sycl_be::binary_same<float>(q, xs::sycl_be::BinaryOp::Add, h, tmp, h_out, n);
    xs::sycl_be::rms_norm<sycl::half>(q, h_out, one_plus, shift, y, rows, width, eps);
}

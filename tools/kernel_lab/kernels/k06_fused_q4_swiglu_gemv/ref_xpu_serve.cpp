#include "kernel_api.hpp"
#include "backend/sycl/gemm/sycl_gemm.h"
#include <cstdint>

namespace {

void* ensure_scratch(sycl::queue& q, size_t bytes) {
    static sycl::queue* cached_q = nullptr;
    static void* buf = nullptr;
    static size_t cap = 0;
    if (bytes == 0) return nullptr;
    if (cached_q != &q || bytes > cap) {
        if (buf && cached_q) sycl::free(buf, *cached_q);
        cap = bytes < (1u << 20) ? (1u << 20) : bytes;
        buf = sycl::aligned_alloc_device(64, cap, q);
        cached_q = &q;
    }
    return buf;
}

}  // namespace

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k06_fused_q4_swiglu_gemv).
// Mirrors sycl_backend.cpp: gemv_quant_xmx_glu for M >= 2 when it fits, gemv_quant_glu otherwise.
void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    xs::sycl_be::QuantWeight wg;
    wg.q4 = true;
    wg.codes = g_codes;
    wg.scales = g_scales;
    wg.biases = g_biases;
    wg.group = group;

    xs::sycl_be::QuantWeight wu;
    wu.q4 = true;
    wu.codes = u_codes;
    wu.scales = u_scales;
    wu.biases = u_biases;
    wu.group = group;

    if (M >= 2 && xs::sycl_be::gemv_quant_xmx_glu_fits(wg, wu, xs::sycl_be::UnaryOp::Silu, N, K)) {
        const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        const xs::sycl_be::XmxDevice dev{cu, int64_t{32} << 20};
        const size_t sb = xs::sycl_be::gemv_quant_xmx_scratch(wg, 2, M, K);
        void* scratch = ensure_scratch(q, sb);
        xs::sycl_be::gemv_quant_xmx_glu<float, float>(
            q, x, wg, wu, xs::sycl_be::UnaryOp::Silu, y, M, N, K, dev, scratch);
        return;
    }
    xs::sycl_be::gemv_quant_glu(q, x, wg, wu, xs::sycl_be::UnaryOp::Silu, y, M, N, K);
}

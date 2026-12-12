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

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k05_q4_gemv).
// Mirrors sycl_backend.cpp: gemv_quant_xmx for M >= 2 when it fits, gemv_quant for M == 1 or odd shapes.
void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    xs::sycl_be::QuantWeight w;
    w.q4 = true;
    w.codes = codes;
    w.scales = scales;
    w.biases = biases;
    w.group = group;

    xs::sycl_be::QuantGemvPart part{w, y, N};
    if (M >= 2 && xs::sycl_be::gemv_quant_xmx_fits(&part, 1, K)) {
        const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        const xs::sycl_be::XmxDevice dev{cu, int64_t{32} << 20};
        const size_t sb = xs::sycl_be::gemv_quant_xmx_scratch(w, 1, M, K);
        void* scratch = ensure_scratch(q, sb);
        xs::sycl_be::gemv_quant_xmx<float, float>(q, x, &part, 1, M, K, dev, scratch);
        return;
    }
    xs::sycl_be::gemv_quant(q, x, w, y, M, N, K);
}

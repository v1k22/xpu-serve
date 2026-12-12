#include "kernel_api.hpp"
#include "backend/sycl/gemm/sycl_gemm.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k23_xmx_gemv_verify).
// Calls xs::sycl_be::gemv_quant_xmx<float, float> directly on all 8 shapes.
void launch_xmx_gemv_verify(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K,
    int group_size) {
    xs::sycl_be::QuantPart<float> part;
    part.w.q4 = true;
    part.w.codes = codes;
    part.w.scales = scales;
    part.w.biases = biases;
    part.w.group = group_size;
    part.y = out;
    part.n = N;

    const auto dev = q.get_device();
    const bool igpu = dev.get_info<sycl::info::device::host_unified_memory>();
    xs::sycl_be::XmxDevice xdev;
    xdev.compute_units = static_cast<int64_t>(dev.get_info<sycl::info::device::max_compute_units>());
    xdev.wide_from = igpu ? 0 : (int64_t{32} << 20);

    xs::sycl_be::gemv_quant_xmx<float, float>(q, x, &part, 1, M, K, xdev, scratch, false);
}

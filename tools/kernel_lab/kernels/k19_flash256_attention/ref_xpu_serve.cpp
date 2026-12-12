#include "kernel_api.hpp"
#include "backend/sycl/attention/sycl_attention.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k19_flash256_attention).
// Calls xs::sycl_be::flash256_attention<half> directly on all 8 shapes.
void launch_flash256_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K_fp16,
    const sycl::half* V_fp16,
    const int8_t* K_i8,
    const int8_t* V_i8,
    const float* K_scales,
    const float* V_scales,
    float* Out,
    float* scratch,
    size_t /*scratch_floats*/,
    int T,
    int N,
    int Hq,
    int Hkv,
    float scale,
    bool kv_i8) {
    xs::sycl_be::AttentionShape s;
    s.tokens = T;
    s.kv_len = N;
    s.q_heads = Hq;
    s.kv_heads = Hkv;
    s.head_dim = 256;
    s.scale = scale;
    s.causal = true;

    xs::sycl_be::AttentionSegment kv;
    kv.k = kv_i8 ? static_cast<const void*>(K_i8) : static_cast<const void*>(K_fp16);
    kv.k_scales = kv_i8 ? static_cast<const void*>(K_scales) : nullptr;
    kv.v = kv_i8 ? static_cast<const void*>(V_i8) : static_cast<const void*>(V_fp16);
    kv.v_scales = kv_i8 ? static_cast<const void*>(V_scales) : nullptr;
    kv.first = 0;
    kv.tokens = T;
    kv.kv_len = N;

    const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    xs::sycl_be::flash256_attention<sycl::half>(q, Q, kv_i8, kv, Out, s, scratch, cu);
}

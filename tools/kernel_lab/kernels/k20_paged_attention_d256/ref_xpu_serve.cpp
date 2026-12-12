#include "kernel_api.hpp"
#include "backend/sycl/attention/sycl_attention.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k20_paged_attention_d256).
// Calls xs::sycl_be::paged_attention directly on all 8 shapes.
void launch_paged_attention_d256(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t /*scratch_floats*/,
    int T,
    int Hq,
    int Hkv,
    int N,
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

    xs::sycl_be::AttentionSegment one;
    one.k = kv_i8 ? static_cast<const void*>(k_i8) : static_cast<const void*>(k_fp16);
    one.k_scales = kv_i8 ? static_cast<const void*>(k_scales) : nullptr;
    one.v = kv_i8 ? static_cast<const void*>(v_i8) : static_cast<const void*>(v_fp16);
    one.v_scales = kv_i8 ? static_cast<const void*>(v_scales) : nullptr;
    one.first = 0;
    one.tokens = T;
    one.kv_len = N;

    const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    xs::sycl_be::paged_attention(q, q_in, kv_i8, one, nullptr, 1, T, out, s, scratch, cu);
}

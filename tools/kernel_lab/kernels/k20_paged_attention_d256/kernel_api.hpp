#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// Causal GQA Decode / Speculative-Verify Attention at head_dim = 256 (Qwen3.5 / Qwen4 / Gemma-4, FP16 & INT8 KV).
// Mirrors xpu-serve's paged_attention contract:
//   q_in     : [T, Hq, 256]    FP32 query vectors (1 <= T <= 16, 64-byte aligned)
//   If kv_i8 == false (FP16 KV cache):
//     k_fp16 : [N, Hkv, 256]   FP16 (64-byte aligned)
//     v_fp16 : [N, Hkv, 256]   FP16 (64-byte aligned)
//     (k_i8, v_i8, k_scales, v_scales are nullptr)
//   If kv_i8 == true (per-row symmetric INT8 KV cache, xpu-serve KvFormat::I8):
//     k_i8     : [N, Hkv, 256] int8_t (64-byte aligned), k_deq = float(k_i8[j, kh, d]) * k_scales[j * Hkv + kh]
//     v_i8     : [N, Hkv, 256] int8_t (64-byte aligned), v_deq = float(v_i8[j, kh, d]) * v_scales[j * Hkv + kh]
//     k_scales : [N, Hkv]      FP32
//     v_scales : [N, Hkv]      FP32
//     (k_fp16, v_fp16 are nullptr)
//   out      : [T, Hq, 256]    FP32 output (64-byte aligned)
//   scratch  : 64-byte-aligned device scratch of at least `scratch_floats` FP32 elements
//              (guaranteed >= 64 * T * Hq * (256 + 2) floats for split-K partial storage)
//
// Semantics (D == 256, causal):
//   Query token t in [0, T) sits at cache position pos = (N - T) + t and attends to keys j in [0, pos].
//   Query head hq in [0, Hq) maps to KV head kh = hq / (Hq / Hkv), where Hq / Hkv in {4, 6, 8}.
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
    size_t scratch_floats,
    int T,
    int Hq,
    int Hkv,
    int N,
    float scale,
    bool kv_i8);

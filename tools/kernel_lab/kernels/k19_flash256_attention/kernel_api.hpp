#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// Causal GQA FlashAttention at head_dim = 256 (Qwen3.5 / Qwen4 / Gemma-4 Prefill, FP16 or per-row INT8 KV).
// Mirrors xpu-serve's flash256_attention<half> contract:
//   Q        : [T, Hq, 256]    FP16 contiguous row-major (64-byte aligned)
//   If kv_i8 == false (FP16 KV cache):
//     K_fp16 : [N, Hkv, 256]   FP16 contiguous row-major (64-byte aligned)
//     V_fp16 : [N, Hkv, 256]   FP16 contiguous row-major (64-byte aligned)
//     (K_i8, V_i8, K_scales, V_scales are nullptr)
//   If kv_i8 == true (per-row symmetric INT8 KV cache, xpu-serve KvFormat::I8):
//     K_i8     : [N, Hkv, 256] int8_t (64-byte aligned), K_deq[j, kh, d] = float(K_i8[j, kh, d]) * K_scales[j * Hkv + kh]
//     V_i8     : [N, Hkv, 256] int8_t (64-byte aligned), V_deq[j, kh, d] = float(V_i8[j, kh, d]) * V_scales[j * Hkv + kh]
//     K_scales : [N, Hkv]      FP32
//     V_scales : [N, Hkv]      FP32
//     (K_fp16, V_fp16 are nullptr)
//   Out      : [T, Hq, 256]    FP32 contiguous row-major (64-byte aligned)
//   scratch  : 64-byte-aligned device scratch of at least `scratch_floats` FP32 elements
//              (guaranteed >= 64 MB / 16M floats for tail-wave splits & partials)
//
// Semantics (D == 256, causal):
//   Query token t in [0, T) sits at cache position pos = (N - T) + t (N >= T) and attends to keys j in [0, pos].
//   Query head h in [0, Hq) maps to KV head kh = h / (Hq / Hkv), where Hq / Hkv in {4, 6, 8}.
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
    size_t scratch_floats,
    int T,
    int N,
    int Hq,
    int Hkv,
    float scale,
    bool kv_i8);

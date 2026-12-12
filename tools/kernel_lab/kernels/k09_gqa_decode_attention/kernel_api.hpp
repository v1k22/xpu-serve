#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// GQA Flash-Decoding Attention with Split-K (FP16 or per-row INT8 KV cache).
//
// Shapes:
//   q_in     : [T, Hq, D]   FP32  — query vectors for T decode/verify tokens (1 <= T <= 8)
//   If kv_i8 == false (FP16 KV cache):
//     k_fp16 : [N, Hkv, D]  FP16  — key cache
//     v_fp16 : [N, Hkv, D]  FP16  — value cache
//     (k_i8, v_i8, k_scales, v_scales are nullptr)
//   If kv_i8 == true (per-row symmetric INT8 KV cache, xpu-serve KvFormat::I8):
//     k_i8     : [N, Hkv, D]  int8_t — key codes, dequantized as float(k_i8[j, kh, d]) * k_scales[j * Hkv + kh]
//     v_i8     : [N, Hkv, D]  int8_t — value codes, dequantized as float(v_i8[j, kh, d]) * v_scales[j * Hkv + kh]
//     k_scales : [N, Hkv]     FP32   — per-(token, kv_head) key scale
//     v_scales : [N, Hkv]     FP32   — per-(token, kv_head) value scale
//     (k_fp16, v_fp16 are nullptr)
//   out      : [T, Hq, D]   FP32  — attention output
//   scratch  : device scratch buffer of at least `scratch_floats` FP32 elements
//              (guaranteed >= T * Hq * 64 * (D + 2) floats for split-K partial storage)
//
// Semantics:
//   - GQA mapping: query head hq in [0, Hq) attends to KV head kh = hq / (Hq / Hkv), with Hq % Hkv == 0.
//   - Query token t in [0, T) sits at cache position pos = (N - T) + t (with N >= T).
//   - If causal == true: query t attends to keys j in [0, pos].
//   - If causal == false: query t attends to all keys j in [0, N - 1].
//   - score(t, hq, j) = scale * dot(Q[t, hq, :], K[j, kh, :])
//   - out[t, hq, :]   = sum_j softmax_j(score(t, hq, j)) * V[j, kh, :]
void launch_gqa_decode_attention(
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
    int D,
    int N,
    float scale,
    bool causal,
    bool kv_i8);

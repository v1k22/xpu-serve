#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// MoE Token-Expert Grouping + Grouped W4A16 Expert GEMM (mirrors xpu-serve expert_gemm_quant).
//
// Inputs:
//   x          : [tokens, K] FP32 — input token activations
//   expert_idx : [tokens, top_k] int32 — expert index in [0, E) for each (token, slot) pair
//   codes      : [E, N, K/2] uint8 — packed 4-bit weights (even col in low nibble 0..3, odd col in high nibble 4..7)
//   scales     : [E, N, K/group_size] FP16 — per-group weight scales
//   biases     : [E, N, K/group_size] FP16 (affine: scale*q + bias) OR nullptr (symmetric: scale*(q - 8))
//   scratch    : pre-allocated 64-byte-aligned device scratch buffer of `scratch_bytes` bytes
//
// Output:
//   out        : [tokens, top_k, N] FP32
//
// For each token t in [0, tokens), slot s in [0, top_k), output feature n in [0, N):
//   e = expert_idx[t * top_k + s]
//   out[(t * top_k + s) * N + n] = sum_{k=0}^{K-1} x[t * K + k] * W_dequant[e, n, k]
// where:
//   q = (k % 2 == 0) ? (codes[((e*N + n)*(K/2)) + k/2] & 0xF)
//                    : (codes[((e*N + n)*(K/2)) + k/2] >> 4)
//   g = k / group_size
//   W_dequant[e, n, k] = (biases != nullptr)
//       ? float(scales[(e*N + n)*(K/group_size) + g]) * float(q) + float(biases[(e*N + n)*(K/group_size) + g])
//       : float(scales[(e*N + n)*(K/group_size) + g]) * (float(q) - 8.0f)
void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int tokens,
    int top_k,
    int E,
    int N,
    int K,
    int group_size);

#pragma once
#include <cstddef>
#include <sycl/sycl.hpp>

// Non-Causal Split-KV Multi-Query Attention at head_dim = 256 (pi0.5 Gemma-2B VLM & 300M Action Expert).
// Mirrors xpu-serve's mqa_attention<float> contract:
//   Q          : [T, Hq, 256]  contiguous row-major sycl::half (64-byte aligned)
//   K1, V1     : [N1, 256]     contiguous row-major sycl::half (64-byte aligned, single KV head Hkv = 1)
//   K2, V2     : [N2, 256]     contiguous row-major sycl::half (64-byte aligned) OR nullptr when N2 == 0
//   key_bias   : [N1 + N2]     FP32 additive bias per key position (e.g. 0.0 or -1e9f for padding) OR nullptr
//   Out        : [T, Hq, 256]  contiguous row-major float
//   scratch    : 64-byte-aligned device scratch of at least `scratch_floats` floats
//                (guaranteed >= 32 * T * Hq * (256 + 2) floats for split-K partial storage)
//
// Semantics (D = 256, Hkv = 1, non-causal):
//   Let N = N1 + N2 and K[j], V[j] be K1[j], V1[j] for j < N1, else K2[j - N1], V2[j - N1].
//   For every query row r = t * Hq + h (0 <= t < T, 0 <= h < Hq):
//     score[j] = scale * dot(Q[r, :], K[j, :]) + (key_bias ? key_bias[j] : 0.0f)
//     Out[r, d] = sum_{j=0}^{N-1} softmax_j(score) * V[j, d]
//
// Constraints:
//   T >= 1, Hq >= 1, N1 >= 1, N2 >= 0, D == 256, Hkv == 1.
//   All non-null pointers are USM device allocations on `q`.
void launch_mqa_attention_d256(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K1,
    const sycl::half* V1,
    int N1,
    const sycl::half* K2,
    const sycl::half* V2,
    int N2,
    const float* key_bias,
    float* Out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    float scale);

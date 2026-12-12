#pragma once
#include <sycl/sycl.hpp>

// Fused Causal / Full Grouped-Query FlashAttention (FP16 Q/K/V -> FP32 Out).
// Matches xpu-serve's flash_attention<half, float> contract:
//   Q:      [T, Hq, D]   contiguous row-major sycl::half (queries)
//   K:      [N, Hkv, D]  contiguous row-major sycl::half (keys, N >= T)
//   V:      [N, Hkv, D]  contiguous row-major sycl::half (values, N >= T)
//   Out:    [T, Hq, D]   contiguous row-major float      (outputs)
//   scale:  attention logit scaling factor (e.g. 1 / sqrt(D))
//   causal: if true, query t in [0, T) sits at key position (N - T) + t and attends
//           only to keys k in [0, (N - T) + t]; if false, attends to all k in [0, N).
//
// Constraints:
//   Hq >= Hkv >= 1, Hq % Hkv == 0; query head h maps to kv_head = h / (Hq / Hkv).
//   1 <= T <= N, 16 <= D <= 128.
//   All pointer parameters are USM device allocations on `q`.
void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal);

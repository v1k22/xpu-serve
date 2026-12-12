#pragma once
#include <sycl/sycl.hpp>

// Non-Causal Multi-Block Self-Attention at head_dim = 72 (pi0.5 SigLIP So400m Vision Tower).
// Mirrors xpu-serve's block_attention_d72<float> contract:
//   Q, K, V : [T, H, D] contiguous row-major sycl::half (64-byte aligned), T = num_blocks * block_size
//   Out     : [T, H, D] contiguous row-major float      (64-byte aligned)
//
// Semantics (non-causal, block-diagonal):
//   Tokens are partitioned into `num_blocks` independent blocks of `block_size` tokens (one block per camera image).
//   Query token t in block b = t / block_size attends to all keys j in [b * block_size, (b + 1) * block_size)
//   for the same head h in [0, H):
//     score[j] = scale * dot(Q[t, h, :], K[j, h, :])
//     Out[t, h, d] = sum_j softmax_j(score) * V[j, h, d]
//
// Constraints:
//   num_blocks >= 1, block_size >= 16, H >= 1, D == 72 (non-power-of-2 head dim!).
//   All pointer parameters are USM device allocations on `q`.
void launch_block_attention_d72(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int num_blocks,
    int block_size,
    int H,
    int D,
    float scale);

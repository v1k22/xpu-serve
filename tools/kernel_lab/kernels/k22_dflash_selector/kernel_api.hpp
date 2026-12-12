#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Fused DFlash-2 speculative drafter candidate selector:
//   scores[i, j, c] = unary[i, c] + sum_{d=0..r-1} pred[sender(i, j), d] * hidden[i, d] * succ[cand[i, c], d]
// where:
//   sender(i, j) = (i == 0) ? anchor[j] : cand[(i - 1) * k + j]
//   unary  : [n, k]    FP32
//   cand   : [n, k]    int32 (in [0, V))
//   anchor : [k]       int32 (in [0, V))
//   hidden : [n, r]    FP32
//   pred   : [V, r]    FP16 codebook
//   succ   : [V, r]    FP16 codebook
//   scores : [n, k, k] FP32 output
// Dynamic shapes: n >= 1, 1 <= k <= 32, r >= 1 (multiple of 16 in perf shapes), V >= 1.
void launch_dflash_selector(
    sycl::queue& q,
    const float* unary,
    const int32_t* cand,
    const int32_t* anchor,
    const float* hidden,
    const sycl::half* pred,
    const sycl::half* succ,
    float* scores,
    int n,
    int k,
    int r,
    int V);

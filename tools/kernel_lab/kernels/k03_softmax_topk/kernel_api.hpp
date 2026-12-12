#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Fused Row Softmax + Deterministic Top-K Selection (FP32).
// Matches xpu-serve's head/router semantics:
//   logits:  [rows, width]  FP32 input logits
//   values:  [rows, k]      FP32 output top-k softmax probabilities, sorted descending
//   indices: [rows, k]      int32_t output column indices of the top-k entries
//
// Semantics for each row r in [0, rows):
//   1. Compute numerically stable softmax probabilities:
//        m = max_c logits[r, c]
//        p[c] = exp(logits[r, c] - m) / sum_j exp(logits[r, j] - m)
//   2. Select the k largest entries by logit/probability value, sorted descending.
//      Ties are broken deterministically in favor of the LOWER column index.
//
// Constraints:
//   rows >= 1, 1 <= k <= min(width, 64), width in [16, 262144].
//   All pointer parameters are USM device allocations on `q`.
void launch_softmax_topk(
    sycl::queue& q,
    const float* logits,
    float* values,
    int32_t* indices,
    int rows,
    int width,
    int k);

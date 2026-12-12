#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Group-wise W4A16 Quantized GEMV: Y [M, N] = X [M, K] @ dequant(W)^T
// Matches xpu-serve's QuantWeight Q4 layout:
//   x:      [M, K]         FP32 row-major activations (1 <= M <= 8)
//   codes:  [N, K / 2]     uint8_t packed 4-bit unsigned codes [0..15]:
//                          even col 2*j   -> low nibble  (byte & 0x0F)
//                          odd  col 2*j+1 -> high nibble (byte >> 4)
//   scales: [N, K / group] sycl::half per-group scale
//   biases: [N, K / group] sycl::half per-group bias, OR nullptr for symmetric Q4
//                          - affine (biases != nullptr):    w = float(scale) * code + float(bias)
//                          - symmetric (biases == nullptr): w = float(scale) * (code - 8)
//   y:      [M, N]         FP32 row-major output
//
// Constraints:
//   1 <= M <= 8, N >= 1, group in {32, 64, 128}, K >= group, K % group == 0.
//   All non-null pointers are USM device allocations on `q`.
void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group);

#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Tiled W4A16 Quantized GEMM (Prefill / Batched): Y [M, N] = X [M, K] @ dequant(W)^T
// Matches xpu-serve's QuantWeight Q4 layout:
//   x:      [M, K]         sycl::half row-major activations
//   codes:  [N, K / 2]     uint8_t packed 4-bit unsigned codes [0..15]
//                          (even col -> low nibble, odd col -> high nibble)
//   scales: [N, K / group] sycl::half per-group scale
//   biases: [N, K / group] sycl::half per-group bias, OR nullptr (symmetric: scale * (q - 8))
//   y:      [M, N]         float row-major output
//
// Constraints:
//   M >= 1, N >= 1, group in {32, 64, 128}, K >= group, K % group == 0.
//   All non-null pointers are USM device allocations on `q`.
void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group);

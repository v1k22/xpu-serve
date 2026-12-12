#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Fused Q4 Gate + Up GEMV with SwiGLU Epilogue:
//   Y [M, N] = silu(X [M, K] @ dequant(Wg)^T) * (X [M, K] @ dequant(Wu)^T)
//   where silu(z) = z / (1 + exp(-z)).
//
// Matches xpu-serve's QuantWeight Q4 layout for both Wg (gate) and Wu (up):
//   x:                   [M, K]         FP32 row-major activations (1 <= M <= 8)
//   g_codes, u_codes:    [N, K / 2]     uint8_t packed 4-bit unsigned codes [0..15]
//                                       (even col -> low nibble, odd col -> high nibble)
//   g_scales, u_scales:  [N, K / group] sycl::half per-group scales
//   g_biases, u_biases:  [N, K / group] sycl::half per-group biases, OR both nullptr (symmetric: scale*(q-8))
//   y:                   [M, N]         FP32 row-major output
//
// Constraints:
//   1 <= M <= 8, N >= 1, group in {32, 64, 128}, K >= group, K % group == 0.
//   All non-null pointers are USM device allocations on `q`.
void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group);

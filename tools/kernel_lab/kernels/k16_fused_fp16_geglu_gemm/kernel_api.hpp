#pragma once
#include <sycl/sycl.hpp>

// Fused FP16 Gate+Up GEMM + GeGLU Epilogue (pi0.5 Gemma-2B VLM & 300M Action Expert):
//   Y [M, N] = half( gelu_tanh(X [M, K] @ Wg [N, K]^T) * (X [M, K] @ Wu [N, K]^T) )
// where gelu_tanh(z) = 0.5 * z * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 * z^3))).
//
// Operands (all USM device allocations on `q`, 64-byte aligned):
//   X  : [M, K] row-major sycl::half
//   Wg : [N, K] row-major sycl::half (gate projection)
//   Wu : [N, K] row-major sycl::half (up projection)
//   Y  : [M, N] row-major sycl::half (fused output, zero intermediate [M, N] global write)
//
// Constraints:
//   M >= 1, N >= 1, K >= 16, K % 16 == 0.
void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* Wg,
    const sycl::half* Wu,
    sycl::half* Y,
    int M,
    int N,
    int K);

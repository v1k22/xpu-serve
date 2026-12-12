#pragma once
#include <sycl/sycl.hpp>

// Dense FP16 GEMM with FP32 accumulation: C [M, N] = A [M, K] @ B [N, K]^T
//
// Semantics for every m in [0, M) and n in [0, N):
//   C[m, n] = sum_{k=0}^{K-1} float(A[m, k]) * float(B[n, k])
//
// All pointer parameters are USM device allocations on `q`.
//   A: [M, K] row-major sycl::half
//   B: [N, K] row-major sycl::half  (transposed B layout, matching nn.Linear / xpu-serve)
//   C: [M, N] row-major float
void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K);

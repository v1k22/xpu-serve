#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// Multi-row group-wise W4A16 quantized GEMV for MTP speculative verification (M = 2..16):
//   Y [M, N] (FP32) = X [M, K] (FP32) @ dequant(W [N, K])^T
// xpu-serve packed Q4 layout:
//   codes  : [N, K / 2]  uint8 (lo nibble = even k, hi nibble = odd k), 64-byte aligned
//   scales : [N, K / G]  sycl::half, 16-byte aligned
//   biases : [N, K / G]  sycl::half (affine when non-null: w = q*s + b; symmetric when null: w = (q - 8)*s)
//   scratch: device scratch buffer (64-byte aligned, >= M*K*2 + (K/G)*32*4 + 4096 bytes)
// Dynamic shapes: M in [1, 32], N % 16 == 0, K % 256 == 0, group_size in {32, 64, 128}.
void launch_xmx_gemv_verify(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K,
    int group_size);

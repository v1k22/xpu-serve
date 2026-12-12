#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// Dynamic Per-Group Symmetric INT8 Activation Quantization + W4A8 GEMM (mirrors xpu-serve w4a8_gemm).
//
// Inputs:
//   x          : [M, K] FP32 — input activations
//   codes      : [N, K/2] uint8 — packed Q4 weights (even col low nibble 0..3, odd col high nibble 4..7)
//   scales     : [N, K/group_size] FP16 — per-group weight scales
//   biases     : [N, K/group_size] FP16 (affine: scale*q + bias) OR nullptr (symmetric: scale*(q - 8))
//   scratch    : pre-allocated 64-byte-aligned device scratch buffer of `scratch_bytes` bytes
//
// Output:
//   y          : [M, N] FP32
//
// Semantics (group_size in {64, 128}, K divisible by group_size):
//   1. Per-(row r, group g) symmetric INT8 activation quantization:
//        amax(r, g)    = max_{j=0}^{G-1} |x[r, g*G + j]|
//        x_scale(r, g) = amax(r, g) / 127.0f
//        x_q(r, k)     = clamp(rint(x[r, k] / x_scale(r, g)), -127, 127)   (0 if amax == 0)
//        x_sum(r, g)   = sum_{j=0}^{G-1} x[r, g*G + j]
//   2. Centered signed 4-bit weight q_s = int(q) - 8 in [-8, +7], with:
//        w_bias_c(n, g) = (biases != nullptr) ? (float(biases[n, g]) + 8.0f * float(scales[n, g])) : 0.0f
//   3. Output:
//        y[r, n] = sum_{g=0}^{K/G - 1} (
//            (x_scale(r, g) * float(scales[n, g])) * sum_{j=0}^{G-1} int32(x_q[r, g*G + j]) * int32(q_s[n, g*G + j])
//            + x_sum(r, g) * w_bias_c(n, g)
//        )
void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K,
    int group_size);

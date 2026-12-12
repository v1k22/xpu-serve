#pragma once
#include <sycl/sycl.hpp>

// Fused multi-stream gated residual write + per-stream RMSNorm (Qwen4 Hyper-Connections).
//
// Inputs:
//   r      : [rows, s, d] FP32 — incoming residual streams
//   v      : [rows, s]    FP32 — per-(row, stream) gate logits
//   y      : [rows, d]    FP32 — branch output (broadcast across all s streams of each row)
//   w      : [w_rows, d]  FP32 — RMSNorm weights; stream j reads row (j % w_rows) of w
//
// Outputs:
//   r_out  : [rows, s, d] FP32 — updated residual streams
//   normed : [rows, s, d] FP16 — RMS-normalized streams scaled by w
//
// For each row t in [0, rows), stream j in [0, s), feature c in [0, d):
//   gate           = gain / (1.0f + exp(-scale * v[t * s + j]))
//   r_out[t, j, c] = r[t, j, c] + gate * y[t, c]
//   rms            = sqrt( (1 / d) * sum_{c=0}^{d-1} r_out[t, j, c]^2 + eps )
//   normed[t,j, c] = half( (r_out[t, j, c] / rms) * w[(j % w_rows) * d + c] )
void launch_gated_write_norm(
    sycl::queue& q,
    const float* r,
    const float* v,
    const float* y,
    const float* w,
    float* r_out,
    sycl::half* normed,
    int rows,
    int s,
    int d,
    int w_rows,
    float scale,
    float gain,
    float eps);

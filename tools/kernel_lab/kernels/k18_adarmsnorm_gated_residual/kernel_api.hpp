#pragma once
#include <sycl/sycl.hpp>

// Fused Gated Residual Add + Adaptive RMSNorm (pi0.5 Action Expert & Flow-Matching DiTs):
//   Inputs:
//     h     : [rows, width] FP32 — incoming residual stream
//     o     : [rows, width] FP32 — branch output (attention or MLP)
//     gate  : [width]       FP32 — per-channel timestep gate (broadcast across rows)
//     scale : [width]       FP32 — per-channel adaptive scale (applied as 1.0f + scale[c])
//     shift : [width]       FP32 — per-channel adaptive shift
//   Outputs:
//     h_out : [rows, width] FP32 — updated residual stream
//     y     : [rows, width] FP16 — modulated RMS-normalized output feeding next projection
//
// Semantics (for each row r in [0, rows), channel c in [0, width)):
//   h_out[r, c] = h[r, c] + o[r, c] * gate[c]
//   rms(r)      = sqrt( (1 / width) * sum_{c=0}^{width-1} h_out[r, c]^2 + eps )
//   y[r, c]     = half( (h_out[r, c] / rms(r)) * (1.0f + scale[c]) + shift[c] )
//
// Constraints:
//   rows >= 1, width >= 1, eps > 0. All pointers are 64-byte-aligned USM device allocations on `q`.
void launch_adarmsnorm_gated_residual(
    sycl::queue& q,
    const float* h,
    const float* o,
    const float* gate,
    const float* scale,
    const float* shift,
    float* h_out,
    sycl::half* y,
    int rows,
    int width,
    float eps);

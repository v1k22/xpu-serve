#pragma once
#include <sycl/sycl.hpp>

// Fused RMSNorm + Residual Add (FP16 inputs/outputs, FP32 internal accumulation).
//
// Semantics for every r in [0, rows) and c in [0, hidden):
//   h[r, c]         = float(x[r, c]) + float(residual[r, c])
//   out_resid[r, c] = sycl::half(h[r, c])
//   rms[r]          = sqrt((1.0f / hidden) * sum_{j=0}^{hidden-1} h[r, j]^2 + eps)
//   out_norm[r, c]  = sycl::half((h[r, c] / rms[r]) * float(weight[c]))
//
// All pointer parameters are USM device allocations on `q`.
// `x`, `residual`, `out_norm`, `out_resid`: row-major [rows, hidden].
// `weight`: [hidden].
void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps);

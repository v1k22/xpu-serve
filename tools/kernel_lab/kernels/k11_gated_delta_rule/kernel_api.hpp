#pragma once
#include <sycl/sycl.hpp>

// Gated DeltaNet Recurrent Rule (FP32, Qwen3.5 / Qwen4 Linear Attention).
// Matches xpu-serve's gated_delta contract:
//   qp:            [T, Hk, Dk]   FP32 queries
//   kp:            [T, Hk, Dk]   FP32 keys
//   vp:            [T, Hv, Dv]   FP32 values
//   g:             [T, Hv]       FP32 log-decay gates (state decay = exp(g[t, hv]))
//   beta:          [T, Hv]       FP32 update step sizes
//   state_in:      [Hv, Dk, Dv]  FP32 initial recurrent state
//   state_out:     [Hv, Dk, Dv]  FP32 final recurrent state after T steps
//   out:           [T, Hv, Dv]   FP32 outputs
//   qk_l2norm_eps: if > 0, L2-normalize q and k per (t, kh) with eps before scaling q by 1/sqrt(Dk);
//                  if <= 0, only scale q by 1/sqrt(Dk).
//
// Constraints:
//   Hv % Hk == 0 (query/key head kh = hv / (Hv / Hk)); T >= 1, 16 <= Dk, Dv <= 256.
//   All pointer parameters are USM device allocations on `q`.
void launch_gated_delta(
    sycl::queue& q,
    const float* qp,
    const float* kp,
    const float* vp,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    float* out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float qk_l2norm_eps);

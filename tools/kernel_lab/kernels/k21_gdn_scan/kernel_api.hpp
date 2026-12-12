#pragma once
#include <cstddef>
#include <sycl/sycl.hpp>

// Chunked 64-Row Gated DeltaNet Prefill Scan (Dk = Dv = 128, Qwen3.5 / Qwen3.8 / Qwen4 Linear Attention).
// Mirrors xpu-serve's gdn_scan contract (sycl_gdn_scan.cpp):
//   y         : [T, C]          FP32 packed [q (Hk*128) | k (Hk*128) | v (Hv*128)], C = (2*Hk + Hv)*128
//                               (q is already L2-normed & scaled by 1/sqrt(128); k is already L2-normed)
//   a         : [T, Hv]         FP32 raw decay logits
//   b         : [T, Hv]         FP32 raw beta logits
//   dt_bias   : [Hv]            FP32 per-head decay bias
//   neg_a     : [Hv]            FP32 per-head negative decay scale (-exp(A_log) < 0)
//   state_in  : [Hv, 128, 128]  FP32 incoming recurrent state S[hv, i, j] (key-major: i in Dk, j in Dv)
//   state_out : [Hv, 128, 128]  FP32 outgoing recurrent state after T tokens (distinct from state_in)
//   out       : [T, Hv, 128]    FP32 output rows
//   scratch   : 64-byte-aligned device scratch of at least `scratch_bytes` bytes
//               (guaranteed >= (T / 64) * Hv * 131072 bytes for chunked pre/scan temporaries)
//
// Semantics (Dk = Dv = 128, T % 64 == 0, Hv % Hk == 0):
//   For each value head hv in [0, Hv), key head kh = hv / (Hv / Hk), starting from S = state_in[hv]:
//   For each token t in [0, T):
//     decay = exp(neg_a[hv] * log(1 + exp(a[t, hv] + dt_bias[hv])))   // softplus in log-decay
//     beta  = 1 / (1 + exp(-b[t, hv]))
//     S[i, j] *= decay                                                // for all i, j in [0, 128)
//     kv[j] = sum_{i=0}^{127} S[i, j] * k[t, kh, i]
//     delta[j] = beta * (v[t, hv, j] - kv[j])
//     S[i, j] += k[t, kh, i] * delta[j]
//     out[t, hv, j] = sum_{i=0}^{127} S[i, j] * q[t, kh, i]
//   state_out[hv] = S
void launch_gdn_scan(
    sycl::queue& q,
    const float* y,
    const float* a,
    const float* b,
    const float* dt_bias,
    const float* neg_a,
    const float* state_in,
    float* state_out,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int T,
    int Hk,
    int Hv);

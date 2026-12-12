#pragma once
#include <sycl/sycl.hpp>

// Stateful Depthwise Causal 1D Convolution with optional fused SiLU (FP32).
// Matches xpu-serve's causal_conv contract:
//   x:         [tokens, channels]     FP32 input sequence
//   w:         [channels, kernel]     FP32 depthwise filter taps
//   state_in:  [kernel - 1, channels] FP32 previous (kernel - 1) input rows
//   state_out: [kernel - 1, channels] FP32 updated last (kernel - 1) rows of [state_in; x]
//   y:         [tokens, channels]     FP32 output sequence
//   silu:      if true, apply silu(acc) = acc / (1 + exp(-acc)) to each output
//
// Semantics (let ext = concat(state_in, x) of shape [tokens + kernel - 1, channels]):
//   For t in [0, tokens), c in [0, channels):
//     acc = sum_{j=0}^{kernel-1} w[c, j] * ext[t + j, c]
//     y[t, c] = silu ? (acc / (1 + exp(-acc))) : acc
//   For r in [0, kernel - 1), c in [0, channels):
//     state_out[r, c] = ext[tokens + r, c]
//
// Constraints: tokens >= 1, channels >= 1, kernel in [2, 16].
// All pointer parameters are USM device allocations on `q`.
void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu);

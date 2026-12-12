#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// Multi-Section & Interleaved Rotary Position Embedding (RoPE, FP32).
// Matches xpu-serve's sycl_rope contract:
//   x, y:      [tokens, heads, dim] contiguous row-major (FP32)
//   positions: [tokens, sections]   contiguous row-major (int32_t)
//   inv_freq:  [rotary / 2] if pair_axes != nullptr, else [rotary / (2 * sections)] (FP32)
//   pair_axes: [rotary / 2] (int32_t) or nullptr
//
// Constraints:
//   0 <= rotary <= dim, rotary is even.
//   If pair_axes == nullptr: sections >= 1 and rotary % (2 * sections) == 0.
//   All non-null pointers are USM device allocations on `q`.
void launch_rope(
    sycl::queue& q,
    const float* x,
    const int32_t* positions,
    const float* inv_freq,
    float* y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* pair_axes,
    bool interleaved);

#pragma once

// What Qwen4's sparse attention needs on the GPU around the selection and attention kernels (sycl_qsa.h): each
// complete group's indexer key, and the step's query positions.

#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// The rows' rotary positions on several axes (SparseAttention's `at` and `pair_axes`): row j's position on axis a is
// pos[j * axes + a] (f32 whole numbers), frequency i reads axis pair_axes[i]. pos null: a row's position is its index.
struct QsaRowPositions {
    const float* pos = nullptr;
    int64_t axes = 0;
    const int32_t* pair_axes = nullptr;
};

// kg [groups, 2 half] f16, rows first .. groups - 1 written (the others untouched): group g's key from the raw indexer
// keys of its rows (`ik` the first `half` values of a row, `iv` the rest, [rows, half] each, T = sycl::half or
// float): the mean of rows group g .. group (g + 1) - 1, RMS-normed (eps) times key_norm, rotate-half RoPE over its
// first rotary_dim values at its first row's position (group g, or that row's positions in `at`; inv_freq
// [rotary_dim / 2]), as graph.h's SparseAttention defines it. One work-group a group key, f32, no atomics: a key is
// the same bits whichever range it is made in.
template <typename T>
void qsa_group_keys(sycl::queue& q, const T* ik, const T* iv, const float* key_norm, const float* inv_freq,
                    const QsaRowPositions& at, sycl::half* kg, int64_t first, int64_t groups, int64_t half,
                    int64_t group, int64_t rotary_dim, float eps);

// pos [tokens] i32: first, first + 1, ...: a step's query positions.
void qsa_positions(sycl::queue& q, int32_t* pos, int64_t tokens, int64_t first);

}  // namespace xs::sycl_be

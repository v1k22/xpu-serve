#pragma once

// The embedding family of the SYCL backend's kernels: a table's rows by token id (a float table, a table of 32-bit
// integers, a quantized table) and each row's predecessor in the step (PrevRow).

#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"

namespace xs::sycl_be {

template <typename T, typename I>
void gather(sycl::queue& q, const T* table, const I* ids, float* out, int64_t n, int64_t width);
// Rows of a table of 32-bit integers, copied as they are.
template <typename I>
void gather_bits(sycl::queue& q, const uint32_t* table, const I* ids, uint32_t* out, int64_t n, int64_t width);

// Rows of a quantized table [rows, width] by id, as f32.
template <typename I>
void gather_quant(sycl::queue& q, const QuantWeight& table, const I* ids, float* out, int64_t count, int64_t width);

// y's row t is x's row t - 1, its row 0 zeros; rows of `width` values.
void prev_row(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width);

}  // namespace xs::sycl_be

#pragma once

// GPTQ (Frantar et al., 2022) for the pack's q4: the columns of a weight w [rows, cols] rounded one at a time, each
// column's rounding error spread over the columns not yet rounded so that the matmul's output error under its inputs'
// statistics, sum over rows of (w_q - w) H (w_q - w)^T with H = X^T X, stays small. Computed in the LDL form QuIP
// showed equal to GPTQ (Chee et al., 2023): with H = (U + I) D (U + I)^T, U strictly upper triangular, column c is
// rounded at its target, w[:, c] + sum over earlier columns i of (w[:, i] - w_q[:, i]) U[i][c], which takes one
// Cholesky factor of H and no inverse. Rows are independent and run in parallel.
//
// The groups are quantize()'s: an f16 bias (the group's minimum) and scale (its range / 15) per group of `group`
// columns, codes 0..15. In column order a group's range comes from its targets when its first column comes; with
// act_order (columns by descending H[c][c], the most active input channels first) from the weight itself, before
// any update. No input scales: a GPTQ weight is an ordinary q4 weight to every kernel.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "quant/quant.h"

namespace xs::quant {

struct GptqOptions {
    // H's diagonal gets this times its mean added (raised tenfold while H is not definite). The paper's 0.01 fits the
    // calibration data closest; 0.1 holds better on text unlike it (Qwen3-8B, KL against f16 on held-out text and
    // chat: 0.032 and 0.021 against 0.035 and 0.022 with 0.01, calibrated on the built-in data).
    double damping = 0.1;
    bool act_order = true;  // columns by descending H[c][c]; the groups' ranges from the weight as it is
    int64_t block = 128;    // columns rounded before their errors reach the columns after them
    // Each group's range: its minimum and maximum (false: the paper's), or that range shrunk around its middle by the
    // factor of 1, 0.95, ..., 0.75 that rounds its values with the least error, each column's weighted by H[c][c].
    bool range_search = true;
};

// What GPTQ needs of one Hessian, shared by the weights that read the same input (q, k and v of an attention).
struct GptqFactor {
    int64_t cols = 0;
    std::vector<int32_t> order;  // the column rounded at each step
    std::unique_ptr<float[]> u;  // U [cols, cols] in that order, row-major: the strictly upper unit factor
    std::vector<float> diag;     // H[c][c], in column order
    double damping = 0;          // the damping that made H definite, as a fraction of its mean diagonal
};

// `hessian` [cols, cols] (symmetric, f32): sum of x x^T over the calibration inputs. A column no input ever lit
// (H[c][c] = 0) is rounded to nearest and spreads nothing.
GptqFactor gptq_factor(std::span<const float> hessian, int64_t cols, const GptqOptions& options);

// q4 storage for a weight of `shape` (rows = matrix_rows(shape)): codes, scales and biases, to be filled.
Quantized allocate_q4(const Dims& shape, int64_t group);

// Rounds rows [first, first + count) of w (a [rows, cols] matrix view of any float storage, quant.h's read_rows) into
// those rows of q (allocate_q4 of w's shape and q.group), with `factor` of their inputs' Hessian.
void gptq_rows(const TensorView& w, int64_t first, int64_t count, const GptqFactor& factor, const GptqOptions& options,
               Quantized& q);

// sum over rows [first, first + count) of (dequant(q) - w) H (dequant(q) - w)^T: the objective GPTQ lowers, for
// reports and tests (count * cols^2 work: give a sample of rows).
double weighted_error(const TensorView& w, const Quantized& q, int64_t first, int64_t count,
                      std::span<const float> hessian);

}  // namespace xs::quant

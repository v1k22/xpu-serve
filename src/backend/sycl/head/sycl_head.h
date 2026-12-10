#pragma once

// The head family of the SYCL backend's kernels, what reads a model's output rows: softmax, the k largest of each row
// (a router's, a vocabulary's), a token sampled from each row of logits, and a row's candidates for the host's sampler.

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"

namespace xs::sycl_be {

// Rows of `width`.
void softmax(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width);
// The k largest per row of x [rows, width]: values and indices [rows, k], largest first, ties to the lower index.
// `scratch`: topk_scratch bytes (0 for most shapes: then it may be null).
size_t topk_scratch(int64_t rows, int64_t width, int64_t k);
void topk(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width, int64_t k,
          void* scratch);
// Sample (graph.h): a token of each row of logits [rows, width] for its draw (u, temperature, top_k, top_p), one
// work-group a row; width at most kSampleMaxWidth (the row sorted in local memory).
constexpr int64_t kSampleMaxWidth = 4096;
void sample(sycl::queue& q, const float* logits, const float* draws, int32_t* tokens, int64_t rows, int64_t width);
// Candidates (graph.h) of each row of logits [rows, width] for its draw (draws [rows, 4]): values and indices
// [rows, k], sums [rows, 6], drawn [rows]. Two launches (sycl_candidates.cpp); `scratch`: candidates_scratch bytes.
// Rows up to 2,097,152 wide, k up to kCandidatesMaxK (candidates_fit).
constexpr int64_t kCandidatesMaxK = 1024;
bool candidates_fit(int64_t width, int64_t k);
size_t candidates_scratch(int64_t rows, int64_t width);
void candidates(sycl::queue& q, const float* logits, const float* draws, float* values, int32_t* indices, float* sums,
                int32_t* drawn, int64_t rows, int64_t width, int64_t k, void* scratch);
// A q8 head's argmax in two stages (sycl_two_stage_head.cpp): its q4 copy gives each column's logit and a bound above
// the q8 head's there, the kTwoStageTop - 1 columns of the largest bounds are rescored with the q8 head's row loop
// (gemv_quant_t's: the bits it gives them), and their best is the q8 head's argmax when it lies above the next
// column's bound; else `ok` is 0 for the row and the caller runs the q8 head.
constexpr int64_t kTwoStageTop = 1024;
constexpr int64_t kTwoStageMinRows = 65536;  // a head at least this wide (a vocabulary)
constexpr int64_t kTwoStageMaxRows = 2;      // x rows a call: where the q8 head runs on gemv_quant_t
struct TwoStageHead {
    QuantWeight q4;                // the copy, round to nearest against f16 scales and biases, group 32
    const uint8_t* err = nullptr;  // [n, k / 32]: a group's largest |q8 - q4| in 255ths of its row's, rounded up
    const float* rows = nullptr;   // [n, 2]: a row's largest |q8 - q4| (rounded up) and its largest |q8|
    int64_t n = 0, k = 0;
};
// Whether a q8 weight [n, k] takes a copy (a pack's group of 32, no input scales, n a vocabulary's).
bool two_stage_head_fits(const QuantWeight& w8, int64_t n, int64_t k);
size_t two_stage_head_bytes(int64_t n, int64_t k);
// Writes the copy of w8 into `storage` (two_stage_head_bytes) and points `h` at it.
void two_stage_head_make(sycl::queue& q, const QuantWeight& w8, int64_t n, int64_t k, void* storage,
                         TwoStageHead& h);
size_t two_stage_head_scratch(int64_t m, int64_t n, int64_t k);
// Of x [m, k] (m up to kTwoStageMaxRows) and w8's copy `h`: each row's argmax and its logit as TopK(1) of x @ w8^T
// gives them where ok[row] is 1.
void two_stage_head_argmax(sycl::queue& q, const float* x, const QuantWeight& w8, const TwoStageHead& h, int64_t m,
                           float* values, int32_t* indices, int32_t* ok, void* scratch);
// The same selection alone: TopK of wide rows (topk() takes it where candidates_fit).
void topk_select(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                 int64_t k, void* scratch);

}  // namespace xs::sycl_be

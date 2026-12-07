#pragma once

// The head family of the SYCL backend's kernels, what reads a model's output rows: softmax, the k largest of each row
// (a router's, a vocabulary's), and a token sampled from each row of logits.

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// Rows of `width`.
void softmax(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width);
// The k largest per row of x [rows, width]: values and indices [rows, k], largest first, ties to the lower index.
// `scratch`: topk_scratch bytes (0 for most shapes: then it may be null).
size_t topk_scratch(int64_t rows, int64_t width);
void topk(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width, int64_t k,
          void* scratch);
// Sample (graph.h): a token of each row of logits [rows, width] for its draw (u, temperature, top_k, top_p), one
// work-group a row; width at most kSampleMaxWidth (the row sorted in local memory).
constexpr int64_t kSampleMaxWidth = 4096;
void sample(sycl::queue& q, const float* logits, const float* draws, int32_t* tokens, int64_t rows, int64_t width);

}  // namespace xs::sycl_be

#pragma once

// What only media encoders and codecs use beside their convolutions (sycl_conv.h): DAC's Snake activation.

#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// y = x + beta[c] sin(alpha[c] x)^2 over n values, c = (i / inner) % channels (graph.h Snake).
void snake(sycl::queue& q, const float* x, const float* alpha, const float* beta, float* y, int64_t n,
           int64_t channels, int64_t inner);

}  // namespace xs::sycl_be

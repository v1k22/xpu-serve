// Snake (graph.h): DAC's activation, x + beta[c] sin(alpha[c] x)^2.

#include "backend/sycl/encoder/sycl_encoder.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"

namespace xs::sycl_be {

void snake(sycl::queue& q, const float* x, const float* alpha, const float* beta, float* y, int64_t n,
           int64_t channels, int64_t inner) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t c = (i / inner) % channels;
        const float s = sycl::sin(alpha[c] * x[i]);
        y[i] = x[i] + beta[c] * s * s;
    });
}

}  // namespace xs::sycl_be

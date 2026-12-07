#pragma once

// What the kernel files of the families launch with: the extensions' namespaces (event-less launches, kernel
// properties), the sub-group size the kernels are written for, ceil_div. Included by .cpp files only.

#include <cstdint>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// Event-less launches (sycl_ext_oneapi_enqueue_functions): the in-order queue orders them, and skipping the event
// makes each launch cheaper on the host.
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSubGroup = 16;

inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

}  // namespace xs::sycl_be

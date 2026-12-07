#pragma once

// The IGC builtins the QSA kernels (sycl_qsa.cpp) use beyond sycl_xmx.h's.

#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_xmx.h"

namespace xs::sycl_be {
typedef unsigned short ushort4_v __attribute__((ext_vector_type(4)));
}  // namespace xs::sycl_be

// A local-memory pointer's address space (as XS_SLM in sycl_xmx.h): pointers left generic cost a run-time address
// space test on every access.
#ifdef __SYCL_DEVICE_ONLY__
#define QSA_SLM __attribute__((opencl_local))
#else
#define QSA_SLM
#endif

// Not in sycl_xmx.h: 4 rows x 16 columns of 16-bit elements, lane l gets column l of the 4 rows.
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort4_v __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
#else
inline xs::sycl_be::ushort4_v __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(long, int, int, int,
                                                                                xs::sycl_be::int2_v) {
    return {};
}
#endif

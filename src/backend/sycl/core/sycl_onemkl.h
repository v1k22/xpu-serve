#pragma once

// What the files that call oneMKL share (gemm/sycl_matmul.cpp, moe/sycl_expert_matmul.cpp,
// attention/sycl_attention_paths.cpp): ordered(), how a call goes on the in-order queue, and align_up, the alignment
// of the pieces of scratch they carve. Included by .cpp files only.

#include <cstddef>
#include <vector>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

inline size_t align_up(size_t n) {
    return (n + 255) & ~size_t{255};
}

// oneMKL submits to the queue it is given, so on the in-order queue its kernels run after everything submitted before
// and before everything after. No barriers around the calls: a barrier between busy kernels stalls the GPU (about
// 50 us each on Arc B390; the two per GEMM were 13 % of a pi05 call).
template <typename Fn>
void ordered(sycl::queue& q, Fn&& gemm) {
    (void)q;
    gemm(std::vector<sycl::event>{});
}

}  // namespace xs::sycl_be

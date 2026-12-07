#pragma once

// The session's device scratch, which the ops that pick among kernels (MatMul, ExpertMatMul, Attention, Conv2d)
// carve their temporaries from.

#include <cstddef>

namespace xs::sycl_be {

// Device scratch memory owned by the session. The pointer stays valid until the next get(); every op on the
// in-order queue may reuse it because ops run one after another.
class Scratch {
public:
    virtual ~Scratch() = default;
    virtual void* get(size_t bytes) = 0;
    // Like get(), in USM host memory (pinned, readable by the device), for small arrays the host writes and kernels
    // read (oneMKL's grouped GEMM parameters).
    virtual void* get_host(size_t bytes) = 0;
};

}  // namespace xs::sycl_be

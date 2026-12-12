#include "kernel_api.hpp"
#include "backend/sycl/head/sycl_head.h"

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k22_dflash_selector).
// Calls xs::sycl_be::dflash_selector directly on all 8 shapes.
void launch_dflash_selector(
    sycl::queue& q,
    const float* unary,
    const int32_t* cand,
    const int32_t* anchor,
    const float* hidden,
    const sycl::half* pred,
    const sycl::half* succ,
    float* scores,
    int n,
    int k,
    int r,
    int /*V*/) {
    xs::sycl_be::SelectorTable pt;
    pt.data = pred;
    pt.dtype = xs::DType::F16;
    xs::sycl_be::SelectorTable st;
    st.data = succ;
    st.dtype = xs::DType::F16;
    xs::sycl_be::dflash_selector(q, unary, cand, anchor, hidden, pt, st, scores, n, k, r);
}

#include "kernel_api.hpp"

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
    q.parallel_for(
        sycl::range<3>(static_cast<size_t>(n), static_cast<size_t>(k), static_cast<size_t>(k)),
        [=](sycl::id<3> idx) {
            const int i = static_cast<int>(idx[0]);
            const int j = static_cast<int>(idx[1]);
            const int c = static_cast<int>(idx[2]);
            const int32_t sid = (i == 0) ? anchor[j] : cand[(i - 1) * k + j];
            const int32_t cid = cand[i * k + c];
            const sycl::half* pr = pred + static_cast<size_t>(sid) * r;
            const sycl::half* sr = succ + static_cast<size_t>(cid) * r;
            const float* hr = hidden + static_cast<size_t>(i) * r;
            float acc = 0.0f;
            for (int d = 0; d < r; ++d) {
                acc += static_cast<float>(pr[d]) * hr[d] * static_cast<float>(sr[d]);
            }
            scores[(i * k + j) * k + c] = unary[i * k + c] + acc;
        });
}

#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

// Naive baseline (20-point reference anchor):
// 1 work-item per (token, head, pair/tail) in a flat 1D launch — recomputes cos/sin
// for every head with integer divisions and scalar 32-bit loads/stores.
void launch_rope(
    sycl::queue& q,
    const float* x,
    const int32_t* positions,
    const float* inv_freq,
    float* y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* pair_axes,
    bool interleaved) {
    if (tokens <= 0 || heads <= 0 || dim <= 0) return;

    const int pairs = rotary / 2;
    const int slots = pairs + (dim - rotary);
    const int width = (pair_axes != nullptr) ? rotary : (rotary / sections);
    const int half_w = width / 2;
    const size_t total = static_cast<size_t>(tokens) * heads * slots;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t gid = idx[0];
        const int j = static_cast<int>(gid % slots);
        const size_t th = gid / slots;
        const int h = static_cast<int>(th % heads);
        const int t = static_cast<int>(th / heads);

        const size_t base = (static_cast<size_t>(t) * heads + h) * dim;
        if (j >= pairs) {
            const int d = rotary + (j - pairs);
            y[base + d] = x[base + d];
            return;
        }

        const int sec = (pair_axes != nullptr) ? 0 : (j / half_w);
        const int c0 = (pair_axes != nullptr) ? j : (j % half_w);
        const int axis = (pair_axes != nullptr) ? pair_axes[j] : sec;
        const float angle = static_cast<float>(positions[static_cast<size_t>(t) * sections + axis]) * inv_freq[c0];
        const float cs = sycl::cos(angle);
        const float sn = sycl::sin(angle);
        const int lo = sec * width + (interleaved ? 2 * c0 : c0);
        const int hi = interleaved ? (lo + 1) : (lo + half_w);

        const float a = x[base + lo];
        const float b = x[base + hi];
        y[base + lo] = a * cs - b * sn;
        y[base + hi] = b * cs + a * sn;
    });
}

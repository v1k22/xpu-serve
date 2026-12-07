// RoPE: each token's rows rotated by its position, on one axis or several (multimodal RoPE), rotate-half or
// interleaved pairs.

#include "backend/sycl/attention/sycl_attention.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"

namespace xs::sycl_be {

// A work-item per token and rotated pair (or element past the rotated part): the angle's cosine and sine are
// computed once and applied to every head. (An item per element computed them twice a pair for each head, with a
// handful of 64-bit divisions: at a prefill's or a policy's sizes that cost more than reading and writing x.)
template <typename X, typename I, typename Y>
void rope(sycl::queue& q, const X* x, const I* positions, const float* inv_freq, Y* y, int64_t tokens,
          int64_t heads, int64_t dim, int64_t rotary, int64_t sections, const int32_t* pair_axes, bool interleaved) {
    const auto width = static_cast<int>(pair_axes != nullptr ? rotary : rotary / sections);
    const int half_w = width / 2;
    const auto pairs = static_cast<int>(rotary / 2);
    const auto rotated = static_cast<int>(rotary);
    const auto h_n = static_cast<int>(heads);
    const auto d_n = static_cast<int>(dim);
    const sycl::range<2> items(static_cast<size_t>(tokens), static_cast<size_t>(pairs + (dim - rotary)));
    syclex::parallel_for(q, items, [=](sycl::id<2> idx) {
        const auto t = static_cast<int64_t>(idx[0]);
        const auto j = static_cast<int>(idx[1]);
        const X* xt = x + t * (h_n * d_n);
        Y* yt = y + t * (h_n * d_n);
        if (j >= pairs) {
            const int d = rotated + (j - pairs);
            for (int h = 0; h < h_n; ++h) yt[h * d_n + d] = static_cast<Y>(xt[h * d_n + d]);
            return;
        }
        const int sec = pair_axes != nullptr ? 0 : j / half_w;
        const int c0 = j % half_w;
        const int64_t axis = pair_axes != nullptr ? pair_axes[j] : sec;
        // f32 angle as Hugging Face computes it (inv_freq @ positions in float32)
        const float angle = static_cast<float>(positions[t * sections + axis]) * inv_freq[c0];
        const float cs = sycl::cos(angle);
        const float sn = sycl::sin(angle);
        const int lo = sec * width + (interleaved ? 2 * c0 : c0);
        const int hi = interleaved ? lo + 1 : lo + half_w;
        for (int h = 0; h < h_n; ++h) {
            const auto a = static_cast<float>(xt[h * d_n + lo]);
            const auto b = static_cast<float>(xt[h * d_n + hi]);
            yt[h * d_n + lo] = static_cast<Y>(a * cs - b * sn);
            yt[h * d_n + hi] = static_cast<Y>(b * cs + a * sn);
        }
    });
}

#define XS_INSTANTIATE_ROPE(X, I, Y)                                                                          \
    template void rope<X, I, Y>(sycl::queue&, const X*, const I*, const float*, Y*, int64_t, int64_t, int64_t, \
                                int64_t, int64_t, const int32_t*, bool);
XS_INSTANTIATE_ROPE(float, int32_t, float)
XS_INSTANTIATE_ROPE(float, int64_t, float)
XS_INSTANTIATE_ROPE(float, int32_t, half)
XS_INSTANTIATE_ROPE(float, int64_t, half)
XS_INSTANTIATE_ROPE(half, int32_t, half)
XS_INSTANTIATE_ROPE(half, int64_t, half)
#undef XS_INSTANTIATE_ROPE

}  // namespace xs::sycl_be

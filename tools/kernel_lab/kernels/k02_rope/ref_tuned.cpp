#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel:
// - Amortizes sycl::sincos(angle) across heads by tiling heads per work-item (head chunking)
//   so we both minimize SFU trig cost AND expose full Xe-core concurrency across tokens x head_tiles.
// - Coalesced float2 vector loads/stores for interleaved pairs and float4 vector copies for unrotated tail.
// - __restrict__ pointers + reqd_sub_group_size(16) + 4-head unrolled inner loop for high GDDR6 MLP.
namespace {

constexpr int kSgSize = 16;

// Choose head chunk size so each work-item amortizes sincos over multiple heads while keeping enough
// work-groups to saturate B60's 20 Xe2 cores.
inline int choose_head_tile(int tokens, int heads, int slots) {
    const int64_t base_items = static_cast<int64_t>(tokens) * slots;
    if (heads >= 16 && base_items >= 65536) return 16;
    if (heads >= 8 && base_items >= 16384) return 8;
    if (heads >= 4 && base_items >= 4096) return 4;
    return 1;
}

template <bool Interleaved, bool HasPairAxes>
void launch_rope_specialized(
    sycl::queue& q,
    const float* __restrict__ x,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    float* __restrict__ y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* __restrict__ pair_axes) {
    const int pairs = rotary / 2;
    const int tail = dim - rotary;
    const int width = HasPairAxes ? rotary : (rotary / sections);
    const int half_w = width / 2;

    // Can vectorize tail with float4 when rotary & dim are multiples of 4 and pointers are 16B aligned
    const bool tail_vec4 = (tail > 0) && ((rotary & 3) == 0) && ((dim & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
    // Can vectorize interleaved pairs with float2 when dim is even and pointers are 8B aligned
    const bool intlv_vec2 = Interleaved && ((dim & 1) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x) & 7u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);

    const int tail_slots = tail_vec4 ? (tail / 4) : tail;
    const int slots = pairs + tail_slots;
    if (slots <= 0) return;

    const int h_tile = choose_head_tile(tokens, heads, slots);
    const int h_chunks = (heads + h_tile - 1) / h_tile;
    const int wg_x = (slots <= 64) ? 64 : ((slots <= 128) ? 128 : 256);
    const int n_tiles_x = (slots + wg_x - 1) / wg_x;

    const size_t global_x = static_cast<size_t>(n_tiles_x) * wg_x;
    const size_t global_y = static_cast<size_t>(tokens) * h_chunks;

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(global_y, global_x), sycl::range<2>(1, wg_x)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSgSize)]] {
            const int j = static_cast<int>(it.get_global_id(1));
            if (j >= slots) return;

            const size_t ty = it.get_global_id(0);
            const int hc = static_cast<int>(ty % h_chunks);
            const int t = static_cast<int>(ty / h_chunks);
            const int h_begin = hc * h_tile;
            const int h_end = sycl::min(h_begin + h_tile, heads);

            const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(heads) * static_cast<size_t>(dim);
            const float* __restrict__ xt = x + tok_off;
            float* __restrict__ yt = y + tok_off;

            if (j >= pairs) {
                const int tj = j - pairs;
                if (tail_vec4) {
                    using float4 = sycl::vec<float, 4>;
                    const int d4 = (rotary / 4) + tj;
                    const int dim4 = dim / 4;
                    const float4* __restrict__ xt4 = reinterpret_cast<const float4*>(xt);
                    float4* __restrict__ yt4 = reinterpret_cast<float4*>(yt);
                    for (int h = h_begin; h < h_end; ++h) {
                        yt4[static_cast<size_t>(h) * dim4 + d4] = xt4[static_cast<size_t>(h) * dim4 + d4];
                    }
                } else {
                    const int d = rotary + tj;
                    for (int h = h_begin; h < h_end; ++h) {
                        yt[static_cast<size_t>(h) * dim + d] = xt[static_cast<size_t>(h) * dim + d];
                    }
                }
                return;
            }

            int sec = 0;
            int c0 = j;
            int axis = 0;
            if constexpr (HasPairAxes) {
                axis = pair_axes[j];
            } else {
                if (sections > 1) {
                    sec = j / half_w;
                    c0 = j - sec * half_w;
                    axis = sec;
                }
            }

            const float angle =
                static_cast<float>(positions[static_cast<size_t>(t) * sections + axis]) * inv_freq[c0];
            float cs = 0.0f;
            const float sn = sycl::sincos(angle, &cs);

            if constexpr (Interleaved) {
                if (intlv_vec2) {
                    using float2 = sycl::vec<float, 2>;
                    const int p_idx = sec * half_w + c0;
                    const int dim2 = dim / 2;
                    const float2* __restrict__ xt2 = reinterpret_cast<const float2*>(xt);
                    float2* __restrict__ yt2 = reinterpret_cast<float2*>(yt);
                    int h = h_begin;
                    for (; h + 3 < h_end; h += 4) {
                        const float2 v0 = xt2[static_cast<size_t>(h + 0) * dim2 + p_idx];
                        const float2 v1 = xt2[static_cast<size_t>(h + 1) * dim2 + p_idx];
                        const float2 v2 = xt2[static_cast<size_t>(h + 2) * dim2 + p_idx];
                        const float2 v3 = xt2[static_cast<size_t>(h + 3) * dim2 + p_idx];
                        yt2[static_cast<size_t>(h + 0) * dim2 + p_idx] =
                            float2(sycl::fma(v0[0], cs, -v0[1] * sn), sycl::fma(v0[1], cs, v0[0] * sn));
                        yt2[static_cast<size_t>(h + 1) * dim2 + p_idx] =
                            float2(sycl::fma(v1[0], cs, -v1[1] * sn), sycl::fma(v1[1], cs, v1[0] * sn));
                        yt2[static_cast<size_t>(h + 2) * dim2 + p_idx] =
                            float2(sycl::fma(v2[0], cs, -v2[1] * sn), sycl::fma(v2[1], cs, v2[0] * sn));
                        yt2[static_cast<size_t>(h + 3) * dim2 + p_idx] =
                            float2(sycl::fma(v3[0], cs, -v3[1] * sn), sycl::fma(v3[1], cs, v3[0] * sn));
                    }
                    for (; h < h_end; ++h) {
                        const float2 v = xt2[static_cast<size_t>(h) * dim2 + p_idx];
                        yt2[static_cast<size_t>(h) * dim2 + p_idx] =
                            float2(sycl::fma(v[0], cs, -v[1] * sn), sycl::fma(v[1], cs, v[0] * sn));
                    }
                    return;
                }
            }

            const int lo = sec * width + (Interleaved ? 2 * c0 : c0);
            const int hi = Interleaved ? (lo + 1) : (lo + half_w);
            int h = h_begin;
            for (; h + 3 < h_end; h += 4) {
                const size_t o0 = static_cast<size_t>(h + 0) * dim;
                const size_t o1 = static_cast<size_t>(h + 1) * dim;
                const size_t o2 = static_cast<size_t>(h + 2) * dim;
                const size_t o3 = static_cast<size_t>(h + 3) * dim;
                const float a0 = xt[o0 + lo], b0 = xt[o0 + hi];
                const float a1 = xt[o1 + lo], b1 = xt[o1 + hi];
                const float a2 = xt[o2 + lo], b2 = xt[o2 + hi];
                const float a3 = xt[o3 + lo], b3 = xt[o3 + hi];
                yt[o0 + lo] = sycl::fma(a0, cs, -b0 * sn);
                yt[o0 + hi] = sycl::fma(b0, cs, a0 * sn);
                yt[o1 + lo] = sycl::fma(a1, cs, -b1 * sn);
                yt[o1 + hi] = sycl::fma(b1, cs, a1 * sn);
                yt[o2 + lo] = sycl::fma(a2, cs, -b2 * sn);
                yt[o2 + hi] = sycl::fma(b2, cs, a2 * sn);
                yt[o3 + lo] = sycl::fma(a3, cs, -b3 * sn);
                yt[o3 + hi] = sycl::fma(b3, cs, a3 * sn);
            }
            for (; h < h_end; ++h) {
                const size_t o = static_cast<size_t>(h) * dim;
                const float a = xt[o + lo];
                const float b = xt[o + hi];
                yt[o + lo] = sycl::fma(a, cs, -b * sn);
                yt[o + hi] = sycl::fma(b, cs, a * sn);
            }
        });
}

}  // namespace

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

    if (interleaved) {
        if (pair_axes != nullptr) {
            launch_rope_specialized<true, true>(q, x, positions, inv_freq, y, tokens, heads, dim, rotary, sections, pair_axes);
        } else {
            launch_rope_specialized<true, false>(q, x, positions, inv_freq, y, tokens, heads, dim, rotary, sections, nullptr);
        }
    } else {
        if (pair_axes != nullptr) {
            launch_rope_specialized<false, true>(q, x, positions, inv_freq, y, tokens, heads, dim, rotary, sections, pair_axes);
        } else {
            launch_rope_specialized<false, false>(q, x, positions, inv_freq, y, tokens, heads, dim, rotary, sections, nullptr);
        }
    }
}

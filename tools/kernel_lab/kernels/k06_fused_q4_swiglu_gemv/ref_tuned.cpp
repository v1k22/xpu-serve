#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (adapted from xpu-serve's gemv_quant_glu):
// - 1 sub-group (16 lanes, reqd_sub_group_size(16)) computes 1 output row's gate AND up dot products together,
//   sharing each activation chunk load across BOTH gate and up weights and fusing silu(gate)*up in registers!
// - Mantissa bit-injection q4_unit(word, j): 0 int->float instructions; 128-bit (M=1) / 64-bit / 32-bit code loads.
namespace {

constexpr int kSg = 16;
constexpr int kSgPerWg = 8;

inline float q4_unit(uint32_t word, int j) {
    const uint32_t m = (4 * j <= 19) ? (word << (19 - 4 * j)) : (word >> (4 * j - 19));
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

template <bool Affine, int M, int CB>
void launch_glu_t(
    sycl::queue& q,
    const float* __restrict__ x,
    const uint8_t* __restrict__ g_codes,
    const sycl::half* __restrict__ g_scales,
    const sycl::half* __restrict__ g_biases,
    const uint8_t* __restrict__ u_codes,
    const sycl::half* __restrict__ u_scales,
    const sycl::half* __restrict__ u_biases,
    float* __restrict__ y,
    int N,
    int K,
    int group) {
    constexpr int kWords = CB / 4;
    constexpr int kChunk = 2 * CB;
    const int groups = K / group;
    const int row_bytes = K / 2;
    const int wgs = (N + kSgPerWg - 1) / kSgPerWg;
    const int shift = (group == 32) ? 5 : ((group == 64) ? 6 : 7);

    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(wgs) * kSgPerWg * kSg),
        sycl::range<1>(kSgPerWg * kSg));

    q.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int n = static_cast<int>(it.get_group_linear_id()) * kSgPerWg + sgid;
        if (n >= N) return;

        float acc_g[M];
        float acc_u[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        const size_t c_row = static_cast<size_t>(n) * row_bytes;
        const size_t g_row = static_cast<size_t>(n) * groups;

        for (int k0 = lane * kChunk; k0 < K; k0 += kSg * kChunk) {
            const int g = k0 >> shift;
            const auto gc = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(g_codes + c_row + (k0 / 2));
            const auto uc = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(u_codes + c_row + (k0 / 2));
            const float gsc = static_cast<float>(g_scales[g_row + g]);
            const float gbi = Affine ? static_cast<float>(g_biases[g_row + g]) : (-8.0f * gsc);
            const float usc = static_cast<float>(u_scales[g_row + g]);
            const float ubi = Affine ? static_cast<float>(u_biases[g_row + g]) : (-8.0f * usc);

            if constexpr (M == 1) {
                float xv[kChunk];
                const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k0);
                float xsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kChunk / 4; ++i) {
                    const sycl::vec<float, 4> v = xp[i];
                    xv[4 * i + 0] = v[0]; xv[4 * i + 1] = v[1];
                    xv[4 * i + 2] = v[2]; xv[4 * i + 3] = v[3];
                    xsum += (v[0] + v[1]) + (v[2] + v[3]);
                }
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t gu = gc[i];
                    const uint32_t uu = uc[i];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float xval = xv[8 * i + j];
                        dg = sycl::fma(q4_unit(gu, j), xval, dg);
                        du = sycl::fma(q4_unit(uu, j), xval, du);
                    }
                }
                acc_g[0] = sycl::fma(16.0f * gsc, dg, sycl::fma(gbi - 16.0f * gsc, xsum, acc_g[0]));
                acc_u[0] = sycl::fma(16.0f * usc, du, sycl::fma(ubi - 16.0f * usc, xsum, acc_u[0]));
            } else {
                float wg[kChunk], wu[kChunk];
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t gu = gc[i];
                    const uint32_t uu = uc[i];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        wg[8 * i + j] = q4_unit(gu, j);
                        wu[8 * i + j] = q4_unit(uu, j);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    float xv[kChunk];
                    const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + static_cast<size_t>(m) * K + k0);
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kChunk / 4; ++i) {
                        const sycl::vec<float, 4> v = xp[i];
                        xv[4 * i + 0] = v[0]; xv[4 * i + 1] = v[1];
                        xv[4 * i + 2] = v[2]; xv[4 * i + 3] = v[3];
                        xsum += (v[0] + v[1]) + (v[2] + v[3]);
                    }
                    float dg = 0.0f, du = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kChunk; ++i) {
                        dg = sycl::fma(wg[i], xv[i], dg);
                        du = sycl::fma(wu[i], xv[i], du);
                    }
                    acc_g[m] = sycl::fma(16.0f * gsc, dg, sycl::fma(gbi - 16.0f * gsc, xsum, acc_g[m]));
                    acc_u[m] = sycl::fma(16.0f * usc, du, sycl::fma(ubi - 16.0f * usc, xsum, acc_u[m]));
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float gv = sycl::reduce_over_group(sg, acc_g[m], sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, acc_u[m], sycl::plus<float>());
            if (lane == 0) {
                y[static_cast<size_t>(m) * N + n] = (gv / (1.0f + sycl::exp(-gv))) * uv;
            }
        }
    });
}

template <bool Affine>
void dispatch_m(
    sycl::queue& q, const float* x,
    const uint8_t* gc, const sycl::half* gs, const sycl::half* gb,
    const uint8_t* uc, const sycl::half* us, const sycl::half* ub,
    float* y, int M, int N, int K, int group) {
    const bool align16 = ((K % 32) == 0) && (((K / 2) % 16) == 0) &&
                         ((reinterpret_cast<uintptr_t>(gc) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(uc) & 15u) == 0);
    const bool align8 = ((K % 16) == 0) && (((K / 2) % 8) == 0) &&
                        ((reinterpret_cast<uintptr_t>(gc) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(uc) & 7u) == 0);
    switch (M) {
        case 1:
            if (align16) launch_glu_t<Affine, 1, 16>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            else launch_glu_t<Affine, 1, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            return;
        case 2:
            if (align8) launch_glu_t<Affine, 2, 8>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            else launch_glu_t<Affine, 2, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            return;
        case 3:
            if (align8) launch_glu_t<Affine, 3, 8>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            else launch_glu_t<Affine, 3, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group);
            return;
        case 4: launch_glu_t<Affine, 4, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); return;
        case 5: launch_glu_t<Affine, 5, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); return;
        case 6: launch_glu_t<Affine, 6, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); return;
        case 7: launch_glu_t<Affine, 7, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); return;
        default: launch_glu_t<Affine, 8, 4>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); return;
    }
}

}  // namespace

void launch_q4_swiglu_gemv(
    sycl::queue& q, const float* x,
    const uint8_t* g_codes, const sycl::half* g_scales, const sycl::half* g_biases,
    const uint8_t* u_codes, const sycl::half* u_scales, const sycl::half* u_biases,
    float* y, int M, int N, int K, int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (g_biases != nullptr) {
        dispatch_m<true>(q, x, g_codes, g_scales, g_biases, u_codes, u_scales, u_biases, y, M, N, K, group);
    } else {
        dispatch_m<false>(q, x, g_codes, g_scales, nullptr, u_codes, u_scales, nullptr, y, M, N, K, group);
    }
}

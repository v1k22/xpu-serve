#include "kernel_api.hpp"
#include <algorithm>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (adapted from xpu-serve's sycl_gemv_rows.h):
// - Sub-group size 16, 8 sub-groups/WG (128 threads/WG), R=2 rows per sub-group so activations load once for R rows
// - Mantissa bit-injection q4_unit(word, j): turns 4-bit nibble q into 1 + q/16 with zero int->float conversion
//   dot(w, x) = 16 * sc * dot(u, x) + (bi - 16 * sc) * sum(x)
// - 128-bit (M=1, 16B=32 cols) / 64-bit (M=2..3, 8B=16 cols) / 32-bit (M=4..8, 4B=8 cols) coalesced code loads
// - Separate M specialization (M=1..8) and Symmetric vs Affine specialization; handles arbitrary odd N & any K%group==0
namespace {

constexpr int kSgSize = 16;
constexpr int kSgPerWg = 8;

inline float q4_unit(uint32_t word, int j) {
    const uint32_t m = (4 * j <= 19) ? (word << (19 - 4 * j)) : (word >> (4 * j - 19));
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

template <bool Affine, int M, int R, int CB>
void launch_q4_specialized(
    sycl::queue& q,
    const float* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const sycl::half* __restrict__ scales,
    const sycl::half* __restrict__ biases,
    float* __restrict__ y,
    int N,
    int K,
    int group) {
    constexpr int kWords = CB / 4;
    constexpr int kChunk = 2 * CB;  // columns per lane per step (8, 16, or 32 <= min group=32)
    constexpr int kWgRows = kSgPerWg * R;

    const int groups = K / group;
    const int row_bytes = K / 2;
    const int wgs = (N + kWgRows - 1) / kWgRows;
    const int shift = (group == 32) ? 5 : ((group == 64) ? 6 : 7);

    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(wgs) * kSgPerWg * kSgSize),
        sycl::range<1>(kSgPerWg * kSgSize));

    q.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSgSize)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int row0 = (static_cast<int>(it.get_group_linear_id()) * kSgPerWg + sgid) * R;
        if (row0 >= N) return;

        int rows[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            rows[r] = sycl::min(row0 + r, N - 1);
        }

        float acc[R][M];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
        }

        for (int k0 = lane * kChunk; k0 < K; k0 += kSgSize * kChunk) {
            const int g = k0 >> shift;
            if constexpr (M == 1) {
                float xv[kChunk];
                const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k0);
                float xsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kChunk / 4; ++i) {
                    const sycl::vec<float, 4> v = xp[i];
                    xv[4 * i + 0] = v[0];
                    xv[4 * i + 1] = v[1];
                    xv[4 * i + 2] = v[2];
                    xv[4 * i + 3] = v[3];
                    xsum += (v[0] + v[1]) + (v[2] + v[3]);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const size_t c_idx = static_cast<size_t>(rows[r]) * row_bytes + (k0 / 2);
                    const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(codes + c_idx);
                    const size_t g_idx = static_cast<size_t>(rows[r]) * groups + g;
                    const float sc = static_cast<float>(scales[g_idx]);
                    const float bi = Affine ? static_cast<float>(biases[g_idx]) : (-8.0f * sc);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kWords; ++i) {
                        const uint32_t u = c[i];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                        }
                    }
                    acc[r][0] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum, acc[r][0]));
                }
            } else {
                float wv[R][kChunk];
                float sc_arr[R];
                float bi_arr[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const size_t c_idx = static_cast<size_t>(rows[r]) * row_bytes + (k0 / 2);
                    const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(codes + c_idx);
                    const size_t g_idx = static_cast<size_t>(rows[r]) * groups + g;
                    sc_arr[r] = static_cast<float>(scales[g_idx]);
                    bi_arr[r] = Affine ? static_cast<float>(biases[g_idx]) : (-8.0f * sc_arr[r]);
                    #pragma unroll
                    for (int i = 0; i < kWords; ++i) {
                        const uint32_t u = c[i];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            wv[r][8 * i + j] = q4_unit(u, j);
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    float xv[kChunk];
                    const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(
                        x + static_cast<size_t>(m) * K + k0);
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kChunk / 4; ++i) {
                        const sycl::vec<float, 4> v = xp[i];
                        xv[4 * i + 0] = v[0];
                        xv[4 * i + 1] = v[1];
                        xv[4 * i + 2] = v[2];
                        xv[4 * i + 3] = v[3];
                        xsum += (v[0] + v[1]) + (v[2] + v[3]);
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < kChunk; ++i) {
                            dot = sycl::fma(wv[r][i], xv[i], dot);
                        }
                        acc[r][m] = sycl::fma(16.0f * sc_arr[r], dot, sycl::fma(bi_arr[r] - 16.0f * sc_arr[r], xsum, acc[r][m]));
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0 && row0 + r < N) {
                    y[static_cast<size_t>(m) * N + (row0 + r)] = sum;
                }
            }
        }
    });
}

template <bool Affine>
void dispatch_m(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    // Check alignment for CB=16 (kChunk=32, 16-byte code loads) vs CB=8 vs CB=4
    const bool align16 = ((K % 32) == 0) && (((K / 2) % 16) == 0) &&
                         ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);
    const bool align8 = ((K % 16) == 0) && (((K / 2) % 8) == 0) &&
                        ((reinterpret_cast<uintptr_t>(codes) & 7u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

    switch (M) {
        case 1:
            if (align16) launch_q4_specialized<Affine, 1, 2, 16>(q, x, codes, scales, biases, y, N, K, group);
            else launch_q4_specialized<Affine, 1, 2, 4>(q, x, codes, scales, biases, y, N, K, group);
            return;
        case 2:
            if (align8) launch_q4_specialized<Affine, 2, 2, 8>(q, x, codes, scales, biases, y, N, K, group);
            else launch_q4_specialized<Affine, 2, 2, 4>(q, x, codes, scales, biases, y, N, K, group);
            return;
        case 3:
            if (align8) launch_q4_specialized<Affine, 3, 4, 8>(q, x, codes, scales, biases, y, N, K, group);
            else launch_q4_specialized<Affine, 3, 2, 4>(q, x, codes, scales, biases, y, N, K, group);
            return;
        case 4: launch_q4_specialized<Affine, 4, 2, 4>(q, x, codes, scales, biases, y, N, K, group); return;
        case 5: launch_q4_specialized<Affine, 5, 2, 4>(q, x, codes, scales, biases, y, N, K, group); return;
        case 6: launch_q4_specialized<Affine, 6, 2, 4>(q, x, codes, scales, biases, y, N, K, group); return;
        case 7: launch_q4_specialized<Affine, 7, 2, 4>(q, x, codes, scales, biases, y, N, K, group); return;
        default: launch_q4_specialized<Affine, 8, 2, 4>(q, x, codes, scales, biases, y, N, K, group); return;
    }
}

}  // namespace

void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (biases != nullptr) {
        dispatch_m<true>(q, x, codes, scales, biases, y, M, N, K, group);
    } else {
        dispatch_m<false>(q, x, codes, scales, nullptr, y, M, N, K, group);
    }
}

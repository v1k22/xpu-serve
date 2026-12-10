// SignMatMul (graph.h): x times a one-bit weight (a sign a column, a scale a row).
//   - 1 row (or non-XMX / K not a multiple of 512): 12-bit bit-plane popcount path (bandwidth-bound at 1 row).
//   - 2+ rows on XMX with K a multiple of 512: f16 DPAS path reading the 1-bit signs once per up to 16 rows of x
//     (unpacking each bit to +-1.0f16 in 3 instructions per pair), keeping multi-row shortlists bandwidth-bound.

#include "backend/sycl/gemm/sycl_gemm.h"

#include <algorithm>
#include <cstdint>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace intelex = sycl::ext::intel::experimental;

constexpr int kSignBits = 12;
constexpr int kSignPrepGroup = 256;
constexpr int kSignWords = 16;  // sign words per load (512 columns = 64 bytes)
constexpr int kSignMaxBatch = 8;
constexpr int kSignXmxChunk = 16;  // max rows per XMX pass (2 DPAS chains of 8)

struct SignRow {
    float step;
    int32_t sum;
};

constexpr size_t kSignHeadersBytes = 64;
static_assert(kSignMaxBatch * sizeof(SignRow) == kSignHeadersBytes);
static_assert(kSignXmxChunk * sizeof(float) == kSignHeadersBytes);

int64_t sign_plane_words(int64_t k) {
    return ceil_div(k / 32, kSignWords) * kSignWords;
}

// ---- XMX DPAS path (multi-row, K % 512 == 0) ----

// Normalizes each row by its peak |x| (preventing f16 overflow/underflow) and permutes each 16-column block to
// (0, 8, 1, 9, ..., 7, 15) so DPAS B unpacking from 16 sign bits needs 3 bit-ops per pair.
void sign_prep_xmx(sycl::queue& q, const float* x, float* row_scales, half* xh, int64_t batch, int64_t k) {
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(batch * kSignPrepGroup), kSignPrepGroup),
                      [=](sycl::nd_item<1> it) {
        const auto group = it.get_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lane = static_cast<int64_t>(it.get_local_id(0));
        const float* xr = x + r * k;
        half* yr = xh + r * k;
        float peak = 0.0f;
        for (int64_t c = lane; c < k; c += kSignPrepGroup) peak = sycl::fmax(peak, sycl::fabs(xr[c]));
        peak = sycl::reduce_over_group(group, peak, sycl::maximum<float>());
        if (lane == 0) row_scales[r] = peak;
        const float inv = peak > 0.0f ? 1.0f / peak : 0.0f;
        for (int64_t c = lane; c < k; c += kSignPrepGroup) {
            const int64_t src = (c & ~int64_t{15}) + ((c & 15) >> 1) + ((c & 1) << 3);
            yr[c] = static_cast<half>(xr[src] * inv);
        }
    });
}

template <int MT>
struct SignXmxKernel {
    const uint32_t* signs;
    const float* scales;
    const float* row_scales;
    const half* xh;
    float* y;
    int64_t batch, n, k;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    static short8_v a_tile(const ushort8_v& a) { return __builtin_bit_cast(short8_v, a); }

    static int8_v unpack_16(uint32_t w16) {
        int8_v bq;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bq[j] = static_cast<int>(0xBC00BC00u ^ (((w16 >> j) & 0x00010001u) << 15));
        }
        return bq;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto row = static_cast<int64_t>(it.get_global_id(0));
        const int64_t safe_row = sycl::min(row, n - 1);
        const int64_t words = k / 32;
        const uint32_t* s = signs + safe_row * words;
        const int x_width = static_cast<int>(k * 2) - 1;
        const int x_height = static_cast<int>(batch) - 1;
        const auto x_base = reinterpret_cast<long>(xh);
        float8_v acc[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        using Words = sycl::vec<uint32_t, kSignWords>;
        for (int64_t w = 0; w < words; w += kSignWords) {
            const Words b = *reinterpret_cast<const Words*>(s + w);
            #pragma unroll
            for (int i = 0; i < kSignWords; ++i) {
                const uint32_t word = b[i];
                const int col0 = static_cast<int>((w + i) * 32);
                const uint32_t w_lo = (word & 0x00FFu) | ((word & 0xFF00u) << 8);
                const uint32_t w_hi = ((word >> 16) & 0x00FFu) | ((word >> 8) & 0x00FF0000u);
                const int8_v b0 = unpack_16(w_lo);
                const int8_v b1 = unpack_16(w_hi);
                if constexpr (MT == 1) {
                    const ushort8_v a0 = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        x_base, x_width, x_height, x_width, int2_v{col0, 0});
                    acc[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[0], a_tile(a0), b0);
                    const ushort8_v a1 = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        x_base, x_width, x_height, x_width, int2_v{col0 + 16, 0});
                    acc[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[0], a_tile(a1), b1);
                } else {
                    const ushort16_v a0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, x_width, x_height, x_width, int2_v{col0, 0});
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        ushort8_v a;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) a[r] = a0[8 * t + r];
                        acc[t] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[t], a_tile(a), b0);
                    }
                    const ushort16_v a1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, x_width, x_height, x_width, int2_v{col0 + 16, 0});
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        ushort8_v a;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) a[r] = a1[8 * t + r];
                        acc[t] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[t], a_tile(a), b1);
                    }
                }
            }
        }
        if (row >= n) return;
        const float sc = scales[row];
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t rr = t * 8 + r;
                if (rr < batch) y[rr * n + row] = sc * row_scales[rr] * acc[t][r];
            }
        }
    }
};

// ---- Popcount path (1 row, non-XMX, or K not a multiple of 512) ----

void sign_planes_batch(sycl::queue& q, const float* x, SignRow* headers, uint32_t* planes, int64_t batch, int64_t k) {
    const int64_t words = k / 32;
    const int64_t stride = sign_plane_words(k);
    const int64_t row_planes = kSignBits * stride;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(batch * kSignPrepGroup), kSignPrepGroup),
                      [=](sycl::nd_item<1> it) {
        const auto group = it.get_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lane = static_cast<int64_t>(it.get_local_id(0));
        const float* xr = x + r * k;
        uint32_t* pr = planes + r * row_planes;
        float peak = 0.0f;
        for (int64_t c = lane; c < k; c += kSignPrepGroup) peak = sycl::fmax(peak, sycl::fabs(xr[c]));
        peak = sycl::reduce_over_group(group, peak, sycl::maximum<float>());
        const auto top = static_cast<float>((1 << (kSignBits - 1)) - 1);
        const float to_int = peak > 0.0f ? top / peak : 0.0f;
        int32_t sum = 0;
        for (int64_t w = lane; w < stride; w += kSignPrepGroup) {
            uint32_t plane[kSignBits] = {};
            if (w < words) {
                for (int c = 0; c < 32; ++c) {
                    const auto v = static_cast<int32_t>(sycl::rint(xr[w * 32 + c] * to_int));
                    sum += v;
                    for (int p = 0; p < kSignBits; ++p) plane[p] |= ((static_cast<uint32_t>(v) >> p) & 1u) << c;
                }
            }
            for (int p = 0; p < kSignBits; ++p) pr[p * stride + w] = plane[p];
        }
        sum = sycl::reduce_over_group(group, sum, sycl::plus<int32_t>());
        if (lane == 0) {
            headers[r].step = peak / top;
            headers[r].sum = sum;
        }
    });
}

template <int B, bool WIDE>
void sign_scores_batch(sycl::queue& q, const uint32_t* signs, const float* scales, const SignRow* headers,
                       const uint32_t* planes, float* y, int64_t n, int64_t k) {
    const int64_t words = k / 32;
    const int64_t stride = sign_plane_words(k);
    const int64_t row_planes = kSignBits * stride;
    const auto lanes = static_cast<size_t>(ceil_div(n, kSubGroup) * kSubGroup);
    syclex::nd_launch(q, sycl::nd_range<1>(lanes, kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto row = static_cast<int64_t>(it.get_global_id(0));
        if (row >= n) return;
        const uint32_t* s = signs + row * words;
        int32_t pos[B] = {};
        int64_t w = 0;
        if constexpr (WIDE) {
            using Words = sycl::vec<uint32_t, kSignWords>;
            for (; w < words; w += kSignWords) {
                const Words b = *reinterpret_cast<const Words*>(s + w);
                #pragma unroll
                for (int r = 0; r < B; ++r) {
                    const uint32_t* pr = planes + r * row_planes;
                    int32_t chunk = 0;
                    #pragma unroll
                    for (int p = 0; p < kSignBits; ++p) {
                        const Words hits = sycl::popcount(b & *reinterpret_cast<const Words*>(pr + p * stride + w));
                        int32_t cnt = 0;
                        #pragma unroll
                        for (int j = 0; j < kSignWords; ++j) cnt += static_cast<int32_t>(hits[j]);
                        if (p + 1 == kSignBits) {
                            chunk -= cnt << p;
                        } else {
                            chunk += cnt << p;
                        }
                    }
                    pos[r] += chunk;
                }
            }
        }
        for (; w < words; ++w) {
            const uint32_t bw = s[w];
            #pragma unroll
            for (int r = 0; r < B; ++r) {
                const uint32_t* pr = planes + r * row_planes;
                int32_t chunk = 0;
                #pragma unroll
                for (int p = 0; p < kSignBits; ++p) {
                    const int32_t cnt = static_cast<int32_t>(sycl::popcount(bw & pr[p * stride + w]));
                    if (p + 1 == kSignBits) {
                        chunk -= cnt << p;
                    } else {
                        chunk += cnt << p;
                    }
                }
                pos[r] += chunk;
            }
        }
        const float sc = scales[row];
        #pragma unroll
        for (int r = 0; r < B; ++r) {
            y[r * n + row] = sc * headers[r].step * static_cast<float>(2 * pos[r] - headers[r].sum);
        }
    });
}

template <bool WIDE>
void dispatch_batch(sycl::queue& q, const uint32_t* signs, const float* scales, const SignRow* headers,
                    const uint32_t* planes, float* y, int64_t batch, int64_t n, int64_t k) {
    switch (batch) {
        case 1: return sign_scores_batch<1, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 2: return sign_scores_batch<2, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 3: return sign_scores_batch<3, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 4: return sign_scores_batch<4, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 5: return sign_scores_batch<5, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 6: return sign_scores_batch<6, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 7: return sign_scores_batch<7, WIDE>(q, signs, scales, headers, planes, y, n, k);
        case 8: return sign_scores_batch<8, WIDE>(q, signs, scales, headers, planes, y, n, k);
        default: fail("sign_matmul: unexpected batch ", batch);
    }
}

}  // namespace

size_t sign_matmul_scratch(int64_t k) {
    const size_t pop =
        kSignHeadersBytes + static_cast<size_t>(kSignMaxBatch * kSignBits * sign_plane_words(k)) * sizeof(uint32_t);
    const size_t xmx = kSignHeadersBytes + static_cast<size_t>(kSignXmxChunk * k) * sizeof(half);
    return std::max(pop, xmx);
}

void sign_matmul(sycl::queue& q, const float* x, const uint32_t* signs, const float* scales, float* y, int64_t m,
                 int64_t n, int64_t k, void* scratch, bool xmx) {
    XS_CHECK(k % 32 == 0 && k < (int64_t{1} << 19), "sign_matmul: K ", k, " is not a multiple of 32 under 2^19");
    const bool use_xmx = xmx && m >= 2 && k % (kSignWords * 32) == 0 && k * 2 < (int64_t{1} << 24) &&
                         reinterpret_cast<uintptr_t>(signs) % 64 == 0 &&
                         reinterpret_cast<uintptr_t>(scratch) % 64 == 0;
    if (use_xmx) {
        auto* row_scales = static_cast<float*>(scratch);
        auto* xh = reinterpret_cast<half*>(static_cast<char*>(scratch) + kSignHeadersBytes);
        constexpr int kXmxSgPerWg = 4;
        const size_t wg = kXmxSgPerWg * kSubGroup;
        const auto lanes = static_cast<size_t>(ceil_div(n, static_cast<int64_t>(wg)) * static_cast<int64_t>(wg));
        for (int64_t r0 = 0; r0 < m; r0 += kSignXmxChunk) {
            const int64_t batch = std::min<int64_t>(kSignXmxChunk, m - r0);
            sign_prep_xmx(q, x + r0 * k, row_scales, xh, batch, k);
            if (batch <= 8) {
                syclex::nd_launch(q, sycl::nd_range<1>(lanes, wg),
                                  SignXmxKernel<1>{signs, scales, row_scales, xh, y + r0 * n, batch, n, k});
            } else {
                syclex::nd_launch(q, sycl::nd_range<1>(lanes, wg),
                                  SignXmxKernel<2>{signs, scales, row_scales, xh, y + r0 * n, batch, n, k});
            }
        }
        return;
    }
    auto* headers = static_cast<SignRow*>(scratch);
    auto* planes = reinterpret_cast<uint32_t*>(static_cast<char*>(scratch) + kSignHeadersBytes);
    const bool wide = reinterpret_cast<uintptr_t>(signs) % 64 == 0 && (k / 32) % kSignWords == 0 &&
                      reinterpret_cast<uintptr_t>(planes) % 64 == 0;
    for (int64_t r0 = 0; r0 < m; r0 += kSignMaxBatch) {
        const int64_t batch = std::min<int64_t>(kSignMaxBatch, m - r0);
        sign_planes_batch(q, x + r0 * k, headers, planes, batch, k);
        wide ? dispatch_batch<true>(q, signs, scales, headers, planes, y + r0 * n, batch, n, k)
             : dispatch_batch<false>(q, signs, scales, headers, planes, y + r0 * n, batch, n, k);
    }
}

}  // namespace xs::sycl_be

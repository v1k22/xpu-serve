// SignMatMul (graph.h): x times a one-bit weight (a sign a column, a scale a row), for a row or two of x.

#include "backend/sycl/gemm/sycl_gemm.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

// SignMatMul. x is rounded to kSignBits-bit integers of its largest magnitude, and each bit of those integers over 32
// columns is one word (a bit plane): a row's sum over the columns its signs keep positive is then a popcount per plane
// and word, three operations per plane for 32 columns, where selecting and adding floats takes two per column and
// binds the kernel by its arithmetic instead of the memory. With S the sum of the integers and P their sum over the
// positive columns, x . (+-scale) = scale * step * (2 P - S). A lane owns a row and loads its signs 16 words (a cache
// line) at a time.
constexpr int kSignBits = 12;
constexpr int kSignPrepGroup = 256;
constexpr int kSignWords = 16;  // sign words per load

struct SignRow {  // at the start of the scratch, before the planes [kSignBits][words rounded up to kSignWords]
    float step;
    int32_t sum;
};

int64_t sign_plane_words(int64_t k) {
    return ceil_div(k / 32, kSignWords) * kSignWords;
}

// The bit planes of one row of x, its step and the sum of its integers.
void sign_planes(sycl::queue& q, const float* x, SignRow* header, uint32_t* planes, int64_t k) {
    const int64_t words = k / 32;
    const int64_t stride = sign_plane_words(k);
    syclex::nd_launch(q, sycl::nd_range<1>(kSignPrepGroup, kSignPrepGroup), [=](sycl::nd_item<1> it) {
        const auto group = it.get_group();
        const auto lane = static_cast<int64_t>(it.get_local_id(0));
        float peak = 0.0f;
        for (int64_t c = lane; c < k; c += kSignPrepGroup) peak = sycl::fmax(peak, sycl::fabs(x[c]));
        peak = sycl::reduce_over_group(group, peak, sycl::maximum<float>());
        const auto top = static_cast<float>((1 << (kSignBits - 1)) - 1);
        const float to_int = peak > 0.0f ? top / peak : 0.0f;
        int32_t sum = 0;
        for (int64_t w = lane; w < stride; w += kSignPrepGroup) {
            uint32_t plane[kSignBits] = {};
            if (w < words) {
                for (int c = 0; c < 32; ++c) {
                    const auto v = static_cast<int32_t>(sycl::rint(x[w * 32 + c] * to_int));
                    sum += v;
                    for (int p = 0; p < kSignBits; ++p) plane[p] |= ((static_cast<uint32_t>(v) >> p) & 1u) << c;
                }
            }
            for (int p = 0; p < kSignBits; ++p) planes[p * stride + w] = plane[p];
        }
        sum = sycl::reduce_over_group(group, sum, sycl::plus<int32_t>());
        if (lane == 0) {
            header->step = peak / top;
            header->sum = sum;
        }
    });
}

// WIDE: every row of signs starts on a cache line and is whole loads long.
template <bool WIDE>
void sign_scores(sycl::queue& q, const uint32_t* signs, const float* scales, const SignRow* header,
                 const uint32_t* planes, float* y, int64_t n, int64_t k) {
    const int64_t words = k / 32;
    const int64_t stride = sign_plane_words(k);
    const auto lanes = static_cast<size_t>(ceil_div(n, kSubGroup) * kSubGroup);
    syclex::nd_launch(q, sycl::nd_range<1>(lanes, kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto row = static_cast<int64_t>(it.get_global_id(0));
        if (row >= n) return;
        const uint32_t* s = signs + row * words;
        int32_t count[kSignBits] = {};  // per plane, the set bits of x among the positive columns
        int64_t w = 0;
        if constexpr (WIDE) {
            using Words = sycl::vec<uint32_t, kSignWords>;
            for (; w < words; w += kSignWords) {
                const Words b = *reinterpret_cast<const Words*>(s + w);
                #pragma unroll
                for (int p = 0; p < kSignBits; ++p) {
                    const Words hits = sycl::popcount(b & *reinterpret_cast<const Words*>(planes + p * stride + w));
                    #pragma unroll
                    for (int j = 0; j < kSignWords; ++j) count[p] += static_cast<int32_t>(hits[j]);
                }
            }
        }
        for (; w < words; ++w) {
            for (int p = 0; p < kSignBits; ++p)
                count[p] += static_cast<int32_t>(sycl::popcount(s[w] & planes[p * stride + w]));
        }
        int32_t positive = -(count[kSignBits - 1] << (kSignBits - 1));  // two's complement: the top plane is the sign
        for (int p = 0; p + 1 < kSignBits; ++p) positive += count[p] << p;
        y[row] = scales[row] * header->step * static_cast<float>(2 * positive - header->sum);
    });
}

size_t sign_matmul_scratch(int64_t k) {
    return 64 + static_cast<size_t>(kSignBits * sign_plane_words(k)) * sizeof(uint32_t);
}

void sign_matmul(sycl::queue& q, const float* x, const uint32_t* signs, const float* scales, float* y, int64_t m,
                 int64_t n, int64_t k, void* scratch) {
    XS_CHECK(k % 32 == 0 && k < (int64_t{1} << 19), "sign_matmul: K ", k, " is not a multiple of 32 under 2^19");
    auto* header = static_cast<SignRow*>(scratch);
    auto* planes = reinterpret_cast<uint32_t*>(static_cast<char*>(scratch) + 64);
    const bool wide = reinterpret_cast<uintptr_t>(signs) % 64 == 0 && (k / 32) % kSignWords == 0 &&
                      reinterpret_cast<uintptr_t>(planes) % 64 == 0;
    for (int64_t r = 0; r < m; ++r) {
        sign_planes(q, x + r * k, header, planes, k);
        wide ? sign_scores<true>(q, signs, scales, header, planes, y + r * n, n, k)
             : sign_scores<false>(q, signs, scales, header, planes, y + r * n, n, k);
    }
}

}  // namespace xs::sycl_be

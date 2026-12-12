#include "kernel_api.hpp"
#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel:
// - Dequantizes Q4 weight tiles on-the-fly directly into VNNI-packed FP16 SLM (sB[BK/2, BN])
//   amortized across BM=64 or 128 activation rows, then runs native XMX 8x16x16 DPAS via joint_matrix!
// - Zero global dequantization buffer; 256-GRF mode eliminates spills across 4x4 accumulator tiles.
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace mat = sycl::ext::oneapi::experimental::matrix;

constexpr int kSg = 16;
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;
constexpr int kWm = 4;
constexpr int kWn = 4;
constexpr int kRm = 4;   // 32 rows/sg -> BM = 128
constexpr int kRn = 4;   // 64 cols/sg -> BN = 256
constexpr int kBm = kWm * kRm * kTm;  // 128
constexpr int kBn = kWn * kRn * kTn;  // 256
constexpr int kBk = 32;               // 16 VNNI K-pairs (<= min group=32 so each k0..k0+31 lies in ONE group!)
constexpr int kWgThreads = kWm * kWn * kSg;  // 256

template <bool Affine, bool FastAligned>
struct W4A16XmxKernel {
    const sycl::half* __restrict__ X;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ Y;
    int M, N, K, group, groups, row_bytes, shift;
    sycl::local_accessor<sycl::half, 1> sA;  // [kBm, kBk]
    sycl::local_accessor<uint32_t, 1> sB;    // [kBk/2, kBn] VNNI packed FP16

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int wg_m = static_cast<int>(it.get_group(0));
        const int wg_n = static_cast<int>(it.get_group(1));
        const int sg_m = static_cast<int>(it.get_local_id(0));
        const int sg_n = static_cast<int>(it.get_local_id(1)) / kSg;
        const int tid = sg_m * (kWn * kSg) + static_cast<int>(it.get_local_id(1));

        const int m0 = wg_m * kBm;
        const int n0 = wg_n * kBn;

        mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, kTm, kTn> acc[kRm][kRn];
        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm)
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn)
                mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);

        auto sA_ptr = sA.get_multi_ptr<sycl::access::decorated::no>();
        auto sB_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sB[0]));

        using half8 = sycl::vec<sycl::half, 8>;

        for (int k0 = 0; k0 < K; k0 += kBk) {
            const int g = k0 >> shift;
            if constexpr (FastAligned) {
                // Load A tile [128, 32] via 2 half8 loads per thread
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int v_idx = tid + s * kWgThreads;
                    const int r = v_idx >> 2;
                    const int c8 = (v_idx & 3) << 3;
                    *reinterpret_cast<half8*>(&sA[r * kBk + c8]) =
                        *reinterpret_cast<const half8*>(X + static_cast<size_t>(m0 + r) * K + (k0 + c8));
                }
                // Dequantize B tile [256, 32] Q4 (16 bytes per row -> 1 thread per row of B! 256 threads = 256 rows!)
                const int nb = tid;  // 0..255
                const int gn = n0 + nb;
                const size_t g_idx = static_cast<size_t>(gn) * groups + g;
                const float sc = static_cast<float>(scales[g_idx]);
                const float bi = Affine ? static_cast<float>(biases[g_idx]) : (-8.0f * sc);
                const auto c4 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
                    codes + static_cast<size_t>(gn) * row_bytes + (k0 >> 1));
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t word = c4[w];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t byte = (word >> (8 * p)) & 0xFFu;
                        const sycl::half h0 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>(byte & 0x0Fu), bi));
                        const sycl::half h1 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>((byte >> 4) & 0x0Fu), bi));
                        sB[(w * 4 + p) * kBn + nb] =
                            static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                            (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
                    }
                }
            } else {
                for (int idx = tid; idx < kBm * kBk; idx += kWgThreads) {
                    const int r = idx / kBk;
                    const int c = idx % kBk;
                    const int gm = m0 + r;
                    const int gk = k0 + c;
                    sA[idx] = (gm < M && gk < K) ? X[static_cast<size_t>(gm) * K + gk] : sycl::half(0.0f);
                }
                // 1 thread per row of B (256 threads = 256 rows)
                const int nb = tid;
                const int gn = n0 + nb;
                if (gn < N) {
                    const size_t g_idx = static_cast<size_t>(gn) * groups + g;
                    const float sc = static_cast<float>(scales[g_idx]);
                    const float bi = Affine ? static_cast<float>(biases[g_idx]) : (-8.0f * sc);
                    const uint8_t* cptr = codes + static_cast<size_t>(gn) * row_bytes + (k0 >> 1);
                    #pragma unroll
                    for (int kp = 0; kp < kBk / 2; ++kp) {
                        const uint8_t byte = cptr[kp];
                        const sycl::half h0 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>(byte & 0x0Fu), bi));
                        const sycl::half h1 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>((byte >> 4) & 0x0Fu), bi));
                        sB[kp * kBn + nb] =
                            static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                            (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
                    }
                } else {
                    #pragma unroll
                    for (int kp = 0; kp < kBk / 2; ++kp) sB[kp * kBn + nb] = 0u;
                }
            }

            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int ks = 0; ks < kBk; ks += kTk) {
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, kTm, kTk, mat::layout::row_major> fragA[kRm];
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, kTk, kTn, mat::layout::ext_intel_packed> fragB[kRn];
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    mat::joint_matrix_load(sg, fragA[rm], sA_ptr + ((sg_m * kRm + rm) * kTm) * kBk + ks, kBk);
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn)
                    mat::joint_matrix_load(sg, fragB[rn], sB_half_ptr + (ks / 2) * (kBn * 2) + ((sg_n * kRn + rn) * kTn) * 2, kBn * 2);
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    #pragma unroll
                    for (int rn = 0; rn < kRn; ++rn)
                        mat::joint_matrix_mad(sg, acc[rm][rn], fragA[rm], fragB[rn], acc[rm][rn]);
            }

            sycl::group_barrier(it.get_group());
        }

        if constexpr (FastAligned) {
            auto y_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                  sycl::access::decorated::no>(Y);
            #pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
                const int gm = m0 + (sg_m * kRm + rm) * kTm;
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    const int gn = n0 + (sg_n * kRn + rn) * kTn;
                    mat::joint_matrix_store(
                        sg, acc[rm][rn], y_ptr + static_cast<size_t>(gm) * N + gn, N, mat::layout::row_major);
                }
            }
        } else {
            auto sC_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                   sycl::access::decorated::no>(
                reinterpret_cast<float*>(&sA[0]));
            const int sg_flat = sg_m * kWn + sg_n;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            float* my_sc = reinterpret_cast<float*>(&sA[0]) + sg_flat * (kTm * kTn);
            #pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
                const int gm0 = m0 + (sg_m * kRm + rm) * kTm;
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    const int gn0 = n0 + (sg_n * kRn + rn) * kTn;
                    mat::joint_matrix_store(
                        sg, acc[rm][rn], sC_ptr + sg_flat * (kTm * kTn), kTn, mat::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int i = lane; i < kTm * kTn; i += kSg) {
                        const int dr = i / kTn;
                        const int dc = i % kTn;
                        if (gm0 + dr < M && gn0 + dc < N) {
                            Y[static_cast<size_t>(gm0 + dr) * N + (gn0 + dc)] = my_sc[i];
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        }
    }
};

template <bool Affine>
void dispatch_w4a16(
    sycl::queue& q, const sycl::half* x, const uint8_t* codes, const sycl::half* scales,
    const sycl::half* biases, float* y, int M, int N, int K, int group) {
    const int groups = K / group;
    const int row_bytes = K / 2;
    const int shift = (group == 32) ? 5 : ((group == 64) ? 6 : 7);
    const int grid_m = (M + kBm - 1) / kBm;
    const int grid_n = (N + kBn - 1) / kBn;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(grid_m) * kWm, static_cast<size_t>(grid_n) * kWn * kSg),
        sycl::range<2>(kWm, kWn * kSg));

    const bool fast = (M % kBm == 0) && (N % kBn == 0) && (K % kBk == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sA(sycl::range<1>(kBm * kBk), h);
        sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>((kBk / 2) * kBn), h);
        if (fast) {
            syclex::nd_launch(h, ndr, W4A16XmxKernel<Affine, true>{x, codes, scales, biases, y, M, N, K, group, groups, row_bytes, shift, sA, sB});
        } else {
            syclex::nd_launch(h, ndr, W4A16XmxKernel<Affine, false>{x, codes, scales, biases, y, M, N, K, group, groups, row_bytes, shift, sA, sB});
        }
    });
}

}  // namespace

void launch_w4a16_gemm(
    sycl::queue& q, const sycl::half* x, const uint8_t* codes, const sycl::half* scales,
    const sycl::half* biases, float* y, int M, int N, int K, int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (biases != nullptr) {
        dispatch_w4a16<true>(q, x, codes, scales, biases, y, M, N, K, group);
    } else {
        dispatch_w4a16<false>(q, x, codes, scales, nullptr, y, M, N, K, group);
    }
}

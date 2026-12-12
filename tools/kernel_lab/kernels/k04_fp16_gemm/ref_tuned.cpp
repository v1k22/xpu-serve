#include "kernel_api.hpp"
#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel using official
// oneAPI joint_matrix (XMX 8x16x16 FP16->FP32 DPAS) + VNNI-packed SLM + 256-GRF mode:
// - Work-group tile: BM=128, BN=256, BK=32 (24 KB SLM total), 16 sub-groups/WG (WM=4, WN=4)
// - Each sub-group computes 32x64 (4x4 = 16 XMX accumulator tiles -> high compute-to-SLM ratio)
// - B[N, K] is loaded as 128-bit uint4 (8 halves along K = 4 packed K-pairs) and written directly
//   into SLM as 32-bit VNNI pairs sB_vnni[k_pair][n], then loaded via mat::layout::packed
//   (native Xe2 DPAS B layout — zero transpose/shuffle overhead!)
// - Large GRF (256 registers) eliminates register spills across 16 accumulator tiles
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace mat = sycl::ext::oneapi::experimental::matrix;

constexpr int kSgSize = 16;
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;

constexpr int kWm = 4;
constexpr int kWn = 4;
constexpr int kRm = 4;   // 4 * 8 = 32 rows per sub-group -> BM = 128
constexpr int kRn = 4;   // 4 * 16 = 64 cols per sub-group -> BN = 256
constexpr int kBm = kWm * kRm * kTm;  // 128
constexpr int kBn = kWn * kRn * kTn;  // 256
constexpr int kBk = 32;               // 2 XMX K-steps per SLM barrier (16 VNNI K-pairs)
constexpr int kWgThreads = kWm * kWn * kSgSize;  // 256

template <bool FastAligned>
struct XmxGemmKernel {
    const sycl::half* __restrict__ A;
    const sycl::half* __restrict__ B;
    float* __restrict__ C;
    int M, N, K;
    sycl::local_accessor<sycl::half, 1> sA;    // [kBm, kBk]
    sycl::local_accessor<uint32_t, 1> sB;      // [kBk/2, kBn] VNNI packed (each u32 = {B[n, 2p], B[n, 2p+1]})

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSgSize>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int wg_m = static_cast<int>(it.get_group(0));
        const int wg_n = static_cast<int>(it.get_group(1));
        const int sg_m = static_cast<int>(it.get_local_id(0));
        const int sg_n = static_cast<int>(it.get_local_id(1)) / kSgSize;
        const int tid = sg_m * (kWn * kSgSize) + static_cast<int>(it.get_local_id(1));

        const int m0 = wg_m * kBm;
        const int n0 = wg_n * kBn;

        mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, kTm, kTn> acc[kRm][kRn];
        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm) {
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn) {
                mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);
            }
        }

        auto sA_ptr = sA.get_multi_ptr<sycl::access::decorated::no>();
        auto sB_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sB[0]));

        using half8 = sycl::vec<sycl::half, 8>;
        using u32x4 = sycl::vec<uint32_t, 4>;

        for (int k0 = 0; k0 < K; k0 += kBk) {
            if constexpr (FastAligned) {
                // Load A tile [128, 32] = 512 half8 vectors across 256 threads (2 vecs/thread)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int v_idx = tid + s * kWgThreads;  // 0..511
                    const int r = v_idx >> 2;                // 0..127
                    const int c8 = (v_idx & 3) << 3;         // 0, 8, 16, 24
                    const half8 va = *reinterpret_cast<const half8*>(
                        A + static_cast<size_t>(m0 + r) * K + (k0 + c8));
                    *reinterpret_cast<half8*>(&sA[r * kBk + c8]) = va;
                }
                // Load B tile [256, 32] = 1024 uint4 vectors (4 u32 = 4 VNNI K-pairs each) across 256 threads (4 vecs/thread)
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int v_idx = tid + s * kWgThreads;  // 0..1023
                    const int nb = v_idx >> 2;               // 0..255
                    const int kp4 = (v_idx & 3) << 2;        // 0, 4, 8, 12 (in K-pairs)
                    const u32x4 vb = *reinterpret_cast<const u32x4*>(
                        B + static_cast<size_t>(n0 + nb) * K + (k0 + kp4 * 2));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sB[(kp4 + j) * kBn + nb] = vb[j];
                    }
                }
            } else {
                // General safe loader with bounds zero-padding
                for (int idx = tid; idx < kBm * kBk; idx += kWgThreads) {
                    const int r = idx / kBk;
                    const int c = idx % kBk;
                    const int gm = m0 + r;
                    const int gk = k0 + c;
                    sA[idx] = (gm < M && gk < K) ? A[static_cast<size_t>(gm) * K + gk] : sycl::half(0.0f);
                }
                for (int idx = tid; idx < kBn * (kBk / 2); idx += kWgThreads) {
                    const int nb = idx / (kBk / 2);
                    const int kp = idx % (kBk / 2);
                    const int gn = n0 + nb;
                    const int gk0 = k0 + 2 * kp;
                    const int gk1 = gk0 + 1;
                    const sycl::half h0 = (gn < N && gk0 < K) ? B[static_cast<size_t>(gn) * K + gk0] : sycl::half(0.0f);
                    const sycl::half h1 = (gn < N && gk1 < K) ? B[static_cast<size_t>(gn) * K + gk1] : sycl::half(0.0f);
                    const uint32_t packed = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                                            (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
                    sB[kp * kBn + nb] = packed;
                }
            }

            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int ks = 0; ks < kBk; ks += kTk) {
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, kTm, kTk, mat::layout::row_major> fragA[kRm];
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, kTk, kTn, mat::layout::ext_intel_packed> fragB[kRn];

                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
                    const int lm = (sg_m * kRm + rm) * kTm;
                    mat::joint_matrix_load(sg, fragA[rm], sA_ptr + lm * kBk + ks, kBk);
                }
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    const int ln = (sg_n * kRn + rn) * kTn;
                    // In VNNI packed half view: row (ks/2) has stride (kBn * 2) halves; column ln starts at ln * 2 halves
                    mat::joint_matrix_load(sg, fragB[rn], sB_half_ptr + (ks / 2) * (kBn * 2) + ln * 2, kBn * 2);
                }
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
                    #pragma unroll
                    for (int rn = 0; rn < kRn; ++rn) {
                        mat::joint_matrix_mad(sg, acc[rm][rn], fragA[rm], fragB[rn], acc[rm][rn]);
                    }
                }
            }

            sycl::group_barrier(it.get_group());
        }

        if constexpr (FastAligned) {
            auto c_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                  sycl::access::decorated::no>(C);
            #pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
                const int gm = m0 + (sg_m * kRm + rm) * kTm;
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    const int gn = n0 + (sg_n * kRn + rn) * kTn;
                    mat::joint_matrix_store(
                        sg, acc[rm][rn], c_ptr + static_cast<size_t>(gm) * N + gn, N, mat::layout::row_major);
                }
            }
        } else {
            // Reuse sA (128 * 32 * 2B = 8192B = 2048 floats = 16 sub-groups * 128 floats)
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
                    for (int i = lane; i < kTm * kTn; i += kSgSize) {
                        const int dr = i / kTn;
                        const int dc = i % kTn;
                        if (gm0 + dr < M && gn0 + dc < N) {
                            C[static_cast<size_t>(gm0 + dr) * N + (gn0 + dc)] = my_sc[i];
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        }
    }
};

template <bool FastAligned>
void launch_xmx_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    const int grid_m = (M + kBm - 1) / kBm;
    const int grid_n = (N + kBn - 1) / kBn;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(grid_m) * kWm, static_cast<size_t>(grid_n) * kWn * kSgSize),
        sycl::range<2>(kWm, kWn * kSgSize));

    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sA(sycl::range<1>(kBm * kBk), h);
        sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>((kBk / 2) * kBn), h);
        syclex::nd_launch(h, ndr, XmxGemmKernel<FastAligned>{A, B, C, M, N, K, sA, sB});
    });
}

}  // namespace

void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool fast_aligned =
        (M % kBm == 0) && (N % kBn == 0) && (K % kBk == 0) &&
        ((reinterpret_cast<uintptr_t>(A) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(B) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(C) & 15u) == 0);

    if (fast_aligned) {
        launch_xmx_gemm<true>(q, A, B, C, M, N, K);
    } else {
        launch_xmx_gemm<false>(q, A, B, C, M, N, K);
    }
}

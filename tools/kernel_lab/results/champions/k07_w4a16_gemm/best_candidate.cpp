#include "kernel_api.hpp"
#include <cstdint>
#include <algorithm>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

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
constexpr int kWgThreads = kWm * kWn * kSg;  // 256

// ---------------------------------------------------------------------------
// Pipelined fast kernel: BK = 64, register prefetch of next tile,
// double-buffered SLM (one barrier per k-iteration).
// Requires K % 64 == 0, x / codes 16B aligned. Handles ragged M and N.
// Dequant uses fp16 magic-number trick + packed half2 FMA.
// ---------------------------------------------------------------------------
template <bool Affine, int RM, int RN>
struct W4A16Fast {
    static constexpr int BM = kWm * RM * kTm;
    static constexpr int BN = kWn * RN * kTn;
    static constexpr int BK = 64;
    static constexpr int NA = BM * (BK / 8) / kWgThreads;      // half8 vectors / thread
    static constexpr int NB = BN * 2 / kWgThreads;             // uint4 (32 k) vectors / thread
    static constexpr int A_ELEMS = BM * BK;                    // halves per buffer
    static constexpr int B_ELEMS = (BK / 2) * BN;              // uint32 per buffer

    const sycl::half* __restrict__ X;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ Y;
    int M, N, K, group, groups, row_bytes, shift;
    int y_aligned;
    sycl::local_accessor<sycl::half, 1> sA;  // 2 x [BM, BK]
    sycl::local_accessor<uint32_t, 1> sB;    // 2 x [BK/2, BN]

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        using u4 = sycl::vec<uint32_t, 4>;
        auto sg = it.get_sub_group();
        const int wg_m = static_cast<int>(it.get_group(0));
        const int wg_n = static_cast<int>(it.get_group(1));
        const int sg_m = static_cast<int>(it.get_local_id(0));
        const int sg_n = static_cast<int>(it.get_local_id(1)) / kSg;
        const int tid = sg_m * (kWn * kSg) + static_cast<int>(it.get_local_id(1));

        const int m0 = wg_m * BM;
        const int n0 = wg_n * BN;

        mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, kTm, kTn> acc[RM][RN];
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm)
            #pragma unroll
            for (int rn = 0; rn < RN; ++rn)
                mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);

        auto sA_ptr = sA.template get_multi_ptr<sycl::access::decorated::no>();
        auto sB_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sB[0]));

        u4 ra[NA];
        u4 cb[NB];
        sycl::half2 sc2[NB];
        sycl::half2 bi2[NB];

        auto load_regs = [&](int k0) {
            #pragma unroll
            for (int s = 0; s < NA; ++s) {
                const int v = tid + s * kWgThreads;
                const int r = v >> 3;
                const int c8 = (v & 7) << 3;
                const int gm = sycl::min(m0 + r, M - 1);
                ra[s] = *reinterpret_cast<const u4*>(X + static_cast<size_t>(gm) * K + (k0 + c8));
            }
            #pragma unroll
            for (int s = 0; s < NB; ++s) {
                const int v = tid + s * kWgThreads;
                const int row = v & (BN - 1);
                const int hf = v / BN;
                const int gn = sycl::min(n0 + row, N - 1);
                cb[s] = *reinterpret_cast<const u4*>(
                    codes + static_cast<size_t>(gn) * row_bytes + (k0 >> 1) + hf * 16);
                const int g = (k0 + hf * 32) >> shift;
                const size_t gi = static_cast<size_t>(gn) * groups + g;
                const sycl::half sc = scales[gi];
                sycl::half bi;
                if constexpr (Affine) {
                    bi = biases[gi];
                } else {
                    bi = static_cast<sycl::half>(-8.0f * static_cast<float>(sc));
                }
                sc2[s] = sycl::half2(sc);
                bi2[s] = sycl::half2(bi);
            }
        };

        auto store_smem = [&](int buf) {
            const int a_off = buf * A_ELEMS;
            const int b_off = buf * B_ELEMS;
            #pragma unroll
            for (int s = 0; s < NA; ++s) {
                const int v = tid + s * kWgThreads;
                const int r = v >> 3;
                const int c8 = (v & 7) << 3;
                *reinterpret_cast<u4*>(&sA[a_off + r * BK + c8]) = ra[s];
            }
            const sycl::half2 magic(static_cast<sycl::half>(1024.0f));
            #pragma unroll
            for (int s = 0; s < NB; ++s) {
                const int v = tid + s * kWgThreads;
                const int row = v & (BN - 1);
                const int hf = v / BN;
                const sycl::half2 sc = sc2[s];
                const sycl::half2 bi = bi2[s];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t word = cb[s][w];
                    const uint32_t E = word & 0x0F0F0F0Fu;
                    const uint32_t O = (word >> 4) & 0x0F0F0F0Fu;
                    uint32_t pr[4];
                    pr[0] = (E & 0xFFu) | ((O << 16) & 0x00FF0000u);
                    pr[1] = ((E >> 8) & 0xFFu) | ((O << 8) & 0x00FF0000u);
                    pr[2] = ((E >> 16) & 0xFFu) | (O & 0x00FF0000u);
                    pr[3] = (E >> 24) | ((O >> 8) & 0x00FF0000u);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const sycl::half2 hv = sycl::bit_cast<sycl::half2>(pr[p] | 0x64006400u);
                        const sycl::half2 qv = hv - magic;  // exact q values
                        const sycl::half2 r = sycl::fma(qv, sc, bi);
                        sB[b_off + (hf * 16 + w * 4 + p) * BN + row] = sycl::bit_cast<uint32_t>(r);
                    }
                }
            }
        };

        auto compute = [&](int buf) {
            const int a_off = buf * A_ELEMS;
            const int b_off = buf * B_ELEMS * 2;  // in halves
            #pragma unroll
            for (int ks = 0; ks < BK; ks += kTk) {
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, kTm, kTk, mat::layout::row_major> fragA[RM];
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, kTk, kTn, mat::layout::ext_intel_packed> fragB[RN];
                #pragma unroll
                for (int rm = 0; rm < RM; ++rm)
                    mat::joint_matrix_load(sg, fragA[rm],
                                           sA_ptr + a_off + ((sg_m * RM + rm) * kTm) * BK + ks, BK);
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn)
                    mat::joint_matrix_load(sg, fragB[rn],
                                           sB_half_ptr + b_off + (ks / 2) * (BN * 2) + ((sg_n * RN + rn) * kTn) * 2,
                                           BN * 2);
                #pragma unroll
                for (int rm = 0; rm < RM; ++rm)
                    #pragma unroll
                    for (int rn = 0; rn < RN; ++rn)
                        mat::joint_matrix_mad(sg, acc[rm][rn], fragA[rm], fragB[rn], acc[rm][rn]);
            }
        };

        load_regs(0);
        store_smem(0);
        sycl::group_barrier(it.get_group());

        int buf = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK) < K;
            if (has_next) load_regs(k0 + BK);
            compute(buf);
            if (has_next) store_smem(buf ^ 1);
            sycl::group_barrier(it.get_group());
            buf ^= 1;
        }

        const bool full = (m0 + BM <= M) && (n0 + BN <= N) && ((N & 3) == 0) && (y_aligned != 0);
        if (full) {
            auto y_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                  sycl::access::decorated::no>(Y);
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int gm = m0 + (sg_m * RM + rm) * kTm;
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    const int gn = n0 + (sg_n * RN + rn) * kTn;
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
            for (int rm = 0; rm < RM; ++rm) {
                const int gm0 = m0 + (sg_m * RM + rm) * kTm;
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    const int gn0 = n0 + (sg_n * RN + rn) * kTn;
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

// ---------------------------------------------------------------------------
// Generic fallback (seed slow path): BM=128, BN=256, BK=32.
// ---------------------------------------------------------------------------
constexpr int kRm = 4;
constexpr int kRn = 4;
constexpr int kBm = kWm * kRm * kTm;  // 128
constexpr int kBn = kWn * kRn * kTn;  // 256
constexpr int kBk = 32;

template <bool Affine>
struct W4A16Generic {
    const sycl::half* __restrict__ X;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ Y;
    int M, N, K, group, groups, row_bytes, shift;
    sycl::local_accessor<sycl::half, 1> sA;  // [kBm, kBk]
    sycl::local_accessor<uint32_t, 1> sB;    // [kBk/2, kBn]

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

        for (int k0 = 0; k0 < K; k0 += kBk) {
            const int g = k0 >> shift;
            for (int idx = tid; idx < kBm * kBk; idx += kWgThreads) {
                const int r = idx / kBk;
                const int c = idx % kBk;
                const int gm = m0 + r;
                const int gk = k0 + c;
                sA[idx] = (gm < M && gk < K) ? X[static_cast<size_t>(gm) * K + gk] : sycl::half(0.0f);
            }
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
};

template <bool Affine, int RM, int RN>
void launch_fast(
    sycl::queue& q, const sycl::half* x, const uint8_t* codes, const sycl::half* scales,
    const sycl::half* biases, float* y, int M, int N, int K, int group) {
    using Kern = W4A16Fast<Affine, RM, RN>;
    const int groups = K / group;
    const int row_bytes = K / 2;
    const int shift = (group == 32) ? 5 : ((group == 64) ? 6 : 7);
    const int grid_m = (M + Kern::BM - 1) / Kern::BM;
    const int grid_n = (N + Kern::BN - 1) / Kern::BN;
    const int y_aligned = ((reinterpret_cast<uintptr_t>(y) & 15u) == 0) ? 1 : 0;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(grid_m) * kWm, static_cast<size_t>(grid_n) * kWn * kSg),
        sycl::range<2>(kWm, kWn * kSg));
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sA(sycl::range<1>(2 * Kern::A_ELEMS), h);
        sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>(2 * Kern::B_ELEMS), h);
        syclex::nd_launch(h, ndr, Kern{x, codes, scales, biases, y, M, N, K, group, groups,
                                       row_bytes, shift, y_aligned, sA, sB});
    });
}

template <bool Affine>
void dispatch_w4a16(
    sycl::queue& q, const sycl::half* x, const uint8_t* codes, const sycl::half* scales,
    const sycl::half* biases, float* y, int M, int N, int K, int group) {
    const bool fast_ok = (K % 64 == 0) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0);
    if (fast_ok) {
        if (M >= 256) {
            launch_fast<Affine, 4, 2>(q, x, codes, scales, biases, y, M, N, K, group);
        } else {
            launch_fast<Affine, 2, 2>(q, x, codes, scales, biases, y, M, N, K, group);
        }
        return;
    }

    const int groups = K / group;
    const int row_bytes = K / 2;
    const int shift = (group == 32) ? 5 : ((group == 64) ? 6 : 7);
    const int grid_m = (M + kBm - 1) / kBm;
    const int grid_n = (N + kBn - 1) / kBn;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(grid_m) * kWm, static_cast<size_t>(grid_n) * kWn * kSg),
        sycl::range<2>(kWm, kWn * kSg));
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sA(sycl::range<1>(kBm * kBk), h);
        sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>((kBk / 2) * kBn), h);
        syclex::nd_launch(h, ndr, W4A16Generic<Affine>{x, codes, scales, biases, y, M, N, K, group,
                                                       groups, row_bytes, shift, sA, sB});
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

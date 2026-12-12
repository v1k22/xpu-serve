#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (mirrors xpu-serve w4a8_gemm):
// 1. Sub-group-parallel online symmetric INT8 quantizer (16-lane sub-group per (row, group),
//    vectorized float4 loads, packed 32/64-bit int8 stores, transposed [groups, m_pad] scales/sums).
// 2. Tiled W4A8 INT8 XMX GEMM via SYCL joint_matrix (8x16x32 int8 x int8 -> int32):
//    Unpacks Q4 nibbles to centered int8 (q - 8) directly into VNNI-packed SLM ([BK/4, BN] uint32),
//    accumulates integer dot products per group via joint_matrix_mad, and folds per-group scales
//    and centered biases into FP32 register accumulators once per 64 or 128 K-elements!
//    L2-friendly N-band work-group swizzling + 256-GRF mode.
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace mat = sycl::ext::oneapi::experimental::matrix;

constexpr int kSg = 16;
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 32;  // INT8 XMX K-tile = 32

constexpr int kWm = 4;
constexpr int kWn = 4;
constexpr int kRm = 2;   // 16 rows/sg -> BM = 64
constexpr int kRn = 4;   // 64 cols/sg -> BN = 256
constexpr int kBm = kWm * kRm * kTm;   // 64
constexpr int kBn = kWn * kRn * kTn;   // 256
constexpr int kBk = 64;                // 16 VNNI K-quads (1 group for G=64, 1/2 group for G=128)
constexpr int kWgThreads = kWm * kWn * kSg;  // 256 (1 thread per row of B!)
constexpr int kQuantSgs = 8;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }
int pad32(int m) { return (m + 31) / 32 * 32; }

// Stage 1: Sub-group symmetric INT8 quantizer (G = 64 or 128 -> 4 or 8 elems/lane)
template <int G>
struct QuantA8Kernel {
    const float* __restrict__ x;
    int8_t* __restrict__ xq;
    float* __restrict__ x_scales;  // [groups, m_pad]
    float* __restrict__ x_sums;    // [groups, m_pad]
    int M, m_pad, K;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gid = static_cast<int>(it.get_group_linear_id()) * kQuantSgs +
                        static_cast<int>(sg.get_group_linear_id());
        const int groups = K / G;
        if (gid >= m_pad * groups) return;
        const int r = gid / groups;
        const int g = gid % groups;
        if (r >= M) {
            if (lane == 0) {
                x_scales[static_cast<size_t>(g) * m_pad + r] = 0.0f;
                x_sums[static_cast<size_t>(g) * m_pad + r] = 0.0f;
            }
            return;
        }

        constexpr int kPerLane = G / kSg;  // 4 (G=64) or 8 (G=128)
        const int col = g * G + lane * kPerLane;
        const float* src = x + static_cast<size_t>(r) * K + col;
        float v[kPerLane];
        float amax = 0.0f;
        float sum = 0.0f;
        using F4 = sycl::vec<float, 4>;
        #pragma unroll
        for (int c4 = 0; c4 < kPerLane / 4; ++c4) {
            const F4 fv = *reinterpret_cast<const F4*>(src + 4 * c4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[4 * c4 + j] = fv[j];
                amax = sycl::fmax(amax, sycl::fabs(fv[j]));
                sum += fv[j];
            }
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            x_scales[static_cast<size_t>(g) * m_pad + r] = sc;
            x_sums[static_cast<size_t>(g) * m_pad + r] = sum;
        }

        int8_t* dst = xq + static_cast<size_t>(r) * K + col;
        if constexpr (kPerLane == 8) {
            uint64_t pack = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint64_t*>(dst) = pack;
        } else {
            uint32_t pack = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint32_t*>(dst) = pack;
        }
    }
};

// Stage 2: Tiled W4A8 INT8 XMX GEMM via joint_matrix (8x16x32 int8 -> int32)
template <bool Affine, int G, bool FastAligned>
struct W4A8XmxKernel {
    const int8_t* __restrict__ xq;
    const float* __restrict__ x_scales;  // [groups, m_pad]
    const float* __restrict__ x_sums;    // [groups, m_pad]
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ y;
    int M, m_pad, N, K, groups, row_bytes;
    sycl::local_accessor<int8_t, 1> sA;      // [kBm, kBk] = 64 * 64 = 4 KB
    sycl::local_accessor<uint32_t, 1> sB;    // [kBk/4, kBn] = 16 * 256 = 16 KB (VNNI-4 int8 packed)
    sycl::local_accessor<int32_t, 1> sDot;   // [16 SGs, 8 * 16] = 8 KB (per-SG fold scratch)

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    // Unpack 4 consecutive Q4 nibbles (2 bytes) into 4 signed centered int8 (q - 8) packed in uint32_t
    static inline uint32_t unpack_4q4_to_i8x4(uint16_t two_bytes) {
        const uint32_t b0 = two_bytes & 0xFFu;
        const uint32_t b1 = (two_bytes >> 8) & 0xFFu;
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(b0 & 0x0Fu) - 8));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((b0 >> 4) & 0x0Fu) - 8));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(b1 & 0x0Fu) - 8));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((b1 >> 4) & 0x0Fu) - 8));
        return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    void load_stage_64(sycl::nd_item<1> it, int tid, int m0, int n0, int k0) const {
        using U4 = sycl::vec<uint32_t, 4>;
        if constexpr (FastAligned) {
            // Load sA [64, 64] int8 = 4096 bytes -> 256 threads load 16 bytes (U4) each!
            const int r = tid >> 2;          // 0..63
            const int c16 = (tid & 3) << 4;  // 0, 16, 32, 48
            *reinterpret_cast<U4*>(&sA[r * kBk + c16]) =
                *reinterpret_cast<const U4*>(xq + static_cast<size_t>(m0 + r) * K + (k0 + c16));

            // Unpack sB [256, 64] Q4 -> [16, 256] VNNI-4 int8: 1 thread per row of B (32 bytes = 2 * U4)!
            const int nb = tid;
            const int gn = n0 + nb;
            const uint8_t* cptr = codes + static_cast<size_t>(gn) * row_bytes + (k0 >> 1);
            const U4 w0 = *reinterpret_cast<const U4*>(cptr);
            const U4 w1 = *reinterpret_cast<const U4*>(cptr + 16);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t u0 = w0[w];
                sB[(w * 2 + 0) * kBn + nb] = unpack_4q4_to_i8x4(static_cast<uint16_t>(u0 & 0xFFFFu));
                sB[(w * 2 + 1) * kBn + nb] = unpack_4q4_to_i8x4(static_cast<uint16_t>(u0 >> 16));
                const uint32_t u1 = w1[w];
                sB[(8 + w * 2 + 0) * kBn + nb] = unpack_4q4_to_i8x4(static_cast<uint16_t>(u1 & 0xFFFFu));
                sB[(8 + w * 2 + 1) * kBn + nb] = unpack_4q4_to_i8x4(static_cast<uint16_t>(u1 >> 16));
            }
        } else {
            // Boundary-safe sA load
            const int r = tid >> 2;
            const int c16 = (tid & 3) << 4;
            const int gm = m0 + r;
            if (gm < M) {
                *reinterpret_cast<U4*>(&sA[r * kBk + c16]) =
                    *reinterpret_cast<const U4*>(xq + static_cast<size_t>(gm) * K + (k0 + c16));
            } else {
                *reinterpret_cast<U4*>(&sA[r * kBk + c16]) = U4(0u);
            }

            // Boundary-safe sB unpack
            const int nb = tid;
            const int gn = n0 + nb;
            if (gn < N) {
                const uint16_t* c16p = reinterpret_cast<const uint16_t*>(
                    codes + static_cast<size_t>(gn) * row_bytes + (k0 >> 1));
                #pragma unroll
                for (int qk = 0; qk < 16; ++qk) {
                    sB[qk * kBn + nb] = unpack_4q4_to_i8x4(c16p[qk]);
                }
            } else {
                #pragma unroll
                for (int qk = 0; qk < 16; ++qk) sB[qk * kBn + nb] = 0u;
            }
        }
        sycl::group_barrier(it.get_group());
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_flat = static_cast<int>(sg.get_group_linear_id());
        const int sg_m = sg_flat / kWn;
        const int sg_n = sg_flat % kWn;
        const int tid = static_cast<int>(it.get_local_linear_id());

        const int m_blocks = (M + kBm - 1) / kBm;
        const int n_blocks = (N + kBn - 1) / kBn;
        const int wg = static_cast<int>(it.get_group_linear_id());

        // L2-friendly 4-block N bands
        constexpr int kBand = 4;
        const int band_sz = m_blocks * kBand;
        const int band = wg / band_sz;
        const int rem = wg % band_sz;
        const int band_n = sycl::min(kBand, n_blocks - band * kBand);
        const int wg_n = band * kBand + (rem % band_n);
        const int wg_m = rem / band_n;

        const int m0 = wg_m * kBm;
        const int n0 = wg_n * kBn;

        // FP32 output accumulators in registers: [kRm][kRn][8 rows] per lane (lane = col offset 0..15)
        float acc[kRm][kRn][kTm];
        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm)
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn)
                #pragma unroll
                for (int r = 0; r < kTm; ++r)
                    acc[rm][rn][r] = 0.0f;

        auto sA_ptr = sA.get_multi_ptr<sycl::access::decorated::no>();
        auto sB_i8_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                  sycl::access::decorated::no>(
            reinterpret_cast<int8_t*>(&sB[0]));
        auto sDot_ptr = sDot.get_multi_ptr<sycl::access::decorated::no>() + sg_flat * (kTm * kTn);
        int32_t* my_dot = &sDot[sg_flat * (kTm * kTn)];

        auto run_k64_xmx = [&](mat::joint_matrix<sycl::sub_group, int32_t, mat::use::accumulator, kTm, kTn> (&dot)[kRm][kRn]) {
            #pragma unroll
            for (int ks = 0; ks < kBk; ks += kTk) {
                mat::joint_matrix<sycl::sub_group, int8_t, mat::use::a, kTm, kTk, mat::layout::row_major> fragA[kRm];
                mat::joint_matrix<sycl::sub_group, int8_t, mat::use::b, kTk, kTn, mat::layout::ext_intel_packed> fragB[kRn];
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    mat::joint_matrix_load(sg, fragA[rm], sA_ptr + ((sg_m * kRm + rm) * kTm) * kBk + ks, kBk);
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn)
                    mat::joint_matrix_load(sg, fragB[rn], sB_i8_ptr + (ks / 4) * (kBn * 4) + ((sg_n * kRn + rn) * kTn) * 4, kBn * 4);
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    #pragma unroll
                    for (int rn = 0; rn < kRn; ++rn)
                        mat::joint_matrix_mad(sg, dot[rm][rn], fragA[rm], fragB[rn], dot[rm][rn]);
            }
            sycl::group_barrier(it.get_group());
        };

        auto fold_group = [&](int g, mat::joint_matrix<sycl::sub_group, int32_t, mat::use::accumulator, kTm, kTn> (&dot)[kRm][kRn]) {
            float ws[kRn], wb_c[kRn];
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn) {
                const int gn = n0 + (sg_n * kRn + rn) * kTn + lane;
                if (FastAligned || gn < N) {
                    const size_t g_idx = static_cast<size_t>(gn) * groups + g;
                    ws[rn] = static_cast<float>(scales[g_idx]);
                    wb_c[rn] = Affine ? (static_cast<float>(biases[g_idx]) + 8.0f * ws[rn]) : 0.0f;
                } else {
                    ws[rn] = 0.0f;
                    wb_c[rn] = 0.0f;
                }
            }
            #pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
                const int r_base = m0 + (sg_m * kRm + rm) * kTm;
                float xsc[kTm], xsm[kTm];
                #pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const int rr = r_base + r;
                    if (FastAligned || rr < m_pad) {
                        xsc[r] = x_scales[static_cast<size_t>(g) * m_pad + rr];
                        if constexpr (Affine) xsm[r] = x_sums[static_cast<size_t>(g) * m_pad + rr];
                    } else {
                        xsc[r] = 0.0f;
                        if constexpr (Affine) xsm[r] = 0.0f;
                    }
                }
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    mat::joint_matrix_store(sg, dot[rm][rn], sDot_ptr, kTn, mat::layout::row_major);
                    sycl::group_barrier(sg);
                    #pragma unroll
                    for (int r = 0; r < kTm; ++r) {
                        const float df = static_cast<float>(my_dot[r * kTn + lane]);
                        if constexpr (Affine) {
                            acc[rm][rn][r] = sycl::fma(df * xsc[r], ws[rn], sycl::fma(xsm[r], wb_c[rn], acc[rm][rn][r]));
                        } else {
                            acc[rm][rn][r] = sycl::fma(df * xsc[r], ws[rn], acc[rm][rn][r]);
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        };

        for (int g = 0; g < groups; ++g) {
            mat::joint_matrix<sycl::sub_group, int32_t, mat::use::accumulator, kTm, kTn> dot[kRm][kRn];
            #pragma unroll
            for (int rm = 0; rm < kRm; ++rm)
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn)
                    mat::joint_matrix_fill(sg, dot[rm][rn], 0);

            if constexpr (G == 128) {
                load_stage_64(it, tid, m0, n0, g * 128);
                run_k64_xmx(dot);
                load_stage_64(it, tid, m0, n0, g * 128 + 64);
                run_k64_xmx(dot);
            } else {
                load_stage_64(it, tid, m0, n0, g * 64);
                run_k64_xmx(dot);
            }
            fold_group(g, dot);
        }

        // Coalesced epilogue write to Y[M, N]
        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm) {
            const int r_base = m0 + (sg_m * kRm + rm) * kTm;
            #pragma unroll
            for (int r = 0; r < kTm; ++r) {
                const int rr = r_base + r;
                if (!FastAligned && rr >= M) break;
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn) {
                    const int cc = n0 + (sg_n * kRn + rn) * kTn + lane;
                    if (FastAligned || cc < N) {
                        y[static_cast<size_t>(rr) * N + cc] = acc[rm][rn][r];
                    }
                }
            }
        }
    }
};

template <bool Affine, int G>
void run_w4a8(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    int M, int N, int K) {
    const int m_pad = pad32(M);
    const int groups = K / G;
    const int row_bytes = K / 2;

    char* base = static_cast<char*>(scratch);
    auto* xq = reinterpret_cast<int8_t*>(base);
    const size_t xq_bytes = align64(static_cast<size_t>(m_pad) * K);
    const size_t sc_bytes = align64(static_cast<size_t>(groups) * m_pad * sizeof(float));
    auto* x_scales = reinterpret_cast<float*>(base + xq_bytes);
    auto* x_sums = reinterpret_cast<float*>(base + xq_bytes + sc_bytes);

    // Stage 1: Quantize X
    const int total_sgs = m_pad * groups;
    const size_t q_wgs = static_cast<size_t>((total_sgs + kQuantSgs - 1) / kQuantSgs);
    constexpr size_t q_local = kQuantSgs * kSg;
    syclex::nd_launch(
        q, sycl::nd_range<1>(q_wgs * q_local, q_local),
        QuantA8Kernel<G>{x, xq, x_scales, x_sums, M, m_pad, K});

    // Stage 2: W4A8 INT8 XMX GEMM
    const int m_blocks = (M + kBm - 1) / kBm;
    const int n_blocks = (N + kBn - 1) / kBn;
    const size_t wgs = static_cast<size_t>(m_blocks) * n_blocks;
    const bool fast_aligned = (M % kBm == 0) && (N % kBn == 0);

    auto launch_gemm = [&](auto fast_tag) {
        constexpr bool kFast = decltype(fast_tag)::value;
        using KType = W4A8XmxKernel<Affine, G, kFast>;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1> sA(sycl::range<1>(kBm * kBk), h);
            sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>((kBk / 4) * kBn), h);
            sycl::local_accessor<int32_t, 1> sDot(sycl::range<1>((kWm * kWn) * (kTm * kTn)), h);
            syclex::nd_launch(
                h,
                sycl::nd_range<1>(wgs * kWgThreads, kWgThreads),
                KType{xq, x_scales, x_sums, codes, scales, biases, y, M, m_pad, N, K, groups, row_bytes, sA, sB, sDot});
        });
    };

    if (fast_aligned) {
        launch_gemm(std::true_type{});
    } else {
        launch_gemm(std::false_type{});
    }
}

}  // namespace

void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K,
    int group_size) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (biases != nullptr) {
        if (group_size == 64) run_w4a8<true, 64>(q, x, codes, scales, biases, y, scratch, M, N, K);
        else run_w4a8<true, 128>(q, x, codes, scales, biases, y, scratch, M, N, K);
    } else {
        if (group_size == 64) run_w4a8<false, 64>(q, x, codes, scales, biases, y, scratch, M, N, K);
        else run_w4a8<false, 128>(q, x, codes, scales, biases, y, scratch, M, N, K);
    }
}

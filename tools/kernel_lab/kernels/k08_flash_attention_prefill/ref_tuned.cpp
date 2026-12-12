#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel using official
// oneAPI joint_matrix (XMX 8x16x16 FP16->FP32 DPAS) + shared SLM K/V tiles + in-register online softmax:
// - Work-group: 8 sub-groups (128 threads, reqd_sub_group_size(16), grf_size<256>), BQ=64 query rows/WG
// - All 8 sub-groups share VNNI-packed K[DP/2, BC] and V[BC/2, DP] in SLM (BC=32, 8x KV reuse)
// - Q[8, DP] loaded once into XMX registers per sub-group; O[8, DP] stays in XMX registers across all K blocks
// - Log2-domain online softmax (sycl::exp2) in registers via joint_matrix_apply + sub-group reductions
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace mxi = sycl::ext::intel::experimental::matrix;

constexpr int kSg = 16;
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;
constexpr int kSgs = 8;       // 8 sub-groups/WG -> 64 query rows/WG
constexpr int kBq = kSgs * kTm;  // 64
constexpr int kBc = 32;       // 32 keys per block (2 XMX tiles)
constexpr int kWgThreads = kSgs * kSg;  // 128

template <int DP>
struct FlashAttnKernel {
    static constexpr int kDt = DP / kTn;      // 4 (D<=64) or 8 (D<=128)
    static constexpr int kKt = kBc / kTn;     // 2

    const sycl::half* __restrict__ Q;
    const sycl::half* __restrict__ K;
    const sycl::half* __restrict__ V;
    float* __restrict__ Out;
    int T, N, Hq, Hkv, D;
    float scale;
    bool causal;
    sycl::local_accessor<uint32_t, 1> sK_vnni;  // [DP/2, BC]
    sycl::local_accessor<uint32_t, 1> sV_vnni;  // [BC/2, DP]
    sycl::local_accessor<sycl::half, 1> sQP;    // [kSgs * kTm * max(DP, kBc)] (also reused for final O store)

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sgid * kSg + lane;

        const int q_blk = static_cast<int>(it.get_group(0));
        const int h = static_cast<int>(it.get_group(1));
        const int group = Hq / Hkv;
        const int kh = h / group;
        const int past = N - T;

        const int wg_t0 = q_blk * kBq;
        const int sg_t0 = wg_t0 + sgid * kTm;

        // Stage this sub-group's Q[8, DP] into SLM (zero-padded for D < DP or t >= T) and load into XMX registers
        constexpr int kQpStride = (DP > kBc) ? DP : kBc;
        sycl::half* my_q = &sQP[sgid * kTm * kQpStride];
        for (int idx = lane; idx < kTm * DP; idx += kSg) {
            const int r = idx / DP;
            const int d = idx % DP;
            const int t = sg_t0 + r;
            my_q[r * DP + d] = (t < T && d < D)
                ? Q[(static_cast<size_t>(t) * Hq + h) * D + d]
                : sycl::half(0.0f);
        }
        sycl::group_barrier(sg);

        auto my_q_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                 sycl::access::decorated::no>(my_q);
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, kTm, kTk, mx::layout::row_major> fragQ[kDt];
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            mx::joint_matrix_load(sg, fragQ[dt], my_q_ptr + dt * kTk, DP);
        }

        // Accumulators and online softmax state (log2 domain)
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> accO[kDt];
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            mx::joint_matrix_fill(sg, accO[dt], 0.0f);
        }

        constexpr float kNegInf = -1e30f;
        constexpr float kLog2e = 1.4426950408889634f;
        const float scale_log2 = scale * kLog2e;

        float m_row[kTm];
        float l_row[kTm];
        #pragma unroll
        for (int r = 0; r < kTm; ++r) {
            m_row[r] = kNegInf;
            l_row[r] = 0.0f;
        }

        // WG-level upper bound on keys (causal: last valid query row in this WG)
        const int wg_last_t = sycl::min(wg_t0 + kBq - 1, T - 1);
        const int wg_k_end = causal ? (past + wg_last_t + 1) : N;

        auto sK_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sK_vnni[0]));
        auto sV_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sV_vnni[0]));

        // P staging buffer in SLM per sub-group: [kTm, kBc] halves
        sycl::half* my_p = &sQP[sgid * kTm * kQpStride];
        auto my_p_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                 sycl::access::decorated::no>(my_p);

        for (int kb = 0; kb < wg_k_end; kb += kBc) {
            // Cooperatively load K[BC, DP] -> sK_vnni[DP/2, BC] and V[BC, DP] -> sV_vnni[BC/2, DP]
            for (int idx = tid; idx < kBc * (DP / 2); idx += kWgThreads) {
                const int bk = idx / (DP / 2);
                const int dp = idx % (DP / 2);
                const int gk = kb + bk;
                const int d0 = 2 * dp;
                const int d1 = d0 + 1;
                const size_t kbase = (static_cast<size_t>(gk) * Hkv + kh) * D;
                const sycl::half h0 = (gk < N && d0 < D) ? K[kbase + d0] : sycl::half(0.0f);
                const sycl::half h1 = (gk < N && d1 < D) ? K[kbase + d1] : sycl::half(0.0f);
                sK_vnni[dp * kBc + bk] = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                                         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
            }
            for (int idx = tid; idx < (kBc / 2) * DP; idx += kWgThreads) {
                const int kp = idx / DP;
                const int d = idx % DP;
                const int gk0 = kb + 2 * kp;
                const int gk1 = gk0 + 1;
                const sycl::half h0 = (gk0 < N && d < D) ? V[(static_cast<size_t>(gk0) * Hkv + kh) * D + d] : sycl::half(0.0f);
                const sycl::half h1 = (gk1 < N && d < D) ? V[(static_cast<size_t>(gk1) * Hkv + kh) * D + d] : sycl::half(0.0f);
                sV_vnni[kp * DP + d] = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                                       (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
            }
            sycl::group_barrier(it.get_group());

            // Only active sub-groups with sg_t0 < T (and within causal bound) compute
            const int sg_k_end = causal ? (past + sycl::min(sg_t0 + kTm - 1, T - 1) + 1) : N;
            if (sg_t0 < T && kb < sg_k_end) {
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn> sc[kKt];
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    mx::joint_matrix_fill(sg, sc[kt], 0.0f);
                }

                // S = Q @ K^T via XMX
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, kTk, kTn, mx::layout::ext_intel_packed> fragK;
                        mx::joint_matrix_load(sg, fragK, sK_half_ptr + (dt * (kTk / 2)) * (kBc * 2) + (kt * kTn) * 2, kBc * 2);
                        mx::joint_matrix_mad(sg, sc[kt], fragQ[dt], fragK, sc[kt]);
                    }
                }

                // Online softmax directly on accumulator tiles (lane = col in [0..15], element r = row in [0..7])
                float block_max[kTm];
                #pragma unroll
                for (int r = 0; r < kTm; ++r) block_max[r] = kNegInf;

                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    const int gk = kb + kt * kTn + lane;
                    int r = 0;
                    mxi::joint_matrix_apply(sg, sc[kt], [&](float& x, size_t, size_t) {
                        const int gt = sg_t0 + r;
                        const bool valid = (gt < T) && (gk < N) && (!causal || gk <= past + gt);
                        x = valid ? (x * scale_log2) : kNegInf;
                        block_max[r] = sycl::fmax(block_max[r], x);
                        ++r;
                    });
                }

                float alpha[kTm];
                #pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const float rm = sycl::reduce_over_group(sg, block_max[r], sycl::maximum<float>());
                    const float m_new = sycl::fmax(m_row[r], rm);
                    alpha[r] = (m_row[r] <= -1e29f) ? 0.0f : sycl::exp2(m_row[r] - m_new);
                    m_row[r] = m_new;
                }

                // Convert scores -> exp2(s - m_new), accumulate row sum l_row, and write P[8, 32] in FP16 to SLM
                float block_sum[kTm];
                #pragma unroll
                for (int r = 0; r < kTm; ++r) block_sum[r] = 0.0f;

                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    const int col = kt * kTn + lane;
                    int r = 0;
                    mxi::joint_matrix_apply(sg, sc[kt], [&](float& x, size_t, size_t) {
                        const float p = (x <= -1e29f) ? 0.0f : sycl::exp2(x - m_row[r]);
                        block_sum[r] += p;
                        my_p[r * kBc + col] = static_cast<sycl::half>(p);
                        ++r;
                    });
                }

                #pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const float rs = sycl::reduce_over_group(sg, block_sum[r], sycl::plus<float>());
                    l_row[r] = l_row[r] * alpha[r] + rs;
                }

                // Rescale O accumulators by alpha[r]
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    int r = 0;
                    mxi::joint_matrix_apply(sg, accO[dt], [&](float& x, size_t, size_t) {
                        x *= alpha[r];
                        ++r;
                    });
                }

                sycl::group_barrier(sg);

                // O += P @ V via XMX
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, kTm, kTk, mx::layout::row_major> fragP;
                    mx::joint_matrix_load(sg, fragP, my_p_ptr + kt * kTk, kBc);
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, kTk, kTn, mx::layout::ext_intel_packed> fragV;
                        mx::joint_matrix_load(sg, fragV, sV_half_ptr + (kt * (kTk / 2)) * (DP * 2) + (dt * kTn) * 2, DP * 2);
                        mx::joint_matrix_mad(sg, accO[dt], fragP, fragV, accO[dt]);
                    }
                }
            }

            sycl::group_barrier(it.get_group());
        }

        if (sg_t0 >= T) return;

        // Final normalize accO by 1 / l_row[r] and write out
        float inv_l[kTm];
        #pragma unroll
        for (int r = 0; r < kTm; ++r) {
            inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }

        // Write normalized elements directly from XMX accumulators (lane = column offset in tile, r = row 0..7)
        #pragma unroll
        for (int dt = 0; dt < kDt; ++dt) {
            const int d = dt * kTn + lane;
            int r = 0;
            mxi::joint_matrix_apply(sg, accO[dt], [&](float& x, size_t, size_t) {
                const int gt = sg_t0 + r;
                if (gt < T && d < D) {
                    Out[(static_cast<size_t>(gt) * Hq + h) * D + d] = x * inv_l[r];
                }
                ++r;
            });
        }
    }
};

template <int DP>
void launch_flash_t(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal) {
    const int q_blocks = (T + kBq - 1) / kBq;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(q_blocks) * kWgThreads, static_cast<size_t>(Hq)),
        sycl::range<2>(kWgThreads, 1));
    constexpr int kQpStride = (DP > kBc) ? DP : kBc;

    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sK_vnni(sycl::range<1>((DP / 2) * kBc), h);
        sycl::local_accessor<uint32_t, 1> sV_vnni(sycl::range<1>((kBc / 2) * DP), h);
        sycl::local_accessor<sycl::half, 1> sQP(sycl::range<1>(kSgs * kTm * kQpStride), h);
        syclex::nd_launch(h, ndr, FlashAttnKernel<DP>{Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal, sK_vnni, sV_vnni, sQP});
    });
}

}  // namespace

void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal) {
    if (T <= 0 || N <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0) return;
    if (D <= 64) {
        launch_flash_t<64>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    } else {
        launch_flash_t<128>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    }
}

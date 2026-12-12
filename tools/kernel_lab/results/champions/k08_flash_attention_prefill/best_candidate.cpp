#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace fa_xmx {
typedef float float8_v __attribute__((ext_vector_type(8)));
typedef short short8_v __attribute__((ext_vector_type(8)));
typedef int int8_v __attribute__((ext_vector_type(8)));
typedef unsigned uint4_v __attribute__((ext_vector_type(4)));
}  // namespace fa_xmx

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" fa_xmx::float8_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
    fa_xmx::float8_v acc, fa_xmx::short8_v a, fa_xmx::int8_v b);
#endif

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
using fa_xmx::float8_v;
using fa_xmx::int8_v;
using fa_xmx::short8_v;
using fa_xmx::uint4_v;

constexpr int kSg = 16;
constexpr int kSgs = 8;
constexpr int kBq = kSgs * kSg;         // 128 query rows per WG
constexpr int kWgThreads = kSgs * kSg;  // 128
constexpr int kBs = 32;                 // keys staged in SLM per tile

inline float8_v dpas(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

inline short8_v to_s8(const sycl::uint4& u) {
    uint4_v w = {u.x(), u.y(), u.z(), u.w()};
    return __builtin_bit_cast(short8_v, w);
}

inline uint32_t hbits(sycl::half x) {
    return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(x));
}

// Load 8 consecutive halves (d0..d0+7) of a row into 4 dwords; zero where invalid / out of range.
inline void load8(const sycl::half* row, bool ok, int d0, int D, bool vec8, uint32_t (&o)[4]) {
    o[0] = 0u; o[1] = 0u; o[2] = 0u; o[3] = 0u;
    if (!ok) return;
    if (vec8) {
        if (d0 < D) {
            const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(row + d0);
            o[0] = v.x(); o[1] = v.y(); o[2] = v.z(); o[3] = v.w();
        }
    } else {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int da = d0 + 2 * m;
            const uint32_t lo = (da < D) ? hbits(row[da]) : 0u;
            const uint32_t hi = (da + 1 < D) ? hbits(row[da + 1]) : 0u;
            o[m] = lo | (hi << 16);
        }
    }
}

template <int DP>
struct FlashKernel {
    static constexpr int kChunks = DP / 8;
    static constexpr int kDt = DP / 16;
    static constexpr int kE = DP / 8;
    static constexpr int kLdk4 = kBs / 8 + 1;     // uint4 per K^T row (padded)
    static constexpr int kLdkW = kLdk4 * 4;       // dwords per K^T row
    static constexpr int kLdv4 = kChunks + 1;     // uint4 per V row (padded)

    static constexpr int kKTot = (kBs / 2) * kChunks;
    static constexpr int kKIters = (kKTot + kWgThreads - 1) / kWgThreads;
    static constexpr int kVTot = kBs * kChunks;
    static constexpr int kVIters = (kVTot + kWgThreads - 1) / kWgThreads;

    const sycl::half* __restrict__ Q;
    const sycl::half* __restrict__ K;
    const sycl::half* __restrict__ V;
    float* __restrict__ Out;
    int T, N, Hq, Hkv, D;
    float scale;
    bool causal;
    sycl::local_accessor<sycl::uint4, 1> sKT;  // [DP][kLdk4]  (K transposed, key pairs packed)
    sycl::local_accessor<sycl::uint4, 1> sV;   // [kBs][kLdv4] (V row-major)

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sgid * kSg + lane;

        const int nq = (T + kBq - 1) / kBq;
        const int g0 = static_cast<int>(it.get_group(0));
        const int q_blk = causal ? (nq - 1 - g0) : g0;
        const int h = static_cast<int>(it.get_group(1));
        const int group = Hq / Hkv;
        const int kh = h / group;
        const int past = N - T;

        const int wg_t0 = q_blk * kBq;
        const int sg_t0 = wg_t0 + sgid * kSg;
        const int t = sg_t0 + lane;
        const bool active = sg_t0 < T;
        const bool vec8 = ((D & 7) == 0);

        // Q^T resident B fragments: lane = query, dword j = (d0+2j, d0+2j+1)
        int8_v qb[kDt];
        {
            const sycl::half* qrow = Q + (static_cast<size_t>(t) * Hq + h) * D;
            const bool ok = active && (t < T);
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                uint32_t a[4], b[4];
                load8(qrow, ok, dt * 16, D, vec8, a);
                load8(qrow, ok, dt * 16 + 8, D, vec8, b);
                int8_v v;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] = static_cast<int>(a[j]);
                    v[4 + j] = static_cast<int>(b[j]);
                }
                qb[dt] = v;
            }
        }

        float8_v zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float8_v acc[kE];
        #pragma unroll
        for (int e = 0; e < kE; ++e) acc[e] = zero8;

        constexpr float kNegInf = -1e30f;
        constexpr float kLog2e = 1.4426950408889634f;
        constexpr float kThr = 8.0f;
        const float sl = scale * kLog2e;

        float m = kNegInf;
        float l = 0.0f;

        const int wg_last_t = sycl::min(wg_t0 + kBq - 1, T - 1);
        const int wg_k_end = causal ? (past + wg_last_t + 1) : N;
        const int sg_k_end = causal ? (past + sycl::min(sg_t0 + kSg - 1, T - 1) + 1) : N;

        uint32_t* sKTw = reinterpret_cast<uint32_t*>(&sKT[0]);

        for (int kb = 0; kb < wg_k_end; kb += kBs) {
            // ---- issue all global loads for this tile first ----
            uint32_t ka[kKIters][4], kc[kKIters][4];
            uint32_t va[kVIters][4];
            #pragma unroll
            for (int i = 0; i < kKIters; ++i) {
                const int idx = tid + i * kWgThreads;
                #pragma unroll
                for (int q2 = 0; q2 < 4; ++q2) { ka[i][q2] = 0u; kc[i][q2] = 0u; }
                if (idx < kKTot) {
                    const int kp = idx & 15;          // kBs/2 == 16
                    const int c = idx >> 4;
                    const int gk0 = kb + 2 * kp;
                    const int gk1 = gk0 + 1;
                    load8(K + (static_cast<size_t>(gk0) * Hkv + kh) * D, gk0 < N, c * 8, D, vec8, ka[i]);
                    load8(K + (static_cast<size_t>(gk1) * Hkv + kh) * D, gk1 < N, c * 8, D, vec8, kc[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < kVIters; ++i) {
                const int idx = tid + i * kWgThreads;
                #pragma unroll
                for (int q2 = 0; q2 < 4; ++q2) va[i][q2] = 0u;
                if (idx < kVTot) {
                    const int c = idx % kChunks;
                    const int key = idx / kChunks;
                    const int gk = kb + key;
                    load8(V + (static_cast<size_t>(gk) * Hkv + kh) * D, gk < N, c * 8, D, vec8, va[i]);
                }
            }
            // ---- stores into SLM ----
            #pragma unroll
            for (int i = 0; i < kKIters; ++i) {
                const int idx = tid + i * kWgThreads;
                if (idx < kKTot) {
                    const int kp = idx & 15;
                    const int c = idx >> 4;
                    uint32_t* dst = sKTw + (c * 8) * kLdkW + kp;
                    #pragma unroll
                    for (int mm = 0; mm < 4; ++mm) {
                        dst[(2 * mm) * kLdkW] = (ka[i][mm] & 0xffffu) | (kc[i][mm] << 16);
                        dst[(2 * mm + 1) * kLdkW] = (ka[i][mm] >> 16) | (kc[i][mm] & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < kVIters; ++i) {
                const int idx = tid + i * kWgThreads;
                if (idx < kVTot) {
                    const int c = idx % kChunks;
                    const int key = idx / kChunks;
                    sV[key * kLdv4 + c] = sycl::uint4(va[i][0], va[i][1], va[i][2], va[i][3]);
                }
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                #pragma unroll 1
                for (int j = 0; j < kBs / 16; ++j) {
                    const int kbs = kb + 16 * j;
                    if (kbs >= sg_k_end) break;

                    // S^T = K * Q^T  : two 8-key tiles x 16 queries
                    float8_v s0 = zero8, s1 = zero8;
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int row = (dt * 16 + lane) * kLdk4 + 2 * j;
                        const sycl::uint4 u0 = sKT[row];
                        const sycl::uint4 u1 = sKT[row + 1];
                        s0 = dpas(s0, to_s8(u0), qb[dt]);
                        s1 = dpas(s1, to_s8(u1), qb[dt]);
                    }

                    float v[16];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = s0[i] * sl;
                        v[8 + i] = s1[i] * sl;
                    }

                    const bool need_mask = (kbs + 16 > N) || (causal && (kbs + 15 > past + sg_t0));
                    if (need_mask) {
                        int lim = N - 1;
                        if (causal) lim = sycl::min(lim, past + t);
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if (kbs + i > lim) v[i] = kNegInf;
                        }
                    }

                    float bm = v[0];
                    #pragma unroll
                    for (int i = 1; i < 16; ++i) bm = sycl::fmax(bm, v[i]);

                    const bool upd = bm > (m + kThr);
                    if (sycl::any_of_group(sg, upd)) {
                        const float mn = upd ? bm : m;
                        const float alpha = upd ? sycl::native::exp2(m - mn) : 1.0f;
                        m = mn;
                        l *= alpha;
                        #pragma unroll
                        for (int e = 0; e < kE; ++e) acc[e] = acc[e] * alpha;
                    }

                    float ps = 0.0f;
                    uint32_t hb[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float p = (v[i] <= -1e29f) ? 0.0f : sycl::native::exp2(v[i] - m);
                        ps += p;
                        hb[i] = hbits(static_cast<sycl::half>(p));
                    }
                    l += ps;

                    int8_v pb;
                    #pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        pb[jj] = static_cast<int>(hb[2 * jj] | (hb[2 * jj + 1] << 16));
                    }

                    // O^T += V^T * P^T
                    #pragma unroll
                    for (int e = 0; e < kE; ++e) {
                        const sycl::uint4 u = sV[(16 * j + lane) * kLdv4 + e];
                        acc[e] = dpas(acc[e], to_s8(u), pb);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (!active || t >= T) return;

        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* orow = Out + (static_cast<size_t>(t) * Hq + h) * D;
        #pragma unroll
        for (int e = 0; e < kE; ++e) {
            const int d0 = e * 8;
            if (d0 >= D) continue;
            const float8_v o = acc[e] * inv;
            if (vec8) {
                *reinterpret_cast<float8_v*>(orow + d0) = o;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (d0 + i < D) orow[d0 + i] = o[i];
                }
            }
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
    using KernelT = FlashKernel<DP>;
    const int q_blocks = (T + kBq - 1) / kBq;
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(q_blocks) * kWgThreads, static_cast<size_t>(Hq)),
        sycl::range<2>(kWgThreads, 1));

    syclex::submit(q, [&](sycl::handler& hd) {
        sycl::local_accessor<sycl::uint4, 1> sKT(sycl::range<1>(static_cast<size_t>(DP) * KernelT::kLdk4), hd);
        sycl::local_accessor<sycl::uint4, 1> sV(sycl::range<1>(static_cast<size_t>(kBs) * KernelT::kLdv4), hd);
        syclex::nd_launch(hd, ndr, KernelT{Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal, sKT, sV});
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
    } else if (D <= 96) {
        launch_flash_t<96>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    } else {
        launch_flash_t<128>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    }
}

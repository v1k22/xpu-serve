// k23_xmx_gemv_verify — Multi-row Q4 XMX GEMV (M = 1..32) for MTP speculative verification.
//
// Round 1 optimizations:
// - M <= 4  : Fused single-kernel XMX GEMV (zero prep launch, zero scratch):
//             * Clean pipelined loop + epilogue (eliminates redundant last-panel code/meta prefetch)
//             * Per-block FP32->FP16 conversion into short4_v a[kR] (cuts register pressure by 24 GRFs)
//             * True zero-SLM multi-N-tile (NT=4) kernel for slices==1, and NT=2 WG grouping for slices<=4
//             * Exact MR-row SLM stride
// - M >= 5  : Fast panel-major PrepQ4 (full 128-K panels, 4 SGs/WG) + Software-pipelined Q4VerifyKernel:
//             * 1-panel-ahead software pipelining + clean epilogue (eliminates P=4 GRF spilling on ROWS=8
//               and overlaps DRAM/L2 fetch with XMX compute across all M >= 5)
//             * Contiguous wave-aware K-split (exact full-wave occupancy, e.g. slices=5 -> 2.0 waves on N=8192)
//             * True zero-SLM multi-N-tile (NT=4) kernel for slices==1 (no dummy SLM / WG cap throttling)
//             * Multi-N-tile (NT=2) WG grouping for slices<=4 on large N (2x L1 x-sharing, <=16 WGs/Xe-core)
//             * Paired 2D block loads overlapped with Q4 widening + scalar uniform group-sum reads

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"

namespace k23v {

using namespace klab_xmx;
using half = sycl::half;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSG = 16;
constexpr int kTk = 16;
constexpr int kPanel = 128;
constexpr int kMaxSlices = 16;

inline int q4_rows(int m) { return m <= 8 ? 8 : m <= 16 ? 16 : 32; }

// 0 4 1 5 2 6 3 7 8 12 9 13 ... (matches widen_q4_64's K-pair order)
inline int perm_q4(int l) { return (l & 8) | ((l & 1) << 2) | ((l >> 1) & 3); }

template <int G>
struct alignas((kPanel / G) * sizeof(half)) Q4Meta {
    static constexpr int kCount = kPanel / G;
    half value[kCount];
};

template <int G>
inline Q4Meta<G> load_q4_meta(const half* p) {
    Q4Meta<G> res;
    __builtin_memcpy(&res, __builtin_assume_aligned(p, alignof(Q4Meta<G>)), sizeof(res));
    return res;
}

inline sycl::vec<uint32_t, 16> load_q4_codes(const uint8_t* p) {
    sycl::vec<uint32_t, 16> res;
    __builtin_memcpy(&res, __builtin_assume_aligned(p, 64), sizeof(res));
    return res;
}

// 16 Q4 columns (2 dwords) -> FP16(64 + q) pairs in perm_q4 order.
inline int8_v widen_q4_64(const sycl::vec<uint32_t, 16>& line, int run) {
    constexpr uint32_t kMask = 0x00F000F0u;
    constexpr uint32_t kBase = 0x54005400u;
    const uint32_t w0 = line[run * 2];
    const uint32_t w1 = line[run * 2 + 1];
    int8_v b;
    b[0] = static_cast<int>(((w0 << 4) & kMask) | kBase);
    b[1] = static_cast<int>((w0 & kMask) | kBase);
    b[2] = static_cast<int>(((w0 >> 4) & kMask) | kBase);
    b[3] = static_cast<int>(((w0 >> 8) & kMask) | kBase);
    b[4] = static_cast<int>(((w1 << 4) & kMask) | kBase);
    b[5] = static_cast<int>((w1 & kMask) | kBase);
    b[6] = static_cast<int>(((w1 >> 4) & kMask) | kBase);
    b[7] = static_cast<int>(((w1 >> 8) & kMask) | kBase);
    return b;
}

// nibbles q and q+4 of a code dword -> packed FP16 pair (64 + lo, 64 + hi). q is a compile-time constant.
inline int nib2(uint32_t w, int q) {
    const uint32_t s = q == 0 ? (w << 4) : (w >> (4 * q - 4));
    return static_cast<int>((s & 0x00F000F0u) | 0x54005400u);
}

struct KPlan {
    int slices;
    int per;
};

// Wave-aware contiguous K-split: minimize waves * (panels per sub-group + reduction overhead).
inline KPlan plan_k_split(int64_t n_tiles, int panels, int64_t slots) {
    KPlan best{1, panels};
    double best_cost = 1e30;
    const int smax = std::min(kMaxSlices, panels);
    for (int s = 1; s <= smax; ++s) {
        const int per = (panels + s - 1) / s;
        const int s2 = (panels + per - 1) / per;
        if (s2 != s) continue;
        const int64_t total = n_tiles * s2;
        const int64_t waves = (total + slots - 1) / slots;
        const double cost = static_cast<double>(waves) * (static_cast<double>(per) + (s2 > 1 ? 1.0 : 0.0));
        if (cost <= best_cost) {
            best_cost = cost;
            best = {s2, per};
        }
    }
    return best;
}

// =============================================================================================
// Fused small-M kernel (M <= 4): 8x4 DPAS, x converted on the fly per block, clean epilogue.
// =============================================================================================
template <int G, bool AFF, int MR>
struct FusedSmallOps {
    static constexpr int kGroups = kPanel / G;
    static constexpr int kBlk = G == 32 ? 32 : 64;
    static constexpr int kR = kBlk / kTk;
    static constexpr int kBPG = G / kBlk;

    static inline void compute_panel(float4_v& acc, const sycl::vec<uint32_t, 16>& cw, const Q4Meta<G>& sv,
                                     const Q4Meta<G>& bv, const int8_v& ones, const float* xl, int k, int p) {
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float4_v dot = {};
            float4_v sx = {};
#pragma unroll
            for (int bb = 0; bb < kBPG; ++bb) {
                const int blk = g * kBPG + bb;
                short4_v a[kR] = {};
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    const float* const xp = xl + static_cast<size_t>(r) * static_cast<size_t>(k) +
                                            static_cast<size_t>(p) * kPanel + static_cast<size_t>(blk) * kBlk;
                    if constexpr (G == 32) {
                        const float2_v v = *reinterpret_cast<const float2_v*>(__builtin_assume_aligned(xp, 8));
                        a[0][r] = sycl::bit_cast<short>(static_cast<half>(v[0]));
                        a[1][r] = sycl::bit_cast<short>(static_cast<half>(v[1]));
                    } else {
                        const float4_v v = *reinterpret_cast<const float4_v*>(__builtin_assume_aligned(xp, 16));
                        a[0][r] = sycl::bit_cast<short>(static_cast<half>(v[0]));
                        a[1][r] = sycl::bit_cast<short>(static_cast<half>(v[1]));
                        a[2][r] = sycl::bit_cast<short>(static_cast<half>(v[2]));
                        a[3][r] = sycl::bit_cast<short>(static_cast<half>(v[3]));
                    }
                }
#pragma unroll
                for (int t = 0; t < kR; ++t) {
                    int8_v b;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (G == 32) {
                            b[i] = nib2(cw[4 * blk + (i >> 1)], 2 * (i & 1) + t);
                        } else {
                            b[i] = nib2(cw[8 * blk + i], t);
                        }
                    }
                    dot = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot, a[t], b);
                    sx = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(sx, a[t], ones);
                }
            }
            const float sc = static_cast<float>(sv.value[g]);
            float corr = 0.0f;
            if constexpr (AFF) corr = sycl::fma(-64.0f, sc, static_cast<float>(bv.value[g]));
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if constexpr (AFF) {
                    acc[r] = sycl::fma(sc, dot[r], sycl::fma(corr, sx[r], acc[r]));
                } else {
                    acc[r] = sycl::fma(sc, sycl::fma(-72.0f, sx[r], dot[r]), acc[r]);
                }
            }
        }
    }

    static inline float4_v run_slice(const float* xl, const uint8_t* rc, const half* rs, const half* rb, int k, int p0,
                                     int p1) {
        int8_v ones;
#pragma unroll
        for (int i = 0; i < 8; ++i) ones[i] = 0x3C003C00;

        float4_v acc = {};

        sycl::vec<uint32_t, 16> cw = load_q4_codes(rc + static_cast<size_t>(p0) * (kPanel / 2));
        Q4Meta<G> sv = load_q4_meta<G>(rs + static_cast<size_t>(p0) * kGroups);
        Q4Meta<G> bv = sv;
        if constexpr (AFF) bv = load_q4_meta<G>(rb + static_cast<size_t>(p0) * kGroups);

#pragma unroll 1
        for (int p = p0; p + 1 < p1; ++p) {
            const size_t pn = static_cast<size_t>(p + 1);
            const sycl::vec<uint32_t, 16> cwn = load_q4_codes(rc + pn * (kPanel / 2));
            const Q4Meta<G> svn = load_q4_meta<G>(rs + pn * kGroups);
            Q4Meta<G> bvn = svn;
            if constexpr (AFF) bvn = load_q4_meta<G>(rb + pn * kGroups);

            compute_panel(acc, cw, sv, bv, ones, xl, k, p);

            cw = cwn;
            sv = svn;
            bv = bvn;
        }
        compute_panel(acc, cw, sv, bv, ones, xl, k, p1 - 1);
        return acc;
    }
};

// Zero-SLM specialization for slices == 1 (NT = 4 N-tiles per WG, no local_accessor, no barrier).
template <int G, bool AFF, int MR, int NT>
struct FusedSmallMNoSLM {
    const float* x;
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    float* y;
    int n, k, n_tiles;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSG>, intelex::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tile_in_wg = static_cast<int>(sg.get_group_linear_id());
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        if (tile >= n_tiles) return;

        const int feature = tile * kSG + lane;
        const int panels = k / kPanel;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFF ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;
        const int xoff = G == 32 ? (8 * (lane >> 2) + 2 * ((lane >> 1) & 1) + 4 * (lane & 1)) : 4 * lane;

        const float4_v acc = FusedSmallOps<G, AFF, MR>::run_slice(x + xoff, rc, rs, rb, k, 0, panels);

#pragma unroll
        for (int r = 0; r < MR; ++r)
            y[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(feature)] = acc[r];
    }
};

// SLM K-split specialization for slices > 1 (NT = 1 or 2 N-tiles per WG).
template <int G, bool AFF, int MR, int NT>
struct FusedSmallMSLM {
    const float* x;
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    float* y;
    sycl::local_accessor<float, 1> slm;
    int n, k, per, slices;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSG>, intelex::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int tile_in_wg = NT == 1 ? 0 : (sg_id / slices);
        const int sid = NT == 1 ? sg_id : (sg_id - tile_in_wg * slices);
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        const int feature = tile * kSG + lane;
        const int panels = k / kPanel;
        const int p0 = sid * per;
        const int p1 = std::min(p0 + per, panels);

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFF ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;
        const int xoff = G == 32 ? (8 * (lane >> 2) + 2 * ((lane >> 1) & 1) + 4 * (lane & 1)) : 4 * lane;

        const float4_v acc = FusedSmallOps<G, AFF, MR>::run_slice(x + xoff, rc, rs, rb, k, p0, p1);

        constexpr int kStride = MR * kSG;
        const int slm_tile_base = tile_in_wg * (slices * kStride);
#pragma unroll
        for (int r = 0; r < MR; ++r) slm[slm_tile_base + sid * kStride + r * kSG + lane] = acc[r];
        sycl::group_barrier(it.get_group());

        for (int row = sid; row < MR; row += slices) {
            const int base = slm_tile_base + row * kSG + lane;
            float v0 = 0.0f, v1 = 0.0f;
            int s = 0;
            for (; s + 1 < slices; s += 2) {
                v0 += slm[base + s * kStride];
                v1 += slm[base + (s + 1) * kStride];
            }
            if (s < slices) v0 += slm[base + s * kStride];
            y[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature)] = v0 + v1;
        }
    }
};

template <int G, bool AFF, int MR>
void launch_small(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales, const half* biases,
                  float* out, int N, int K, const KPlan& pl) {
    const int n_tiles = N / kSG;
    const int s = pl.slices;
    if (s == 1) {
        constexpr int NT = 4;
        const size_t wgs = static_cast<size_t>((n_tiles + NT - 1) / NT);
        const size_t local = static_cast<size_t>(NT) * kSG;
        q.parallel_for(sycl::nd_range<1>(wgs * local, local),
                       FusedSmallMNoSLM<G, AFF, MR, NT>{x, codes, scales, biases, out, N, K, n_tiles});
        return;
    }
    if ((n_tiles & 1) == 0 && s <= 4 && n_tiles >= 320) {
        constexpr int NT = 2;
        const size_t wgs = static_cast<size_t>(n_tiles / NT);
        const size_t slm_elems = static_cast<size_t>(NT) * static_cast<size_t>(s) * MR * kSG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(NT) * static_cast<size_t>(s) * kSG;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           FusedSmallMSLM<G, AFF, MR, NT>{x, codes, scales, biases, out, slm, N, K, pl.per, s});
        });
    } else {
        constexpr int NT = 1;
        const size_t wgs = static_cast<size_t>(n_tiles);
        const size_t slm_elems = static_cast<size_t>(s) * MR * kSG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(s) * kSG;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           FusedSmallMSLM<G, AFF, MR, NT>{x, codes, scales, biases, out, slm, N, K, pl.per, s});
        });
    }
}

template <int G, bool AFF>
void dispatch_small_m(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales,
                      const half* biases, float* out, int M, int N, int K, const KPlan& pl) {
    switch (M) {
        case 1: return launch_small<G, AFF, 1>(q, x, codes, scales, biases, out, N, K, pl);
        case 2: return launch_small<G, AFF, 2>(q, x, codes, scales, biases, out, N, K, pl);
        case 3: return launch_small<G, AFF, 3>(q, x, codes, scales, biases, out, N, K, pl);
        default: return launch_small<G, AFF, 4>(q, x, codes, scales, biases, out, N, K, pl);
    }
}

template <int G>
void dispatch_small(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales, const half* biases,
                    float* out, int M, int N, int K, const KPlan& pl) {
    if (biases != nullptr)
        dispatch_small_m<G, true>(q, x, codes, scales, biases, out, M, N, K, pl);
    else
        dispatch_small_m<G, false>(q, x, codes, scales, biases, out, M, N, K, pl);
}

// =============================================================================================
// Large-M path (M >= 5): full-panel PrepQ4 (4 SGs/WG) + software-pipelined XMX GEMV.
// =============================================================================================
template <int G>
struct PrepQ4 {
    const float* x;
    half* xh;
    float* xs;
    int m;
    int k;
    int panels;
    int rows;

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        constexpr int kGroups = kPanel / G;
        constexpr int kGroupRuns = G / kTk;

        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(it.get_group(0)) * static_cast<int>(sg.get_group_linear_range()) +
                          static_cast<int>(sg.get_group_linear_id());
        const int total_sgs = m * panels;
        if (sg_id >= total_sgs) return;

        const int row = sg_id / panels;
        const int panel = sg_id - row * panels;
        const int first = panel * kPanel;
        const int src_lane = perm_q4(lane);

        const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(k) + static_cast<size_t>(first);
        const size_t dst_base =
            (static_cast<size_t>(panel) * static_cast<size_t>(m) + static_cast<size_t>(row)) * kPanel;
        const auto zero = static_cast<uint16_t>(static_cast<int64_t>(k) >> 40);  // opaque zero preserves f16 rounding

#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < kGroupRuns; ++j) {
                const int run = g * kGroupRuns + j;
                const float v = x[src_base + static_cast<size_t>(run * kTk + src_lane)];
                const half h = static_cast<half>(v);
                xh[dst_base + static_cast<size_t>(run * kTk + lane)] = h;
                const uint16_t bits = sycl::bit_cast<uint16_t>(h);
                sum += static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(bits ^ zero)));
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) {
                const size_t gidx = static_cast<size_t>(panel) * kGroups + g;
                float* const dst = xs + gidx * static_cast<size_t>(rows);
                dst[row] = sum;
                for (int r = row + m; r < rows; r += m) dst[r] = 0.0f;
            }
        }
    }
};

template <int G>
void prep_q4_t(sycl::queue& q, const float* x, half* xh, float* xs, int m, int k) {
    constexpr size_t kSGsPerWG = 4;
    const int panels = k / kPanel;
    const int rows = q4_rows(m);
    const size_t total_sgs = static_cast<size_t>(m) * static_cast<size_t>(panels);
    const size_t wgs = (total_sgs + kSGsPerWG - 1) / kSGsPerWG;
    const size_t local = kSGsPerWG * kSG;
    q.parallel_for(sycl::nd_range<1>(wgs * local, local), PrepQ4<G>{x, xh, xs, m, k, panels, rows});
}

template <int G, bool AFFINE, int ROWS>
struct Q4VerifyOps {
    static constexpr int kCr = 8;
    static constexpr int kChains = ROWS / kCr;
    static constexpr int kGroups = kPanel / G;
    static constexpr int kGroupRuns = G / kTk;
    static constexpr int kXWidth = kPanel * 2 - 1;
    using AccVec = float8_v;

    static inline short8_v lo_a8(ushort16_v v) {
        const ushort8_v part = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
        return __builtin_bit_cast(short8_v, part);
    }
    static inline short8_v hi_a8(ushort16_v v) {
        const ushort8_v part = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
        return __builtin_bit_cast(short8_v, part);
    }

    static inline void compute_panel(AccVec (&acc)[kChains], const sycl::vec<uint32_t, 16>& packed,
                                     const Q4Meta<G>& sv, const Q4Meta<G>& bv, long x_base, int x_height,
                                     const float* panel_sums) {
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            AccVec dot[kChains] = {};
            if constexpr (ROWS == 8) {
#pragma unroll
                for (int j = 0; j < kGroupRuns; j += 2) {
                    const int run = g * kGroupRuns + j;
                    const int col = run * kTk;
                    const ushort8_v av0 = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    const ushort8_v av1 = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col + kTk, 0});
                    const int8_v b0 = widen_q4_64(packed, run);
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], __builtin_bit_cast(short8_v, av0),
                                                                          b0);
                    const int8_v b1 = widen_q4_64(packed, run + 1);
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], __builtin_bit_cast(short8_v, av1),
                                                                          b1);
                }
            } else if constexpr (ROWS == 16) {
#pragma unroll
                for (int j = 0; j < kGroupRuns; ++j) {
                    const int run = g * kGroupRuns + j;
                    const int col = run * kTk;
                    const ushort16_v av = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    const int8_v b = widen_q4_64(packed, run);
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], lo_a8(av), b);
                    dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], hi_a8(av), b);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kGroupRuns; ++j) {
                    const int run = g * kGroupRuns + j;
                    const int col = run * kTk;
                    const ushort16_v av0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    const ushort16_v av1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 16});
                    const int8_v b = widen_q4_64(packed, run);
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], lo_a8(av0), b);
                    dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], hi_a8(av0), b);
                    dot[2] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[2], lo_a8(av1), b);
                    dot[3] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[3], hi_a8(av1), b);
                }
            }

            const float sc = static_cast<float>(sv.value[g]);
            float corr = 0.0f;
            if constexpr (AFFINE) corr = sycl::fma(-64.0f, sc, static_cast<float>(bv.value[g]));
            const float* const gs = static_cast<const float*>(
                __builtin_assume_aligned(panel_sums + static_cast<size_t>(g) * ROWS, 32));

#pragma unroll
            for (int t = 0; t < kChains; ++t) {
#pragma unroll
                for (int r = 0; r < kCr; ++r) {
                    const float xs_r = gs[t * kCr + r];
                    if constexpr (AFFINE) {
                        acc[t][r] = sycl::fma(sc, dot[t][r], sycl::fma(corr, xs_r, acc[t][r]));
                    } else {
                        acc[t][r] = sycl::fma(sc, sycl::fma(-72.0f, xs_r, dot[t][r]), acc[t][r]);
                    }
                }
            }
        }
    }

    static inline void run_slice(AccVec (&acc)[kChains], const uint8_t* rc, const half* rs, const half* rb,
                                 const half* xh, const float* xs_base, int m, int p0, int p1) {
        const int x_height = m - 1;
        const size_t x_panel_size = static_cast<size_t>(m) * kPanel;

        sycl::vec<uint32_t, 16> cw = load_q4_codes(rc + static_cast<size_t>(p0) * (kPanel / 2));
        Q4Meta<G> sv = load_q4_meta<G>(rs + static_cast<size_t>(p0) * kGroups);
        Q4Meta<G> bv = sv;
        if constexpr (AFFINE) bv = load_q4_meta<G>(rb + static_cast<size_t>(p0) * kGroups);

#pragma unroll 1
        for (int p = p0; p + 1 < p1; ++p) {
            const size_t pn = static_cast<size_t>(p + 1);
            const sycl::vec<uint32_t, 16> cwn = load_q4_codes(rc + pn * (kPanel / 2));
            const Q4Meta<G> svn = load_q4_meta<G>(rs + pn * kGroups);
            Q4Meta<G> bvn = svn;
            if constexpr (AFFINE) bvn = load_q4_meta<G>(rb + pn * kGroups);

            const long x_base = reinterpret_cast<long>(xh + static_cast<size_t>(p) * x_panel_size);
            const float* const panel_sums = xs_base + static_cast<size_t>(p) * kGroups * ROWS;
            compute_panel(acc, cw, sv, bv, x_base, x_height, panel_sums);

            cw = cwn;
            sv = svn;
            bv = bvn;
        }
        {
            const int p = p1 - 1;
            const long x_base = reinterpret_cast<long>(xh + static_cast<size_t>(p) * x_panel_size);
            const float* const panel_sums = xs_base + static_cast<size_t>(p) * kGroups * ROWS;
            compute_panel(acc, cw, sv, bv, x_base, x_height, panel_sums);
        }
    }
};

// Zero-SLM specialization for slices == 1 (NT = 4 N-tiles per WG).
template <int G, bool AFFINE, int ROWS, int GRF, int NT>
struct Q4VerifyNoSLM {
    using Ops = Q4VerifyOps<G, AFFINE, ROWS>;

    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs_base;
    float* y;
    int m, n, k, n_tiles;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSG>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tile_in_wg = static_cast<int>(sg.get_group_linear_id());
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        if (tile >= n_tiles) return;

        const int feature = tile * kSG + lane;
        const int panels = k / kPanel;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        typename Ops::AccVec acc[Ops::kChains] = {};
        Ops::run_slice(acc, rc, rs, rb, xh, xs_base, m, 0, panels);

#pragma unroll
        for (int t = 0; t < Ops::kChains; ++t) {
#pragma unroll
            for (int r = 0; r < Ops::kCr; ++r) {
                const int row = t * Ops::kCr + r;
                if (row < m)
                    y[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature)] = acc[t][r];
            }
        }
    }
};

// SLM K-split specialization for slices > 1 (NT = 1 or 2 N-tiles per WG).
template <int G, bool AFFINE, int ROWS, int GRF, int NT>
struct Q4VerifySLM {
    using Ops = Q4VerifyOps<G, AFFINE, ROWS>;

    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs_base;
    float* y;
    sycl::local_accessor<float, 1> slm;
    int m, n, k, per, slices;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSG>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int tile_in_wg = NT == 1 ? 0 : (sg_id / slices);
        const int sid = NT == 1 ? sg_id : (sg_id - tile_in_wg * slices);
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        const int feature = tile * kSG + lane;
        const int panels = k / kPanel;
        const int p0 = sid * per;
        const int p1 = std::min(p0 + per, panels);

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        typename Ops::AccVec acc[Ops::kChains] = {};
        Ops::run_slice(acc, rc, rs, rb, xh, xs_base, m, p0, p1);

        constexpr int kStride = ROWS * kSG;
        const int slm_tile_base = tile_in_wg * (slices * kStride);
#pragma unroll
        for (int t = 0; t < Ops::kChains; ++t) {
#pragma unroll
            for (int r = 0; r < Ops::kCr; ++r) {
                const int row = t * Ops::kCr + r;
                if (row < m) slm[slm_tile_base + sid * kStride + row * kSG + lane] = acc[t][r];
            }
        }
        sycl::group_barrier(it.get_group());

        for (int row = sid; row < m; row += slices) {
            const int base = slm_tile_base + row * kSG + lane;
            float v0 = 0.0f, v1 = 0.0f;
            int s = 0;
            for (; s + 1 < slices; s += 2) {
                v0 += slm[base + s * kStride];
                v1 += slm[base + (s + 1) * kStride];
            }
            if (s < slices) v0 += slm[base + s * kStride];
            y[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature)] = v0 + v1;
        }
    }
};

struct Args {
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs;
    float* y;
    int m, n, k;
};

template <int G, bool AFF, int ROWS, int GRF>
void launch_verify(sycl::queue& q, const Args& a, const KPlan& pl) {
    const int n_tiles = a.n / kSG;
    const int s = pl.slices;
    if (s == 1) {
        constexpr int NT = 4;
        const size_t wgs = static_cast<size_t>((n_tiles + NT - 1) / NT);
        const size_t local = static_cast<size_t>(NT) * kSG;
        q.parallel_for(sycl::nd_range<1>(wgs * local, local),
                       Q4VerifyNoSLM<G, AFF, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y, a.m, a.n,
                                                            a.k, n_tiles});
        return;
    }
    if ((n_tiles & 1) == 0 && s <= 4 && n_tiles >= 320) {
        constexpr int NT = 2;
        const size_t wgs = static_cast<size_t>(n_tiles / NT);
        const size_t slm_elems = static_cast<size_t>(NT) * static_cast<size_t>(s) * ROWS * kSG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(NT) * static_cast<size_t>(s) * kSG;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           Q4VerifySLM<G, AFF, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y, slm, a.m,
                                                              a.n, a.k, pl.per, s});
        });
    } else {
        constexpr int NT = 1;
        const size_t wgs = static_cast<size_t>(n_tiles);
        const size_t slm_elems = static_cast<size_t>(s) * ROWS * kSG;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(s) * kSG;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           Q4VerifySLM<G, AFF, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y, slm, a.m,
                                                              a.n, a.k, pl.per, s});
        });
    }
}

template <int G, bool AFF>
void dispatch_rows(sycl::queue& q, const Args& a, int rows, const KPlan& pl) {
    switch (rows) {
        case 8: return launch_verify<G, AFF, 8, 128>(q, a, pl);
        case 16: return launch_verify<G, AFF, 16, 128>(q, a, pl);
        default: return launch_verify<G, AFF, 32, 256>(q, a, pl);
    }
}

template <int G>
void dispatch_aff(sycl::queue& q, const Args& a, int rows, const KPlan& pl, bool affine) {
    if (affine)
        dispatch_rows<G, true>(q, a, rows, pl);
    else
        dispatch_rows<G, false>(q, a, rows, pl);
}

inline int compute_units(sycl::queue& q) {
    static const int cu = [&]() {
        int v = 160;
        try {
            v = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        } catch (...) {
            v = 160;
        }
        return std::clamp(v, 16, 4096);
    }();
    return cu;
}

}  // namespace k23v

void launch_xmx_gemv_verify(sycl::queue& q, const float* x, const uint8_t* codes, const sycl::half* scales,
                            const sycl::half* biases, float* out, void* scratch, size_t scratch_bytes, int M, int N,
                            int K, int group_size) {
    using namespace k23v;
    (void)scratch_bytes;
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int cu = compute_units(q);
    const int64_t n_tiles = N / kSG;
    const int panels = K / kPanel;

    // ---------------- Fused single-kernel path for M <= 4 ----------------
    if (M <= 4) {
        const int64_t slots = static_cast<int64_t>(cu) * 8;
        const KPlan pl = plan_k_split(n_tiles, panels, slots);
        switch (group_size) {
            case 32: dispatch_small<32>(q, x, codes, scales, biases, out, M, N, K, pl); break;
            case 64: dispatch_small<64>(q, x, codes, scales, biases, out, M, N, K, pl); break;
            default: dispatch_small<128>(q, x, codes, scales, biases, out, M, N, K, pl); break;
        }
        return;
    }

    // ---------------- Prep + Software-Pipelined XMX GEMV path for M >= 5 ----------------
    const int rows = q4_rows(M);
    char* const base = static_cast<char*>(scratch);
    half* const xh = reinterpret_cast<half*>(base);
    const size_t x_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(half) + 63) / 64 * 64;
    float* const xs = reinterpret_cast<float*>(base + x_bytes);

    switch (group_size) {
        case 32: prep_q4_t<32>(q, x, xh, xs, M, K); break;
        case 64: prep_q4_t<64>(q, x, xh, xs, M, K); break;
        default: prep_q4_t<128>(q, x, xh, xs, M, K); break;
    }

    const int64_t slots = static_cast<int64_t>(cu) * (rows == 32 ? 4 : 8);
    const KPlan pl = plan_k_split(n_tiles, panels, slots);

    Args a{codes, scales, biases, xh, xs, out, M, N, K};
    const bool affine = biases != nullptr;
    switch (group_size) {
        case 32: dispatch_aff<32>(q, a, rows, pl, affine); break;
        case 64: dispatch_aff<64>(q, a, rows, pl, affine); break;
        default: dispatch_aff<128>(q, a, rows, pl, affine); break;
    }
}

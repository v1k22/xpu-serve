// Single-part Q4 XMX GEMV (gemv_quant_xmx when count == 1, non-GLU) in its own SYCL translation unit.
// Isolated from Q8 and fused GLU (sycl::exp / sycl::tanh) so IGC compiles the 128-GRF loops cleanly
// without cross-module register pressure contamination.
//
// - M <= 4 (f32 x, f32 y, no AWQ input scales, 16B-aligned x):
//   Fused single-kernel XMX GEMV (zero prep launch, zero scratch, 1-panel-ahead pipelining, per-block
//   f32->f16 into short4_v, true zero-SLM NT=4 for slices==1, NT=2 WG grouping for slices<=4).
// - M >= 5 (or f16 x / f16 y / AWQ input scales):
//   4-SG/WG panel-major PrepQ4 + 1-panel-ahead software-pipelined Q4Verify with paired 2D block loads,
//   scalar uniform group-sum reads, wave-aware contiguous K-split, true zero-SLM NT=4, and NT=2 WG grouping.

#include "backend/sycl/gemm/sycl_xmx_gemv_kernel.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xs::sycl_be::xmx {

namespace {

constexpr int kQ4MaxSlices = 16;

inline int q4_verify_rows(int64_t m) {
    return m <= 8 ? 8 : m <= 16 ? 16 : 32;
}

// Nibbles q and q + 4 of a code dword -> packed FP16 pair (64 + lo, 64 + hi). q is a compile-time constant.
[[maybe_unused]] inline int q4_nib2(uint32_t w, int q) {
    const uint32_t s = q == 0 ? (w << 4) : (w >> (4 * q - 4));
    return static_cast<int>((s & 0x00F000F0u) | 0x54005400u);
}

struct Q4KPlan {
    int slices;
    int per;
};

// Wave-aware contiguous K-split: minimize waves * (panels per sub-group + reduction overhead).
inline Q4KPlan plan_q4_k_split(int64_t n_tiles, int panels, int64_t slots) {
    Q4KPlan best{1, panels};
    double best_cost = 1e30;
    const int smax = std::min(kQ4MaxSlices, panels);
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

template <typename Y, bool ADD>
inline void store_val(Y* y, size_t at, float v) {
    if constexpr (std::is_same_v<Y, half>) {
        y[at] = static_cast<half>(v);
    } else if constexpr (ADD) {
        y[at] += v;
    } else {
        y[at] = v;
    }
}

// =============================================================================================
// Fused small-M kernel (M <= 4, f32 x, f32 y, no AWQ): 8x4 DPAS, zero prep, zero scratch.
// =============================================================================================
template <int G, bool AFFINE, int MR>
struct FusedSmallOps {
    static constexpr int kGroups = kQ4Panel / G;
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
                                            static_cast<size_t>(p) * kQ4Panel + static_cast<size_t>(blk) * kBlk;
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
                            b[i] = q4_nib2(cw[4 * blk + (i >> 1)], 2 * (i & 1) + t);
                        } else {
                            b[i] = q4_nib2(cw[8 * blk + i], t);
                        }
                    }
                    dot = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot, a[t], b);
                    sx = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(sx, a[t], ones);
                }
            }
            const float sc = static_cast<float>(sv.value[g]);
            float corr = 0.0f;
            if constexpr (AFFINE) corr = sycl::fma(-64.0f, sc, static_cast<float>(bv.value[g]));
            #pragma unroll
            for (int r = 0; r < MR; ++r) {
                if constexpr (AFFINE) {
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

        sycl::vec<uint32_t, 16> cw = load_q4_codes(rc + static_cast<size_t>(p0) * (kQ4Panel / 2));
        Q4Meta<G> sv = load_q4_meta<G>(rs + static_cast<size_t>(p0) * kGroups);
        Q4Meta<G> bv = sv;
        if constexpr (AFFINE) bv = load_q4_meta<G>(rb + static_cast<size_t>(p0) * kGroups);

        #pragma unroll 1
        for (int p = p0; p + 1 < p1; ++p) {
            const size_t pn = static_cast<size_t>(p + 1);
            const sycl::vec<uint32_t, 16> cwn = load_q4_codes(rc + pn * (kQ4Panel / 2));
            const Q4Meta<G> svn = load_q4_meta<G>(rs + pn * kGroups);
            Q4Meta<G> bvn = svn;
            if constexpr (AFFINE) bvn = load_q4_meta<G>(rb + pn * kGroups);

            compute_panel(acc, cw, sv, bv, ones, xl, k, p);

            cw = cwn;
            sv = svn;
            bv = bvn;
        }
        compute_panel(acc, cw, sv, bv, ones, xl, k, p1 - 1);
        return acc;
    }
};

template <int G, bool AFFINE, int MR, int NT, bool ADD>
struct FusedSmallMNoSLM {
    const float* x;
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    float* y;
    int n, k, n_tiles;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tile_in_wg = static_cast<int>(sg.get_group_linear_id());
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        if (tile >= n_tiles) return;

        const int feature = tile * kSubGroup + lane;
        const int panels = k / kQ4Panel;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;
        const int xoff = G == 32 ? (8 * (lane >> 2) + 2 * ((lane >> 1) & 1) + 4 * (lane & 1)) : 4 * lane;

        const float4_v acc = FusedSmallOps<G, AFFINE, MR>::run_slice(x + xoff, rc, rs, rb, k, 0, panels);

        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            store_val<float, ADD>(y, static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                  acc[r]);
        }
    }
};

template <int G, bool AFFINE, int MR, int NT, bool ADD>
struct FusedSmallMSLM {
    const float* x;
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    float* y;
    sycl::local_accessor<float, 1> slm;
    int n, k, per, slices;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int tile_in_wg = NT == 1 ? 0 : (sg_id / slices);
        const int sid = NT == 1 ? sg_id : (sg_id - tile_in_wg * slices);
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        const int feature = tile * kSubGroup + lane;
        const int panels = k / kQ4Panel;
        const int p0 = sid * per;
        const int p1 = std::min(p0 + per, panels);

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;
        const int xoff = G == 32 ? (8 * (lane >> 2) + 2 * ((lane >> 1) & 1) + 4 * (lane & 1)) : 4 * lane;

        const float4_v acc = FusedSmallOps<G, AFFINE, MR>::run_slice(x + xoff, rc, rs, rb, k, p0, p1);

        constexpr int kStride = MR * kSubGroup;
        const int slm_tile_base = tile_in_wg * (slices * kStride);
        #pragma unroll
        for (int r = 0; r < MR; ++r) slm[slm_tile_base + sid * kStride + r * kSubGroup + lane] = acc[r];
        sycl::group_barrier(it.get_group());

        for (int row = sid; row < MR; row += slices) {
            const int base = slm_tile_base + row * kSubGroup + lane;
            float v0 = 0.0f, v1 = 0.0f;
            int s = 0;
            for (; s + 1 < slices; s += 2) {
                v0 += slm[base + s * kStride];
                v1 += slm[base + (s + 1) * kStride];
            }
            if (s < slices) v0 += slm[base + s * kStride];
            store_val<float, ADD>(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                  v0 + v1);
        }
    }
};

template <int G, bool AFFINE, int MR, bool ADD>
void launch_small(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales, const half* biases,
                  float* out, int N, int K, const Q4KPlan& pl) {
    const int n_tiles = N / kSubGroup;
    const int s = pl.slices;
    if (s == 1) {
        constexpr int NT = 4;
        const size_t wgs = static_cast<size_t>((n_tiles + NT - 1) / NT);
        const size_t local = static_cast<size_t>(NT) * kSubGroup;
        q.parallel_for(sycl::nd_range<1>(wgs * local, local),
                       FusedSmallMNoSLM<G, AFFINE, MR, NT, ADD>{x, codes, scales, biases, out, N, K, n_tiles});
        return;
    }
    if ((n_tiles & 1) == 0 && s <= 4 && n_tiles >= 320) {
        constexpr int NT = 2;
        const size_t wgs = static_cast<size_t>(n_tiles / NT);
        const size_t slm_elems = static_cast<size_t>(NT) * static_cast<size_t>(s) * MR * kSubGroup;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(NT) * static_cast<size_t>(s) * kSubGroup;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           FusedSmallMSLM<G, AFFINE, MR, NT, ADD>{x, codes, scales, biases, out, slm, N, K, pl.per, s});
        });
    } else {
        constexpr int NT = 1;
        const size_t wgs = static_cast<size_t>(n_tiles);
        const size_t slm_elems = static_cast<size_t>(s) * MR * kSubGroup;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(s) * kSubGroup;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           FusedSmallMSLM<G, AFFINE, MR, NT, ADD>{x, codes, scales, biases, out, slm, N, K, pl.per, s});
        });
    }
}

template <int G, bool AFFINE, bool ADD>
void dispatch_small_m(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales, const half* biases,
                      float* out, int M, int N, int K, const Q4KPlan& pl) {
    switch (M) {
        case 1: return launch_small<G, AFFINE, 1, ADD>(q, x, codes, scales, biases, out, N, K, pl);
        case 2: return launch_small<G, AFFINE, 2, ADD>(q, x, codes, scales, biases, out, N, K, pl);
        case 3: return launch_small<G, AFFINE, 3, ADD>(q, x, codes, scales, biases, out, N, K, pl);
        default: return launch_small<G, AFFINE, 4, ADD>(q, x, codes, scales, biases, out, N, K, pl);
    }
}

template <int G>
void dispatch_small(sycl::queue& q, const float* x, const uint8_t* codes, const half* scales, const half* biases,
                    float* out, int M, int N, int K, const Q4KPlan& pl, bool affine, bool add) {
    if (affine) {
        if (add)
            dispatch_small_m<G, true, true>(q, x, codes, scales, biases, out, M, N, K, pl);
        else
            dispatch_small_m<G, true, false>(q, x, codes, scales, biases, out, M, N, K, pl);
    } else {
        if (add)
            dispatch_small_m<G, false, true>(q, x, codes, scales, biases, out, M, N, K, pl);
        else
            dispatch_small_m<G, false, false>(q, x, codes, scales, biases, out, M, N, K, pl);
    }
}

// =============================================================================================
// Large-M path (M >= 5, or f16 x / f16 y / AWQ): 4-SG/WG PrepQ4 + software-pipelined XMX GEMV.
// =============================================================================================
template <typename X, int G>
struct PrepQ4Single {
    const X* x;
    const float* in_scales;
    half* xh;
    float* xs;
    int m;
    int k;
    int panels;
    int rows;

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        constexpr int kGroups = kQ4Panel / G;
        constexpr int kGroupRuns = G / kTk;

        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(it.get_group(0)) * static_cast<int>(sg.get_group_linear_range()) +
                          static_cast<int>(sg.get_group_linear_id());
        const int total_sgs = m * panels;
        if (sg_id >= total_sgs) return;

        const int row = sg_id / panels;
        const int panel = sg_id - row * panels;
        const int first = panel * kQ4Panel;
        const int src_lane = perm_column(Perm::Q4, lane);

        const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(k) + static_cast<size_t>(first);
        const size_t dst_base =
            (static_cast<size_t>(panel) * static_cast<size_t>(m) + static_cast<size_t>(row)) * kQ4Panel;
        const auto zero = static_cast<uint16_t>(static_cast<int64_t>(k) >> 40);

        #pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < kGroupRuns; ++j) {
                const int run = g * kGroupRuns + j;
                const int col_in_panel = run * kTk + src_lane;
                float v = static_cast<float>(x[src_base + static_cast<size_t>(col_in_panel)]);
                if (in_scales != nullptr) v *= in_scales[static_cast<size_t>(first + col_in_panel)];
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

template <typename X, int G>
void prep_q4_single_t(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int m, int k) {
    constexpr size_t kSGsPerWG = 4;
    const int panels = k / kQ4Panel;
    const int rows = q4_verify_rows(m);
    const size_t total_sgs = static_cast<size_t>(m) * static_cast<size_t>(panels);
    const size_t wgs = (total_sgs + kSGsPerWG - 1) / kSGsPerWG;
    const size_t local = kSGsPerWG * kSubGroup;
    q.parallel_for(sycl::nd_range<1>(wgs * local, local),
                   PrepQ4Single<X, G>{x, in_scales, xh, xs, m, k, panels, rows});
}

template <int G, bool AFFINE, int ROWS>
struct Q4VerifyOps {
    static constexpr int kCr = 8;
    static constexpr int kChains = ROWS / kCr;
    static constexpr int kGroups = kQ4Panel / G;
    static constexpr int kGroupRuns = G / kTk;
    static constexpr int kXWidth = kQ4Panel * 2 - 1;
    using AccVec = float8_v;

    static inline short8_v lo_a8(ushort16_v v) {
        const ushort8_v part = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
        return __builtin_bit_cast(short8_v, part);
    }

    static inline short8_v hi_a8(ushort16_v v) {
        const ushort8_v part = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
        return __builtin_bit_cast(short8_v, part);
    }

    static inline void compute_panel_paired(AccVec (&acc)[kChains], const sycl::vec<uint32_t, 16>& packed,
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

    static inline void compute_panel(AccVec (&acc)[kChains], const sycl::vec<uint32_t, 16>& packed,
                                     const Q4Meta<G>& sv, const Q4Meta<G>& bv, long x_base, int x_height,
                                     const float* panel_sums) {
        #pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            AccVec dot[kChains] = {};
            #pragma unroll
            for (int j = 0; j < kGroupRuns; ++j) {
                const int run = g * kGroupRuns + j;
                const int col = run * kTk;
                const int8_v b = widen_q4_64(packed, run);
                if constexpr (ROWS == 8) {
                    const ushort8_v av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], __builtin_bit_cast(short8_v, av), b);
                } else if constexpr (ROWS == 16) {
                    const ushort16_v av = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], lo_a8(av), b);
                    dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], hi_a8(av), b);
                } else {
                    const ushort16_v av0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                    dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], lo_a8(av0), b);
                    dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], hi_a8(av0), b);
                    const ushort16_v av1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                        x_base, kXWidth, x_height, kXWidth, int2_v{col, 16});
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

    static inline void run_slice_pipelined(AccVec (&acc)[kChains], const uint8_t* rc, const half* rs, const half* rb,
                                           const half* xh, const float* xs_base, int m, int p0, int p1) {
        const int x_height = m - 1;
        const size_t x_panel_size = static_cast<size_t>(m) * kQ4Panel;

        sycl::vec<uint32_t, 16> cw = load_q4_codes(rc + static_cast<size_t>(p0) * (kQ4Panel / 2));
        Q4Meta<G> sv = load_q4_meta<G>(rs + static_cast<size_t>(p0) * kGroups);
        Q4Meta<G> bv = sv;
        if constexpr (AFFINE) bv = load_q4_meta<G>(rb + static_cast<size_t>(p0) * kGroups);

        #pragma unroll 1
        for (int p = p0; p + 1 < p1; ++p) {
            const size_t pn = static_cast<size_t>(p + 1);
            const sycl::vec<uint32_t, 16> cwn = load_q4_codes(rc + pn * (kQ4Panel / 2));
            const Q4Meta<G> svn = load_q4_meta<G>(rs + pn * kGroups);
            Q4Meta<G> bvn = svn;
            if constexpr (AFFINE) bvn = load_q4_meta<G>(rb + pn * kGroups);

            const auto x_base = reinterpret_cast<long>(xh + static_cast<size_t>(p) * x_panel_size);
            const float* const panel_sums = xs_base + static_cast<size_t>(p) * kGroups * ROWS;
            compute_panel_paired(acc, cw, sv, bv, x_base, x_height, panel_sums);

            cw = cwn;
            sv = svn;
            bv = bvn;
        }
        {
            const int p = p1 - 1;
            const auto x_base = reinterpret_cast<long>(xh + static_cast<size_t>(p) * x_panel_size);
            const float* const panel_sums = xs_base + static_cast<size_t>(p) * kGroups * ROWS;
            compute_panel_paired(acc, cw, sv, bv, x_base, x_height, panel_sums);
        }
    }

    static inline void run_slice_lean(AccVec (&acc)[kChains], const uint8_t* rc, const half* rs, const half* rb,
                                      const half* xh, const float* xs_base, int m, int p0, int p1) {
        const int x_height = m - 1;
        const size_t x_panel_size = static_cast<size_t>(m) * kQ4Panel;

        #pragma unroll 1
        for (int p = p0; p < p1; ++p) {
            const size_t ps = static_cast<size_t>(p);
            const sycl::vec<uint32_t, 16> cw = load_q4_codes(rc + ps * (kQ4Panel / 2));
            const Q4Meta<G> sv = load_q4_meta<G>(rs + ps * kGroups);
            Q4Meta<G> bv = sv;
            if constexpr (AFFINE) bv = load_q4_meta<G>(rb + ps * kGroups);

            const auto x_base = reinterpret_cast<long>(xh + ps * x_panel_size);
            const float* const panel_sums = xs_base + ps * kGroups * ROWS;
            compute_panel(acc, cw, sv, bv, x_base, x_height, panel_sums);
        }
    }
};

template <typename Y, bool ADD, int G, bool AFFINE, int ROWS, int GRF, int NT>
struct Q4VerifyNoSLM {
    using Ops = Q4VerifyOps<G, AFFINE, ROWS>;

    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs_base;
    Y* y;
    int m, n, k, n_tiles;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tile_in_wg = static_cast<int>(sg.get_group_linear_id());
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        if (tile >= n_tiles) return;

        const int feature = tile * kSubGroup + lane;
        const int panels = k / kQ4Panel;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        typename Ops::AccVec acc[Ops::kChains] = {};
        Ops::run_slice_pipelined(acc, rc, rs, rb, xh, xs_base, m, 0, panels);

        #pragma unroll
        for (int t = 0; t < Ops::kChains; ++t) {
            #pragma unroll
            for (int r = 0; r < Ops::kCr; ++r) {
                const int row = t * Ops::kCr + r;
                if (row < m) {
                    store_val<Y, ADD>(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                      acc[t][r]);
                }
            }
        }
    }
};

template <typename Y, bool ADD, int G, bool AFFINE, int ROWS, int GRF, int NT>
struct Q4VerifySLM {
    using Ops = Q4VerifyOps<G, AFFINE, ROWS>;

    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs_base;
    Y* y;
    sycl::local_accessor<float, 1> slm;
    int m, n, k, per, slices;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int tile_in_wg = NT == 1 ? 0 : (sg_id / slices);
        const int sid = NT == 1 ? sg_id : (sg_id - tile_in_wg * slices);
        const int tile = static_cast<int>(it.get_group(0)) * NT + tile_in_wg;
        const int feature = tile * kSubGroup + lane;
        const int panels = k / kQ4Panel;
        const int p0 = sid * per;
        const int p1 = std::min(p0 + per, panels);

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        typename Ops::AccVec acc[Ops::kChains] = {};
        Ops::run_slice_lean(acc, rc, rs, rb, xh, xs_base, m, p0, p1);

        constexpr int kStride = ROWS * kSubGroup;
        const int slm_tile_base = tile_in_wg * (slices * kStride);
        #pragma unroll
        for (int t = 0; t < Ops::kChains; ++t) {
            #pragma unroll
            for (int r = 0; r < Ops::kCr; ++r) {
                const int row = t * Ops::kCr + r;
                if (row < m) slm[slm_tile_base + sid * kStride + row * kSubGroup + lane] = acc[t][r];
            }
        }
        sycl::group_barrier(it.get_group());

        for (int row = sid; row < m; row += slices) {
            const float v = q4_reduce_slices_4way(slm, slm_tile_base + row * kSubGroup + lane, kStride, slices);
            store_val<Y, ADD>(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature), v);
        }
    }
};

template <typename Y>
struct VerifyArgs {
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const half* xh;
    const float* xs;
    Y* y;
    int m, n, k;
};

template <typename Y, bool ADD, int G, bool AFFINE, int ROWS, int GRF>
void launch_verify(sycl::queue& q, const VerifyArgs<Y>& a, const Q4KPlan& pl) {
    const int n_tiles = a.n / kSubGroup;
    const int s = pl.slices;
    if (s == 1) {
        constexpr int NT = 4;
        const size_t wgs = static_cast<size_t>((n_tiles + NT - 1) / NT);
        const size_t local = static_cast<size_t>(NT) * kSubGroup;
        q.parallel_for(sycl::nd_range<1>(wgs * local, local),
                       Q4VerifyNoSLM<Y, ADD, G, AFFINE, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y,
                                                                       a.m, a.n, a.k, n_tiles});
        return;
    }
    if ((n_tiles & 1) == 0 && s <= 4 && n_tiles >= 320) {
        constexpr int NT = 2;
        const size_t wgs = static_cast<size_t>(n_tiles / NT);
        const size_t slm_elems = static_cast<size_t>(NT) * static_cast<size_t>(s) * ROWS * kSubGroup;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(NT) * static_cast<size_t>(s) * kSubGroup;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           Q4VerifySLM<Y, ADD, G, AFFINE, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y,
                                                                         slm, a.m, a.n, a.k, pl.per, s});
        });
    } else {
        constexpr int NT = 1;
        const size_t wgs = static_cast<size_t>(n_tiles);
        const size_t slm_elems = static_cast<size_t>(s) * ROWS * kSubGroup;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const size_t local = static_cast<size_t>(s) * kSubGroup;
            h.parallel_for(sycl::nd_range<1>(wgs * local, local),
                           Q4VerifySLM<Y, ADD, G, AFFINE, ROWS, GRF, NT>{a.codes, a.scales, a.biases, a.xh, a.xs, a.y,
                                                                         slm, a.m, a.n, a.k, pl.per, s});
        });
    }
}

template <typename Y, bool ADD, int G, bool AFFINE>
void dispatch_rows(sycl::queue& q, const VerifyArgs<Y>& a, int rows, const Q4KPlan& pl) {
    switch (rows) {
        case 8: return launch_verify<Y, ADD, G, AFFINE, 8, 128>(q, a, pl);
        case 16: return launch_verify<Y, ADD, G, AFFINE, 16, 128>(q, a, pl);
        default: return launch_verify<Y, ADD, G, AFFINE, 32, 256>(q, a, pl);
    }
}

template <typename Y, int G>
void dispatch_verify_g(sycl::queue& q, const VerifyArgs<Y>& a, int rows, const Q4KPlan& pl, bool affine, bool add) {
    if constexpr (std::is_same_v<Y, half>) {
        (void)add;
        if (affine)
            dispatch_rows<half, false, G, true>(q, a, rows, pl);
        else
            dispatch_rows<half, false, G, false>(q, a, rows, pl);
    } else {
        if (affine) {
            if (add)
                dispatch_rows<float, true, G, true>(q, a, rows, pl);
            else
                dispatch_rows<float, false, G, true>(q, a, rows, pl);
        } else {
            if (add)
                dispatch_rows<float, true, G, false>(q, a, rows, pl);
            else
                dispatch_rows<float, false, G, false>(q, a, rows, pl);
        }
    }
}

}  // namespace

template <typename X, typename Y>
void launch_q4_single(sycl::queue& q, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                      int64_t compute_units, void* scratch, bool add) {
    const int M = static_cast<int>(m);
    const int N = static_cast<int>(n);
    const int K = static_cast<int>(k);
    const int group = static_cast<int>(w.group);
    const bool affine = quant_code(w) == QuantCode::Q4;
    const int64_t n_tiles = N / kSubGroup;
    const int panels = K / kQ4Panel;

    if constexpr (std::is_same_v<X, float> && std::is_same_v<Y, float>) {
        if (M <= 4 && w.input_scales == nullptr && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
            const int64_t slots = compute_units * 8;
            const Q4KPlan pl = plan_q4_k_split(n_tiles, panels, slots);
            switch (group) {
                case 32: dispatch_small<32>(q, x, w.codes, w.scales, w.biases, y, M, N, K, pl, affine, add); return;
                case 64: dispatch_small<64>(q, x, w.codes, w.scales, w.biases, y, M, N, K, pl, affine, add); return;
                default: dispatch_small<128>(q, x, w.codes, w.scales, w.biases, y, M, N, K, pl, affine, add); return;
            }
        }
    }

    const int rows = q4_verify_rows(M);
    auto* const base = static_cast<char*>(scratch);
    auto* const xh = reinterpret_cast<half*>(base);
    auto* const xs = reinterpret_cast<float*>(base + xmx_x_bytes(m, k));

    switch (group) {
        case 32: prep_q4_single_t<X, 32>(q, x, w.input_scales, xh, xs, M, K); break;
        case 64: prep_q4_single_t<X, 64>(q, x, w.input_scales, xh, xs, M, K); break;
        default: prep_q4_single_t<X, 128>(q, x, w.input_scales, xh, xs, M, K); break;
    }

    const int64_t slots = compute_units * (rows == 32 ? 4 : 8);
    const Q4KPlan pl = plan_q4_k_split(n_tiles, panels, slots);
    const VerifyArgs<Y> a{w.codes, w.scales, w.biases, xh, xs, y, M, N, K};
    switch (group) {
        case 32: dispatch_verify_g<Y, 32>(q, a, rows, pl, affine, add); break;
        case 64: dispatch_verify_g<Y, 64>(q, a, rows, pl, affine, add); break;
        default: dispatch_verify_g<Y, 128>(q, a, rows, pl, affine, add); break;
    }
}

template void launch_q4_single<float, float>(sycl::queue&, const float*, const QuantWeight&, float*, int64_t, int64_t,
                                             int64_t, int64_t, void*, bool);
template void launch_q4_single<half, float>(sycl::queue&, const half*, const QuantWeight&, float*, int64_t, int64_t,
                                            int64_t, int64_t, void*, bool);
template void launch_q4_single<float, half>(sycl::queue&, const float*, const QuantWeight&, half*, int64_t, int64_t,
                                            int64_t, int64_t, void*, bool);
template void launch_q4_single<half, half>(sycl::queue&, const half*, const QuantWeight&, half*, int64_t, int64_t,
                                           int64_t, int64_t, void*, bool);

}  // namespace xs::sycl_be::xmx

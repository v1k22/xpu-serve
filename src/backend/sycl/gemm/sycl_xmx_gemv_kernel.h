// Adapted from Xenithium src/kernels/gemm/w4a16_gemm.cpp (launch, launch_glu, c16_groups, launch_c16, launch_glu16,
// w4a16_ksplit_for), src/kernels/gemm/w4a16_c32.hpp (groups, launch_glu) and src/kernels/gemm/mlp.cpp (swiglu)
// (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0
// (third_party/xenithium/LICENSE). Changes: our pack's q4 (affine or symmetric) and q8 weights with a scale (and a
// bias) per group of 32, 64 or 128 read in their stored row-major layout, each lane its own output feature's codes
// (128 bytes a step) widened to the f16 B operand 1 + q / 1024 (q8: the code), the group's scale and bias applied to
// its sums with each row's sum of x over the group, in place of their 1 KB W4 tiles, bf16 q - 8 and a scale per 128;
// f16 DPAS and x in f16 from one small launch before (theirs: bf16 activations from the norm); SIMT on IGC's builtins
// in place of ESIMD; their structure kept: one launch at every row count, each widened B shared by up to four 8-row
// DPAS chains (their C16 / C32: 8, 16 or 32 rows, x by one 2D block load of the rows a chain set takes), the slices of
// K summed in local memory in slice order, the split of K chosen by the device's threads (at 256 registers by our
// GEMV's earlier rule instead), and the gate | up launch whose work-group holds the gate's and the up's slices of the
// same features with act(gate) * up in its epilogue (theirs: [gate | up] packed as one matrix and silu from a table,
// for an ESIMD exp; ours sycl::exp as act_mul).
//
// The matrix-engine GEMV's kernel (sycl_xmx_gemv.cpp describes it) and its launch, shared by the files that
// instantiate it (launch_narrow, launch_chains, launch_wide, launch_q4_single below). Included by .cpp files only.

#pragma once

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"

namespace xs::sycl_be::xmx {

constexpr int kTm = 8;           // rows of x per DPAS
constexpr int kTk = 16;          // K per DPAS
constexpr int kXmxStep = 256;    // columns per step
// The split of K: the fewest slices that give a launch this many sub-groups per compute unit (Xenithium's rule: the
// fewest parts of K that give 1,024 threads), and slices of at most kXmxSliceSteps steps. On the Arc Pro B60 (160
// units) a 2048 x 2048 weight takes 8 slices of a step (1,024 sub-groups: 15 us at 2 to 8 rows, 17 at 2 slices),
// 8192 x 2048 and 9216 x 2560 one (37 and 48 us, 43 and 56 at 8 slices), 17408 x 5120 at g32 two (158 us, 187 at
// one slice of 20 steps).
constexpr int64_t kXmxSubGroupsPerUnit = 4;
constexpr int64_t kXmxSliceSteps = 10;

// 8-row tiles of x a launch computes: 1, 2 or 4 (8, 16 or 32 rows); the sums' row pitch is 8 times that.
inline int xmx_tiles(int64_t m) {
    return m <= kTm ? 1 : m <= 2 * kTm ? 2 : 4;
}

// The order of x's columns within each run of 16 in the A operand. The kernel widens a dword of codes into DPAS B
// words by masks and shifts that pair columns 4 apart (q4: (0, 4), (1, 5), ... from bytes 0 and 2) or 2 apart (q8),
// fewer operations than pairing adjacent columns, so the A operand's columns, lane l of a run, are x's columns
// perm_column(l) (a DPAS sums over K in any order both operands agree on). The GGUF block kernels read x in order.
enum class Perm : uint8_t { None, Q4, Q8 };
inline int perm_column(Perm p, int l) {
    switch (p) {
        case Perm::Q4: return (l & 8) | ((l & 1) << 2) | ((l >> 1) & 3);  // 0 4 1 5 2 6 3 7 8 12 9 13 ...
        case Perm::Q8: return (l & 12) | ((l & 1) << 1) | ((l >> 1) & 1);  // 0 2 1 3 4 6 5 7 ...
        default: return l;
    }
}

// Two q8 codes (bits 0-7 and 16-23 of `spread`) as a B operand word: a code plus 128 under the exponent of 1024 is the
// f16 1152 + code, so one packed subtract makes the pair, exact.
inline int q8_pair(uint32_t spread) {
    constexpr auto kBias = static_cast<_Float16>(1024 + 128);
    return __builtin_bit_cast(int, __builtin_bit_cast(h2_v, spread ^ 0x64806480u) - h2_v{kBias, kBias});
}

// The weights of one launch, each one's x (f16 [M, K]) and group sums, its output and where its work-groups start. A
// GLU launch has two, gate and up, over the same features: each work-group holds both's slices.
struct Parts {
    QuantWeight w[kQuantGemvParts];
    void* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    const half* xh[kQuantGemvParts];
    const float* xs[kQuantGemvParts];
    int64_t wg_begin[kQuantGemvParts + 1];
    int count = 0;
};

// What the epilogue writes: y = sum (f32 or f16), y += sum (f32), or a GLU's act(gate) * up.
struct Out {
    bool half_y = false;
    bool add = false;
    int glu = -1;  // the UnaryOp of a GLU launch, or -1
};

inline float glu_act(int op, float g) {
    switch (static_cast<UnaryOp>(op)) {
        case UnaryOp::Silu: return apply_unary<UnaryOp::Silu>(g, 0.0f, 0.0f);
        case UnaryOp::GeluTanh: return apply_unary<UnaryOp::GeluTanh>(g, 0.0f, 0.0f);
        default: return apply_unary<UnaryOp::Sigmoid>(g, 0.0f, 0.0f);
    }
}

template <int G, QuantCode QC, int MT, int GRF>
struct Kernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    static constexpr int kRows = MT * kTm;                 // the sums' row pitch
    static constexpr int kPerGroup = G / kTk;              // DPAS per group and chain
    static constexpr int kScaleWords = kXmxStep / G / 2;   // a step's scales (or biases) in pairs
    static constexpr int kCodeLines = Q4 ? 2 : 4;          // a step's codes in cache lines
    using ScaleVec = sycl::vec<uint32_t, kScaleWords>;
    using GroupSums = sycl::vec<float, kTm>;

    Parts parts;
    sycl::local_accessor<float, 1> slm;  // every sub-group's sums: [sub-group][kRows rows][16 lanes]
    int64_t m, k, k_slice;
    int slices;  // sub-groups splitting K, per weight of a work-group
    Out out;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<GRF>};
    }

    static float scale_at(const ScaleVec& v, int g) {
        return static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(v[g / 2] >> (16 * (g & 1)))));
    }

    static short8_v a_tile(const ushort8_v& a) { return __builtin_bit_cast(short8_v, a); }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sgs = static_cast<int>(sg.get_group_linear_range());
        const bool glu = out.glu >= 0;
        const int half_of = glu ? sgid / slices : 0;  // a GLU work-group: the gate's slices, then the up's
        const int slice = sgid - half_of * slices;
        const auto wg = static_cast<int64_t>(it.get_group(0));
        // this sub-group's weight (uniform), selected without indexing the argument arrays
        QuantWeight w = parts.w[0];
        const half* xh = parts.xh[0];
        const float* xs = parts.xs[0];
        void* y = parts.y[0];
        int64_t n = parts.n[0];
        int64_t begin = 0;
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (j < parts.count && (glu ? half_of == j : wg >= parts.wg_begin[j])) {
                w = parts.w[j];
                xh = parts.xh[j];
                xs = parts.xs[j];
                if (!glu) {
                    y = parts.y[j];
                    n = parts.n[j];
                    begin = parts.wg_begin[j];
                }
            }
        }
        const int64_t feature0 = (wg - begin) * kSubGroup;
        const int64_t row = feature0 + lane;  // this lane's output feature
        const int64_t k_lo = std::min(k, slice * k_slice);
        const int64_t k_hi = std::min(k, k_lo + k_slice);
        const uint8_t* codes = w.codes + row * (Q4 ? k / 2 : k);
        const half* scales = w.scales + row * (k / G);
        const half* biases = BIAS ? w.biases + row * (k / G) : scales;  // only affine codes have them
        const int x_width = static_cast<int>(k * 2) - 1;  // x as an [M, K] f16 surface
        const int x_height = static_cast<int>(m) - 1;
        const auto x_base = reinterpret_cast<long>(xh);
        float8_v acc[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        for (int64_t kk = k_lo; kk < k_hi; kk += kXmxStep) {
            sycl::vec<uint32_t, 16> c[kCodeLines];  // the step's 256 codes (q4: even column in the low nibble)
            #pragma unroll
            for (int i = 0; i < kCodeLines; ++i) {
                c[i] = *reinterpret_cast<const sycl::vec<uint32_t, 16>*>(codes + (Q4 ? kk / 2 : kk) + 64 * i);
            }
            const ScaleVec s = *reinterpret_cast<const ScaleVec*>(scales + kk / G);
            ScaleVec b;
            if constexpr (BIAS) b = *reinterpret_cast<const ScaleVec*>(biases + kk / G);
            #pragma unroll
            for (int g = 0; g < kXmxStep / G; ++g) {
                float8_v dot[MT];
                #pragma unroll
                for (int t = 0; t < MT; ++t) dot[t] = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < kPerGroup; ++sl) {
                    const int ks = g * kPerGroup + sl;  // 16 columns: code dwords 2 ks, 2 ks + 1
                    const int col = static_cast<int>(kk) + ks * kTk;
                    int8_v bq;  // K pairs in perm_column's order
                    if constexpr (Q4) {
                        // 8 columns a dword, even column in a byte's low nibble: the nibbles at bits 4 j and
                        // 16 + 4 j are columns j and 4 + j (j < 4), under the exponent of 1 as 1 + q / 1024
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            const uint32_t word = c[ks / 8][(2 * ks + d) % 16];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                bq[4 * d + j] = static_cast<int>(((word >> (4 * j)) & 0x000F000Fu) | 0x3C003C00u);
                        }
                    } else {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const uint32_t word = c[ks / 4][(4 * ks + d) % 16];
                            bq[2 * d] = q8_pair(word & 0x00FF00FFu);
                            bq[2 * d + 1] = q8_pair((word >> 8) & 0x00FF00FFu);
                        }
                    }
                    // x: one 2D block load of 8, 16 or 32 rows, an A operand per 8 (rows past M read as zero)
                    if constexpr (MT == 1) {
                        const ushort8_v a = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                            x_base, x_width, x_height, x_width, int2_v{col, 0});
                        dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], a_tile(a), bq);
                    } else if constexpr (MT == 2) {
                        const ushort16_v a2 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                            x_base, x_width, x_height, x_width, int2_v{col, 0});
                        #pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            ushort8_v a;
                            #pragma unroll
                            for (int r = 0; r < kTm; ++r) a[r] = a2[kTm * t + r];
                            dot[t] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[t], a_tile(a), bq);
                        }
                    } else {
                        const ushort32_v a4 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
                            x_base, x_width, x_height, x_width, int2_v{col, 0});
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            ushort8_v a;
                            #pragma unroll
                            for (int r = 0; r < kTm; ++r) a[r] = a4[kTm * t + r];
                            dot[t] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[t], a_tile(a), bq);
                        }
                    }
                }
                if constexpr (Q4) {
                    const float sc = scale_at(s, g) * 1024.0f;
                    const float bc = (BIAS ? scale_at(b, g) : -8.0f * scale_at(s, g)) - sc;
                    const float* sums = xs + (kk / G + g) * kRows;
                    #pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        const GroupSums xsum = *reinterpret_cast<const GroupSums*>(sums + t * kTm);
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r)
                            acc[t][r] = sycl::fma(sc, dot[t][r], sycl::fma(bc, xsum[r], acc[t][r]));
                    }
                } else {
                    const float sc = scale_at(s, g);
                    #pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r) acc[t][r] = sycl::fma(sc, dot[t][r], acc[t][r]);
                    }
                }
            }
        }
        // The slices add up in local memory in slice order, the sub-groups finishing rows in turn; element r of
        // acc[t] at lane l is row 8 t + r of feature `row`.
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            #pragma unroll
            for (int r = 0; r < kTm; ++r) slm[((sgid * kRows) + t * kTm + r) * kSubGroup + lane] = acc[t][r];
        }
        sycl::group_barrier(it.get_group());
        for (int64_t rr = sgid; rr < m; rr += sgs) {
            float v = 0.0f;
            for (int s2 = 0; s2 < slices; ++s2) v += slm[((s2 * kRows) + rr) * kSubGroup + lane];
            if (glu) {
                float u = 0.0f;
                for (int s2 = 0; s2 < slices; ++s2) u += slm[(((slices + s2) * kRows) + rr) * kSubGroup + lane];
                v = glu_act(out.glu, v) * u;
            }
            const int64_t at = rr * n + feature0 + lane;
            if (out.half_y) {
                static_cast<half*>(y)[at] = static_cast<half>(v);
            } else {
                float* yf = static_cast<float*>(y);
                yf[at] = out.add ? yf[at] + v : v;
            }
        }
    }
};

// The fewest slices of K (powers of two, at most kQuantGemmMaxSlices) that give a launch of `wgs` work-groups of
// `halves` weights a step this many sub-groups (`per_unit` per compute unit), each slice of at least `min_steps` and
// (when `max_steps` > 0) at most `max_steps` steps of 256 columns.
inline int64_t slice_count(int64_t wgs, int64_t halves, int64_t k, int64_t compute_units, int64_t per_unit,
                           int64_t min_steps, int64_t max_steps) {
    const int64_t steps = k / kXmxStep;
    int64_t slices = 1;
    while (slices < kQuantGemmMaxSlices && steps >= 2 * slices * min_steps &&
           (wgs * halves * slices < per_unit * compute_units || (max_steps > 0 && steps > max_steps * slices)))
        slices *= 2;
    return slices;
}

// One launch of Kernel<G, QC, MT, GRF>. At 128 registers K is split by Xenithium's rule (kXmxSubGroupsPerUnit,
// slices of at most kXmxSliceSteps steps); at 256 by the rule the GEMV had before them (32 sub-groups a compute unit,
// slices of at least 4 steps), which measured as fast or faster for the shapes that run there, with four chains (32
// rows) on fewer than 256 work-groups slices of at least 8 steps (2560 x 9216 at 32 rows: 4 slices 85 us, 8 slices 97;
// at K = 4096 that leaves 2 slices, where 4 ran 1.2 times faster on 2048 x 4096 at g128).
template <int G, QuantCode QC, int MT, int GRF>
void launch(sycl::queue& q, Parts parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    using K = Kernel<G, QC, MT, GRF>;
    const bool glu = out.glu >= 0;
    parts.wg_begin[0] = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        const bool own = j < parts.count && (!glu || j == 0);  // a GLU's up shares the gate's work-groups
        parts.wg_begin[j + 1] = parts.wg_begin[j] + (own ? parts.n[j] / kSubGroup : 0);
    }
    const int64_t wgs = parts.wg_begin[parts.count];
    const int64_t halves = glu ? 2 : 1;
    const int64_t least = MT == 4 && wgs * halves < 256 ? 8 : 4;  // steps a slice at 256 registers
    const int64_t slices = GRF == 128
                               ? slice_count(wgs, halves, k, compute_units, kXmxSubGroupsPerUnit, 1, kXmxSliceSteps)
                               : slice_count(wgs, halves, k, compute_units, 32, least, 0);
    const int64_t k_slice = ceil_div(ceil_div(k, slices), kXmxStep) * kXmxStep;
    const int64_t sgs = halves * slices;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(sgs * K::kRows * kSubGroup)), h);
        const auto local = static_cast<size_t>(sgs * kSubGroup);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                          K{parts, slm, m, k, k_slice, static_cast<int>(slices), out});
    });
}

// The launches of MT row tiles at GRF registers for the parts' format and group (Q8: q8 instantiated, Q4: q4; a
// launch the caller sends to a format left out does nothing).
template <int MT, int GRF, bool Q8, bool Q4>
void launch_tiles(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    const auto group = [&]<QuantCode QC>() {
        switch (parts.w[0].group) {
            case 32: return launch<32, QC, MT, GRF>(q, parts, m, k, compute_units, out);
            case 64: return launch<64, QC, MT, GRF>(q, parts, m, k, compute_units, out);
            default: return launch<128, QC, MT, GRF>(q, parts, m, k, compute_units, out);
        }
    };
    switch (quant_code(parts.w[0])) {
        case QuantCode::Q8:
            if constexpr (Q8) return group.template operator()<QuantCode::Q8>();
            return;
        case QuantCode::Q4:
            if constexpr (Q4) return group.template operator()<QuantCode::Q4>();
            return;
        case QuantCode::Q4Sym:
            if constexpr (Q4) return group.template operator()<QuantCode::Q4Sym>();
            return;
    }
}

// The launches: at 128 registers up to 8 rows and q4's two chains (launch_narrow, sycl_xmx_gemv.cpp), four chains at
// 256 (launch_chains, sycl_xmx_gemv.cpp), one chain at 256 for large weights and q8's two chains (launch_wide,
// sycl_quant_gemm.cpp), and single-part q4 in its own isolated TU (launch_q4_single, sycl_xmx_q4_gemv.cpp).
void launch_narrow(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);
void launch_chains(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);
void launch_wide(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);

template <typename X, typename Y>
void launch_q4_single(sycl::queue& q, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                      int64_t compute_units, void* scratch, bool add);

// Q4 panel-major XMX GEMV primitives (128-column / 64-byte cache-line panels, 64 + q FP16 widening).
constexpr int kQ4Panel = 128;

inline int q4_rows(int64_t m) {
    return m <= 4 ? 4 : m <= 8 ? 8 : m <= 16 ? 16 : 32;
}

template <int G>
struct alignas((kQ4Panel / G) * sizeof(half)) Q4Meta {
    static constexpr int kCount = kQ4Panel / G;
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

// Widen 16 Q4 columns (2 dwords of the 64B cache line) to FP16(64 + q) in perm_column(Perm::Q4) order.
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

inline void q4_store_out(void* y, size_t at, float v, bool half_y, bool add) {
    if (half_y) {
        static_cast<half*>(y)[at] = static_cast<half>(v);
    } else {
        float* yf = static_cast<float*>(y);
        yf[at] = add ? yf[at] + v : v;
    }
}

inline short8_v q4_lo_a8(ushort16_v v) {
    const ushort8_v part = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
    return __builtin_bit_cast(short8_v, part);
}

inline short8_v q4_hi_a8(ushort16_v v) {
    const ushort8_v part = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
    return __builtin_bit_cast(short8_v, part);
}

inline float q4_reduce_slices_4way(const sycl::local_accessor<float, 1>& slm, int base, int stride, int slices) {
    float s0 = slm[base];
    float s1 = slices > 1 ? slm[base + stride] : 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    if (slices >= 4) {
        s2 = slm[base + 2 * stride];
        s3 = slm[base + 3 * stride];
    } else if (slices == 3) {
        s2 = slm[base + 2 * stride];
    }
    if (slices >= 8) {
        s0 += slm[base + 4 * stride];
        s1 += slm[base + 5 * stride];
        s2 += slm[base + 6 * stride];
        s3 += slm[base + 7 * stride];
    } else {
        if (slices > 4) s0 += slm[base + 4 * stride];
        if (slices > 5) s1 += slm[base + 5 * stride];
        if (slices > 6) s2 += slm[base + 6 * stride];
    }
    if (slices >= 12) {
        s0 += slm[base + 8 * stride];
        s1 += slm[base + 9 * stride];
        s2 += slm[base + 10 * stride];
        s3 += slm[base + 11 * stride];
    } else {
        if (slices > 8) s0 += slm[base + 8 * stride];
        if (slices > 9) s1 += slm[base + 9 * stride];
        if (slices > 10) s2 += slm[base + 10 * stride];
    }
    if (slices == 16) {
        s0 += slm[base + 12 * stride];
        s1 += slm[base + 13 * stride];
        s2 += slm[base + 14 * stride];
        s3 += slm[base + 15 * stride];
    } else {
        if (slices > 12) s0 += slm[base + 12 * stride];
        if (slices > 13) s1 += slm[base + 13 * stride];
        if (slices > 14) s2 += slm[base + 14 * stride];
    }
    return (s0 + s2) + (s1 + s3);
}

struct Q4MultiArgs {
    const uint8_t* codes[kQuantGemvParts];
    const half* scales[kQuantGemvParts];
    const half* biases[kQuantGemvParts];
    const half* xh[kQuantGemvParts];
    const float* xs[kQuantGemvParts];
    void* y[kQuantGemvParts];
    int n[kQuantGemvParts];
    int wg_begin[kQuantGemvParts + 1];
    int count;
};

// Lean multi-part non-GLU Q4 kernel (e.g. Q/K/V siblings): no glu_act (sycl::exp/tanh), compact pointer args.
template <int G, bool AFFINE, int ROWS, int GRF>
struct Q4MultiKernel {
    static constexpr int kCr = ROWS == 4 ? 4 : 8;
    static constexpr int kChains = ROWS / kCr;
    static constexpr int kGroups = kQ4Panel / G;
    static constexpr int kGroupRuns = G / kTk;
    using AccVec = std::conditional_t<ROWS == 4, float4_v, float8_v>;

    Q4MultiArgs args;
    sycl::local_accessor<float, 1> slm;
    int m, k, slices;
    bool half_y, add;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sid = static_cast<int>(sg.get_group_linear_id());
        const int wg = static_cast<int>(it.get_group(0));

        const uint8_t* codes = args.codes[0];
        const half* scales = args.scales[0];
        const half* biases = args.biases[0];
        const half* xh = args.xh[0];
        const float* xs_base = args.xs[0];
        void* y = args.y[0];
        int n = args.n[0];
        int begin = 0;
        #pragma unroll
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (j < args.count && wg >= args.wg_begin[j]) {
                codes = args.codes[j];
                scales = args.scales[j];
                biases = args.biases[j];
                xh = args.xh[j];
                xs_base = args.xs[j];
                y = args.y[j];
                n = args.n[j];
                begin = args.wg_begin[j];
            }
        }
        const int feature = (wg - begin) * kSubGroup + lane;
        const int panels = k / kQ4Panel;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        constexpr int kXWidth = ROWS == 4 ? kQ4Panel - 1 : kQ4Panel * 2 - 1;
        const int x_height = ROWS == 4 ? 2 * m - 1 : m - 1;
        const size_t x_panel_size = static_cast<size_t>(m) * kQ4Panel;

        AccVec acc[kChains] = {};

        #pragma unroll 1
        for (int panel = sid; panel < panels; panel += slices) {
            const size_t code_off = static_cast<size_t>(panel) * (kQ4Panel / 2);
            const size_t meta_off = static_cast<size_t>(panel) * kGroups;
            const sycl::vec<uint32_t, 16> packed = load_q4_codes(rc + code_off);
            const Q4Meta<G> sv = load_q4_meta<G>(rs + meta_off);
            Q4Meta<G> bv;
            if constexpr (AFFINE) bv = load_q4_meta<G>(rb + meta_off);

            const half* const panel_a = xh + static_cast<size_t>(panel) * x_panel_size;
            const auto x_base = reinterpret_cast<long>(panel_a);
            const float* const panel_sums = xs_base + meta_off * ROWS;

            #pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                AccVec dot[kChains] = {};
                if constexpr (ROWS == 4) {
                    #pragma unroll
                    for (int j = 0; j < kGroupRuns / 2; ++j) {
                        const int run = g * kGroupRuns + 2 * j;
                        const int col = (run >> 1) * kTk;
                        const ushort8_v raw = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                            x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                        const short8_v pair = __builtin_bit_cast(short8_v, raw);
                        const short4_v av0 = __builtin_shufflevector(pair, pair, 0, 2, 4, 6);
                        const short4_v av1 = __builtin_shufflevector(pair, pair, 1, 3, 5, 7);
                        const int8_v b0 = widen_q4_64(packed, run);
                        const int8_v b1 = widen_q4_64(packed, run + 1);
                        dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot[0], av0, b0);
                        dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot[0], av1, b1);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kGroupRuns; ++j) {
                        const int run = g * kGroupRuns + j;
                        const int col = run * kTk;
                        const int8_v b = widen_q4_64(packed, run);
                        if constexpr (ROWS == 8) {
                            const ushort8_v av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                dot[0], __builtin_bit_cast(short8_v, av), b);
                        } else if constexpr (ROWS == 16) {
                            const ushort16_v av = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], q4_lo_a8(av), b);
                            dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], q4_hi_a8(av), b);
                        } else {
                            const ushort16_v av0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], q4_lo_a8(av0), b);
                            dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], q4_hi_a8(av0), b);
                            const ushort16_v av1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 16});
                            dot[2] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[2], q4_lo_a8(av1), b);
                            dot[3] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[3], q4_hi_a8(av1), b);
                        }
                    }
                }

                const float sc = static_cast<float>(sv.value[g]);
                float corr = 0.0f;
                if constexpr (AFFINE) corr = sycl::fma(-64.0f, sc, static_cast<float>(bv.value[g]));
                const float* const gs = panel_sums + static_cast<size_t>(g) * ROWS;

                #pragma unroll
                for (int t = 0; t < kChains; ++t) {
                    AccVec xs;
                    __builtin_memcpy(&xs, __builtin_assume_aligned(gs + t * kCr, kCr * sizeof(float)), sizeof(xs));
                    #pragma unroll
                    for (int r = 0; r < kCr; ++r) {
                        if constexpr (AFFINE) {
                            acc[t][r] = sycl::fma(sc, dot[t][r], sycl::fma(corr, xs[r], acc[t][r]));
                        } else {
                            acc[t][r] = sycl::fma(sc, sycl::fma(-72.0f, xs[r], dot[t][r]), acc[t][r]);
                        }
                    }
                }
            }
        }

        if (slices == 1) {
            #pragma unroll
            for (int t = 0; t < kChains; ++t) {
                #pragma unroll
                for (int r = 0; r < kCr; ++r) {
                    const int row = t * kCr + r;
                    if (row < m) {
                        q4_store_out(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                     acc[t][r], half_y, add);
                    }
                }
            }
            return;
        }

        if constexpr (ROWS <= 16) {
            if (slices == 2) {
                constexpr int kHr = ROWS / 2;
                #pragma unroll
                for (int r = 0; r < kHr; ++r) {
                    const int hi = r + kHr;
                    const float low = acc[r / kCr][r % kCr];
                    const float high = acc[hi / kCr][hi % kCr];
                    slm[(sid * kHr + r) * kSubGroup + lane] = sid == 0 ? high : low;
                }
                sycl::group_barrier(it.get_group());
                #pragma unroll
                for (int r = 0; r < kHr; ++r) {
                    const int hi = r + kHr;
                    const float low = acc[r / kCr][r % kCr];
                    const float high = acc[hi / kCr][hi % kCr];
                    const float own = sid == 0 ? low : high;
                    const float total = own + slm[((1 - sid) * kHr + r) * kSubGroup + lane];
                    const int row = sid * kHr + r;
                    if (row < m) {
                        q4_store_out(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                     total, half_y, add);
                    }
                }
                return;
            }
        }

        constexpr int kStride = ROWS * kSubGroup;
        #pragma unroll
        for (int t = 0; t < kChains; ++t) {
            #pragma unroll
            for (int r = 0; r < kCr; ++r) {
                const int row = t * kCr + r;
                slm[sid * kStride + row * kSubGroup + lane] = acc[t][r];
            }
        }
        sycl::group_barrier(it.get_group());
        for (int row = sid; row < m; row += slices) {
            const float v = q4_reduce_slices_4way(slm, row * kSubGroup + lane, kStride, slices);
            q4_store_out(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature), v, half_y,
                         add);
        }
    }
};

// Lean fused GLU Q4 kernel (gate | up): holds only 2 weight pointer sets (no Parts[4] bloat).
template <int G, bool AFFINE, int ROWS, int GRF>
struct Q4GluKernel {
    static constexpr int kCr = ROWS == 4 ? 4 : 8;
    static constexpr int kChains = ROWS / kCr;
    static constexpr int kGroups = kQ4Panel / G;
    static constexpr int kGroupRuns = G / kTk;
    using AccVec = std::conditional_t<ROWS == 4, float4_v, float8_v>;

    const uint8_t* codes0;
    const half* scales0;
    const half* biases0;
    const half* xh0;
    const float* xs0;
    const uint8_t* codes1;
    const half* scales1;
    const half* biases1;
    const half* xh1;
    const float* xs1;
    void* y;
    sycl::local_accessor<float, 1> slm;
    int m, n, k, slices, glu_op;
    bool half_y;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<GRF>};
    }

    [[sycl::reqd_sub_group_size(kSubGroup)]]
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sgs = static_cast<int>(sg.get_group_linear_range());
        const int half_of = sgid / slices;
        const int sid = sgid - half_of * slices;
        const int feature = static_cast<int>(it.get_group(0)) * kSubGroup + lane;
        const int panels = k / kQ4Panel;

        const uint8_t* const codes = half_of == 0 ? codes0 : codes1;
        const half* const scales = half_of == 0 ? scales0 : scales1;
        const half* const biases = half_of == 0 ? biases0 : biases1;
        const half* const xh = half_of == 0 ? xh0 : xh1;
        const float* const xs_base = half_of == 0 ? xs0 : xs1;

        const uint8_t* const rc = codes + static_cast<size_t>(feature) * static_cast<size_t>(k / 2);
        const half* const rs = scales + static_cast<size_t>(feature) * static_cast<size_t>(k / G);
        const half* const rb = AFFINE ? biases + static_cast<size_t>(feature) * static_cast<size_t>(k / G) : rs;

        constexpr int kXWidth = ROWS == 4 ? kQ4Panel - 1 : kQ4Panel * 2 - 1;
        const int x_height = ROWS == 4 ? 2 * m - 1 : m - 1;
        const size_t x_panel_size = static_cast<size_t>(m) * kQ4Panel;

        AccVec acc[kChains] = {};

        #pragma unroll 1
        for (int panel = sid; panel < panels; panel += slices) {
            const size_t code_off = static_cast<size_t>(panel) * (kQ4Panel / 2);
            const size_t meta_off = static_cast<size_t>(panel) * kGroups;
            const sycl::vec<uint32_t, 16> packed = load_q4_codes(rc + code_off);
            const Q4Meta<G> sv = load_q4_meta<G>(rs + meta_off);
            Q4Meta<G> bv;
            if constexpr (AFFINE) bv = load_q4_meta<G>(rb + meta_off);

            const half* const panel_a = xh + static_cast<size_t>(panel) * x_panel_size;
            const auto x_base = reinterpret_cast<long>(panel_a);
            const float* const panel_sums = xs_base + meta_off * ROWS;

            #pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                AccVec dot[kChains] = {};
                if constexpr (ROWS == 4) {
                    #pragma unroll
                    for (int j = 0; j < kGroupRuns / 2; ++j) {
                        const int run = g * kGroupRuns + 2 * j;
                        const int col = (run >> 1) * kTk;
                        const ushort8_v raw = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                            x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                        const short8_v pair = __builtin_bit_cast(short8_v, raw);
                        const short4_v av0 = __builtin_shufflevector(pair, pair, 0, 2, 4, 6);
                        const short4_v av1 = __builtin_shufflevector(pair, pair, 1, 3, 5, 7);
                        const int8_v b0 = widen_q4_64(packed, run);
                        const int8_v b1 = widen_q4_64(packed, run + 1);
                        dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot[0], av0, b0);
                        dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(dot[0], av1, b1);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kGroupRuns; ++j) {
                        const int run = g * kGroupRuns + j;
                        const int col = run * kTk;
                        const int8_v b = widen_q4_64(packed, run);
                        if constexpr (ROWS == 8) {
                            const ushort8_v av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                dot[0], __builtin_bit_cast(short8_v, av), b);
                        } else if constexpr (ROWS == 16) {
                            const ushort16_v av = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], q4_lo_a8(av), b);
                            dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], q4_hi_a8(av), b);
                        } else {
                            const ushort16_v av0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 0});
                            dot[0] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[0], q4_lo_a8(av0), b);
                            dot[1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[1], q4_hi_a8(av0), b);
                            const ushort16_v av1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
                                x_base, kXWidth, x_height, kXWidth, int2_v{col, 16});
                            dot[2] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[2], q4_lo_a8(av1), b);
                            dot[3] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[3], q4_hi_a8(av1), b);
                        }
                    }
                }

                const float sc = static_cast<float>(sv.value[g]);
                float corr = 0.0f;
                if constexpr (AFFINE) corr = sycl::fma(-64.0f, sc, static_cast<float>(bv.value[g]));
                const float* const gs = panel_sums + static_cast<size_t>(g) * ROWS;

                #pragma unroll
                for (int t = 0; t < kChains; ++t) {
                    AccVec xs;
                    __builtin_memcpy(&xs, __builtin_assume_aligned(gs + t * kCr, kCr * sizeof(float)), sizeof(xs));
                    #pragma unroll
                    for (int r = 0; r < kCr; ++r) {
                        if constexpr (AFFINE) {
                            acc[t][r] = sycl::fma(sc, dot[t][r], sycl::fma(corr, xs[r], acc[t][r]));
                        } else {
                            acc[t][r] = sycl::fma(sc, sycl::fma(-72.0f, xs[r], dot[t][r]), acc[t][r]);
                        }
                    }
                }
            }
        }

        // Single-slice GLU (sgs == 2: sgid 0 = gate, sgid 1 = up): halve SLM traffic.
        if constexpr (ROWS <= 16) {
            if (slices == 1) {
                constexpr int kHr = ROWS / 2;
                #pragma unroll
                for (int r = 0; r < kHr; ++r) {
                    const int hi = r + kHr;
                    const float low = acc[r / kCr][r % kCr];
                    const float high = acc[hi / kCr][hi % kCr];
                    slm[(sgid * kHr + r) * kSubGroup + lane] = sgid == 0 ? high : low;
                }
                sycl::group_barrier(it.get_group());
                #pragma unroll
                for (int r = 0; r < kHr; ++r) {
                    const int hi = r + kHr;
                    const float low = acc[r / kCr][r % kCr];
                    const float high = acc[hi / kCr][hi % kCr];
                    const float other = slm[((1 - sgid) * kHr + r) * kSubGroup + lane];
                    const float gval = sgid == 0 ? low : other;
                    const float uval = sgid == 0 ? other : high;
                    const int row = sgid * kHr + r;
                    if (row < m) {
                        q4_store_out(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                                     glu_act(glu_op, gval) * uval, half_y, false);
                    }
                }
                return;
            }
        }

        constexpr int kStride = ROWS * kSubGroup;
        #pragma unroll
        for (int t = 0; t < kChains; ++t) {
            #pragma unroll
            for (int r = 0; r < kCr; ++r) {
                const int row = t * kCr + r;
                slm[sgid * kStride + row * kSubGroup + lane] = acc[t][r];
            }
        }
        sycl::group_barrier(it.get_group());
        for (int row = sgid; row < m; row += sgs) {
            const int base = row * kSubGroup + lane;
            const float gval = q4_reduce_slices_4way(slm, base, kStride, slices);
            const float uval = q4_reduce_slices_4way(slm, slices * kStride + base, kStride, slices);
            q4_store_out(y, static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(feature),
                         glu_act(glu_op, gval) * uval, half_y, false);
        }
    }
};

template <int ROWS, int GRF>
inline int64_t choose_q4_splits(int64_t wgs, int64_t halves, int64_t k, int64_t compute_units) {
    const int64_t panels = k / kQ4Panel;
    const int64_t max_splits = std::max<int64_t>(1, kQuantGemmMaxSlices / halves);
    const int64_t target_sgs = (GRF == 128 ? 8 : 4) * compute_units;
    constexpr int64_t kMaxPanelsPerSlice = ROWS <= 8 ? 20 : 16;

    const int64_t active_wgs = wgs * halves;
    int64_t min_panels;
    if (active_wgs < 64) {
        min_panels = 1;
    } else if constexpr (ROWS <= 8) {
        min_panels = active_wgs < 192 ? 2 : 4;
    } else if constexpr (ROWS == 16) {
        min_panels = active_wgs < 128 ? 3 : 4;
    } else {
        min_panels = active_wgs < 128 ? 4 : 6;
    }

    int64_t splits = 1;
    while (splits < max_splits) {
        const int64_t next = splits * 2;
        if (panels < next * min_panels) break;
        const bool need_par = active_wgs * splits < target_sgs;
        const bool long_slice = panels > kMaxPanelsPerSlice * splits;
        if (!need_par && !long_slice) break;
        splits = next;
    }
    const int64_t longest = ceil_div(panels, splits);
    return ceil_div(panels, longest);
}

template <int G, bool AFFINE, int ROWS, int GRF>
void launch_q4(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    const bool glu = out.glu >= 0;
    if (glu) {
        using K = Q4GluKernel<G, AFFINE, ROWS, GRF>;
        const int64_t wgs = parts.n[0] / kSubGroup;
        const int64_t splits = choose_q4_splits<ROWS, GRF>(wgs, 2, k, compute_units);
        const int64_t sgs = 2 * splits;
        const size_t slm_elems = (splits == 1 && ROWS <= 16) ? static_cast<size_t>(ROWS * kSubGroup)
                                                             : static_cast<size_t>(sgs * ROWS * kSubGroup);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
            const auto local = static_cast<size_t>(sgs * kSubGroup);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                K{parts.w[0].codes, parts.w[0].scales, parts.w[0].biases, parts.xh[0], parts.xs[0],
                  parts.w[1].codes, parts.w[1].scales, parts.w[1].biases, parts.xh[1], parts.xs[1],
                  parts.y[0], slm, static_cast<int>(m), static_cast<int>(parts.n[0]), static_cast<int>(k),
                  static_cast<int>(splits), out.glu, out.half_y});
        });
        return;
    }

    using K = Q4MultiKernel<G, AFFINE, ROWS, GRF>;
    Q4MultiArgs args{};
    args.count = parts.count;
    args.wg_begin[0] = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        if (j < parts.count) {
            args.codes[j] = parts.w[j].codes;
            args.scales[j] = parts.w[j].scales;
            args.biases[j] = parts.w[j].biases;
            args.xh[j] = parts.xh[j];
            args.xs[j] = parts.xs[j];
            args.y[j] = parts.y[j];
            args.n[j] = static_cast<int>(parts.n[j]);
            args.wg_begin[j + 1] = args.wg_begin[j] + static_cast<int>(parts.n[j] / kSubGroup);
        } else {
            args.wg_begin[j + 1] = args.wg_begin[j];
        }
    }
    const int64_t wgs = args.wg_begin[parts.count];
    const int64_t splits = choose_q4_splits<ROWS, GRF>(wgs, 1, k, compute_units);
    size_t slm_elems;
    if (splits == 1) {
        slm_elems = 1;
    } else if (splits == 2 && ROWS <= 16) {
        slm_elems = static_cast<size_t>(ROWS * kSubGroup);
    } else {
        slm_elems = static_cast<size_t>(splits * ROWS * kSubGroup);
    }
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_elems), h);
        const auto local = static_cast<size_t>(splits * kSubGroup);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                       K{args, slm, static_cast<int>(m), static_cast<int>(k), static_cast<int>(splits), out.half_y,
                         out.add});
    });
}

template <int ROWS, int GRF>
void launch_q4_rows(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    const auto dispatch_group = [&]<bool AFFINE>() {
        switch (parts.w[0].group) {
            case 32: return launch_q4<32, AFFINE, ROWS, GRF>(q, parts, m, k, compute_units, out);
            case 64: return launch_q4<64, AFFINE, ROWS, GRF>(q, parts, m, k, compute_units, out);
            default: return launch_q4<128, AFFINE, ROWS, GRF>(q, parts, m, k, compute_units, out);
        }
    };
    if (quant_code(parts.w[0]) == QuantCode::Q4) {
        dispatch_group.template operator()<true>();
    } else {
        dispatch_group.template operator()<false>();
    }
}

}  // namespace xs::sycl_be::xmx

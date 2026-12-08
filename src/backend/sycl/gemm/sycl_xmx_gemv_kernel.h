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
// The matrix-engine GEMV's kernel (sycl_xmx_gemv.cpp describes it) and its launch, shared by the two files that
// instantiate it (launch_narrow, launch_chains, launch_wide below). Included by .cpp files only.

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
// sycl_quant_gemm.cpp). Each is compiled where it ran fastest: IGC's code for the same kernel differs from file to
// file (on the B60, one chain at 256 beside quant_gemm 143 against 152 us; four chains in sycl_xmx_gemv.cpp 74
// against 90 us at 9216 x 2560 and 32 rows), the cause inside IGC's compile of a module not found.
void launch_narrow(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);
void launch_chains(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);
void launch_wide(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out);

}  // namespace xs::sycl_be::xmx

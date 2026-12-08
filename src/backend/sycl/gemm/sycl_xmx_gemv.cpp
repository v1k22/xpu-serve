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
// K summed in local memory in slice order, the split of K chosen by the device's threads, and the gate | up launch
// whose work-group holds the gate's and the up's slices of the same features with act(gate) * up in its epilogue
// (theirs: [gate | up] packed as one matrix and silu from a table, for an ESIMD exp; ours sycl::exp as act_mul).
//
// The GEMV on the matrix engines (gemv_quant_xmx), 1 to kXmxMaxRows rows. A sub-group owns 16 output features, one
// per lane (the DPAS B operand's columns), and a slice of K. Per step of 256 columns a lane loads its feature's 128
// bytes of codes (whole cache lines) and the step's scales and biases as one vector each: per lane, every load is a
// row of its own, so loading few and wide is what keeps the memory busy (the transposed 2D block loads quant_gemm
// uses, 32 bytes a row, and a scale per 16 columns, streamed under half as fast on the Arc Pro B60). Per 16 columns
// the codes become the B operand as f16 1 + q / 1024 (masks and shifts, the columns in perm_column's order), and one
// 2D block load of 8, 16 or 32 rows of x (rows past M read as zero) gives one, two or four A operands, each a DPAS
// chain of its own over the same B (Xenithium's C16 / C32: the widening is shared by the rows). The group's scale and
// bias then apply to its sums: with d = x . (1 + q / 1024) and s = sum(x), x . (q scale + bias) = 1024 scale d +
// (bias - 1024 scale) s (a symmetric weight has no biases to load: its bias is -8 scale). x in f16 and s per group
// come from one small launch before (xmx_prep), shared by the weights that read the same x: converting x and summing
// it (a DPAS by ones) in every sub-group was a third of the kernel's arithmetic, and the f32 x twice the bytes a
// sub-group reads beside the weight. q8 reads a step's 256 bytes of codes and has no bias: its B operands are the
// codes themselves (q8_pair), and x's sums go unread. A row's result does not depend on the other rows of its launch
// (its own DPAS chain, the same split of K at every row count).

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace xs::sycl_be {
namespace {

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
// 128 registers a thread where the chains fit (8 rows; q4 at 16): twice the threads in flight, and no switch of the
// register file between it and the elementwise kernels around it, which on the B60 costs about 5 us a launch.
template <QuantCode QC, int MT>
constexpr int kXmxGrf = MT == 1 || (quant_nibbles(QC) && MT == 2) ? 128 : 256;

// 8-row tiles of x a launch computes: 1, 2 or 4 (8, 16 or 32 rows); the sums' row pitch is 8 times that.
int xmx_tiles(int64_t m) {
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

// x as the kernels' A operand (xmx_prep): xh [M, K] f16, x times AWQ input scales when there are any (null: an f16 x
// read in place), and xs [K / G][R] each row's sum of its f16 values over a group of G columns (R = 8 * xmx_tiles(m),
// zero past M; null: q8, which reads none). A sub-group per row and 256 columns, lane l taking columns l, l + 16, ...
// (each load and store a contiguous run of the sub-group: no alignment asked of x); a group's sum adds its lanes'
// parts over the sub-group. (One work-item per group and row walking its columns, as before, took 10 to 15 us at
// g128 on the B60: a chain of dependent loads.)
template <typename X, int G, Perm P>
void prep_t(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k) {
    constexpr int kRuns = kXmxStep / kTk;  // 16-column runs a block of 256 holds
    constexpr int kPer = kXmxStep / G;     // groups a block holds
    const auto rows = static_cast<size_t>(kTm * xmx_tiles(m));
    const auto blocks = static_cast<size_t>(k / kXmxStep);
    syclex::nd_launch(q, sycl::nd_range<2>(sycl::range<2>(rows, blocks * kSubGroup), sycl::range<2>(1, kSubGroup)),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto row = static_cast<int64_t>(it.get_global_id(0));
        const auto block = static_cast<int64_t>(it.get_group(1));
        const int lane = static_cast<int>(it.get_local_id(1));
        const int64_t c0 = block * kXmxStep + lane;
        // The sums must be of the f16 values the kernel multiplies (1024 scale s cancels against d's). Summing the
        // converted value directly, the compiler folds the conversion pair away and sums x itself: an exclusive or
        // with a zero it cannot know keeps the rounding.
        const auto zero = static_cast<uint16_t>(k >> 40);
        const int64_t src = block * kXmxStep + perm_column(P, lane);  // the column this lane writes at c0
        float part[kRuns] = {};  // this lane's share of each run's sum
        if (row < m) {
            #pragma unroll
            for (int i = 0; i < kRuns; ++i) {
                const int64_t col = src + i * kTk;
                float v = static_cast<float>(x[row * k + col]);
                if (in_scales != nullptr) v *= in_scales[col];
                const half h = static_cast<half>(v);
                if (xh != nullptr) xh[row * k + c0 + i * kTk] = h;
                part[i] = static_cast<float>(
                    sycl::bit_cast<half>(static_cast<uint16_t>(sycl::bit_cast<uint16_t>(h) ^ zero)));
            }
        }
        if (xs == nullptr) return;
        const sycl::sub_group sg = it.get_sub_group();
        #pragma unroll
        for (int g = 0; g < kPer; ++g) {
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < kRuns / kPer; ++i) s += part[g * (kRuns / kPer) + i];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (lane == 0) xs[(block * kPer + g) * static_cast<int64_t>(rows) + row] = s;
        }
    });
}

template <typename X, Perm P>
void prep_p(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k, int group) {
    switch (group) {
        case 16: return prep_t<X, 16, P>(q, x, in_scales, xh, xs, m, k);
        case 32: return prep_t<X, 32, P>(q, x, in_scales, xh, xs, m, k);
        case 64: return prep_t<X, 64, P>(q, x, in_scales, xh, xs, m, k);
        default: return prep_t<X, 128, P>(q, x, in_scales, xh, xs, m, k);
    }
}

template <typename X>
void prep(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k, int group,
          Perm perm) {
    switch (perm) {
        case Perm::None: return prep_p<X, Perm::None>(q, x, in_scales, xh, xs, m, k, group);
        case Perm::Q4: return prep_p<X, Perm::Q4>(q, x, in_scales, xh, xs, m, k, group);
        case Perm::Q8: return prep_p<X, Perm::Q8>(q, x, in_scales, xh, xs, m, k, group);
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
struct XmxParts {
    QuantWeight w[kQuantGemvParts];
    void* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    const half* xh[kQuantGemvParts];
    const float* xs[kQuantGemvParts];
    int64_t wg_begin[kQuantGemvParts + 1];
    int count = 0;
};

// What the epilogue writes: y = sum (f32 or f16), y += sum (f32), or a GLU's act(gate) * up.
struct XmxOut {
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

template <int G, QuantCode QC, int MT>
struct GemvXmxKernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    static constexpr int kRows = MT * kTm;                 // the sums' row pitch
    static constexpr int kPerGroup = G / kTk;              // DPAS per group and chain
    static constexpr int kScaleWords = kXmxStep / G / 2;   // a step's scales (or biases) in pairs
    static constexpr int kCodeLines = Q4 ? 2 : 4;          // a step's codes in cache lines
    using ScaleVec = sycl::vec<uint32_t, kScaleWords>;
    using GroupSums = sycl::vec<float, kTm>;

    XmxParts parts;
    sycl::local_accessor<float, 1> slm;  // every sub-group's sums: [sub-group][kRows rows][16 lanes]
    int64_t m, k, k_slice;
    int slices;  // sub-groups splitting K, per weight of a work-group
    XmxOut out;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<kXmxGrf<QC, MT>>};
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

template <int G, QuantCode QC, int MT>
void gemv_xmx_t(sycl::queue& q, XmxParts parts, int64_t m, int64_t k, int64_t compute_units, const XmxOut& out) {
    using K = GemvXmxKernel<G, QC, MT>;
    const bool glu = out.glu >= 0;
    parts.wg_begin[0] = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        const bool own = j < parts.count && (!glu || j == 0);  // a GLU's up shares the gate's work-groups
        parts.wg_begin[j + 1] = parts.wg_begin[j] + (own ? parts.n[j] / kSubGroup : 0);
    }
    const int64_t wgs = parts.wg_begin[parts.count];
    const int64_t halves = glu ? 2 : 1;
    const int64_t steps = k / kXmxStep;
    int64_t slices = 1;
    while (slices < kQuantGemmMaxSlices && steps >= 2 * slices &&
           (wgs * halves * slices < kXmxSubGroupsPerUnit * compute_units || steps > kXmxSliceSteps * slices))
        slices *= 2;
    const int64_t k_slice = ceil_div(ceil_div(k, slices), kXmxStep) * kXmxStep;
    const int64_t sgs = halves * slices;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(sgs * K::kRows * kSubGroup)), h);
        const auto local = static_cast<size_t>(sgs * kSubGroup);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                          K{parts, slm, m, k, k_slice, static_cast<int>(slices), out});
    });
}

template <QuantCode QC>
void gemv_xmx_q(sycl::queue& q, const XmxParts& parts, int64_t m, int64_t k, int64_t compute_units, const XmxOut& out) {
    const auto rows = [&]<int G>() {
        switch (xmx_tiles(m)) {
            case 1: return gemv_xmx_t<G, QC, 1>(q, parts, m, k, compute_units, out);
            case 2: return gemv_xmx_t<G, QC, 2>(q, parts, m, k, compute_units, out);
            default: return gemv_xmx_t<G, QC, 4>(q, parts, m, k, compute_units, out);
        }
    };
    switch (parts.w[0].group) {
        case 32: return rows.template operator()<32>();
        case 64: return rows.template operator()<64>();
        default: return rows.template operator()<128>();
    }
}

void gemv_xmx(sycl::queue& q, const XmxParts& parts, int64_t m, int64_t k, int64_t compute_units, const XmxOut& out) {
    switch (quant_code(parts.w[0])) {
        case QuantCode::Q8: return gemv_xmx_q<QuantCode::Q8>(q, parts, m, k, compute_units, out);
        case QuantCode::Q4: return gemv_xmx_q<QuantCode::Q4>(q, parts, m, k, compute_units, out);
        case QuantCode::Q4Sym: return gemv_xmx_q<QuantCode::Q4Sym>(q, parts, m, k, compute_units, out);
    }
}

bool xmx_weights_fit(const QuantWeight* const* ws, const int64_t* ns, int count, int64_t k) {
    if (count < 1 || count > kQuantGemvParts || k % kXmxStep != 0 || k * 2 >= (int64_t{1} << 24)) return false;
    const QuantWeight& first = *ws[0];
    for (int j = 0; j < count; ++j) {
        const QuantWeight& w = *ws[j];
        // codes and a step's scales and biases read as aligned vectors (each row's start is, given K)
        const bool aligned = block_load_aligned(w.codes) && reinterpret_cast<uintptr_t>(w.scales) % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(w.biases) % 16 == 0;
        if (w.block != nullptr || quant_code(w) != quant_code(first) ||
            (w.group != 32 && w.group != 64 && w.group != 128) || w.group != first.group ||
            (w.input_scales != nullptr) != (first.input_scales != nullptr) || ns[j] % kSubGroup != 0 || ns[j] <= 0 ||
            !aligned)
            return false;
    }
    return true;
}

// x for the parts of a launch: one prepared x shared by all, unless they carry AWQ input scales, which make each
// part's x its own; an f16 x that the 2D block loads can read in place (64-byte aligned, no input scales) is not
// copied, and then only q4 needs a launch (for the sums).
template <typename X>
void prep_parts(sycl::queue& q, const X* x, XmxParts& p, int64_t m, int64_t k, void* scratch) {
    const int group = static_cast<int>(p.w[0].group);
    const bool q4 = quant_nibbles(quant_code(p.w[0]));
    for (int j = 0; j < p.count; ++j) {
        if (j > 0 && p.w[j].input_scales == nullptr) {
            p.xh[j] = p.xh[0];
            p.xs[j] = p.xs[0];
            continue;
        }
        char* at = static_cast<char*>(scratch) + j * xmx_prep_bytes(m, k, group);
        auto* xh = reinterpret_cast<half*>(at);
        float* xs = q4 ? reinterpret_cast<float*>(at + xmx_x_bytes(m, k)) : nullptr;
        prep<X>(q, x, p.w[j].input_scales, xh, xs, m, k, group, q4 ? Perm::Q4 : Perm::Q8);
        p.xh[j] = xh;
        p.xs[j] = xs;
    }
}

}  // namespace

size_t xmx_x_bytes(int64_t m, int64_t k) {
    return (static_cast<size_t>(m * k) * sizeof(half) + 63) / 64 * 64;
}

size_t xmx_prep_bytes(int64_t m, int64_t k, int group) {
    const auto rows = static_cast<size_t>(kTm * xmx_tiles(m));
    return xmx_x_bytes(m, k) + (static_cast<size_t>(k / group) * rows * sizeof(float) + 63) / 64 * 64;
}

void xmx_prep(sycl::queue& q, const float* x, const float* in_scales, void* out, int64_t m, int64_t k, int group) {
    auto* xh = static_cast<half*>(out);
    auto* xs = reinterpret_cast<float*>(static_cast<char*>(out) + xmx_x_bytes(m, k));
    XS_CHECK(group == 16 || group == 32 || group == 64 || group == 128, "xmx_prep: a group of ", group);
    prep<float>(q, x, in_scales, xh, xs, m, k, group, Perm::None);
}

template <typename Y>
bool gemv_quant_xmx_fits(const QuantPart<Y>* parts, int count, int64_t k) {
    if (count < 1 || count > kQuantGemvParts) return false;
    const QuantWeight* ws[kQuantGemvParts];
    int64_t ns[kQuantGemvParts];
    for (int j = 0; j < count; ++j) {
        ws[j] = &parts[j].w;
        ns[j] = parts[j].n;
    }
    return xmx_weights_fit(ws, ns, count, k);
}

size_t gemv_quant_xmx_scratch(const QuantWeight& w, int count, int64_t m, int64_t k) {
    return (w.input_scales != nullptr ? count : 1) * xmx_prep_bytes(m, k, static_cast<int>(w.group));
}

template <typename X, typename Y>
void gemv_quant_xmx(sycl::queue& q, const X* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                    int64_t compute_units, void* scratch, bool add) {
    constexpr bool kHalfY = std::is_same_v<Y, half>;
    XS_CHECK(m >= 1 && m <= kXmxMaxRows && gemv_quant_xmx_fits(parts, count, k) && block_load_aligned(scratch) &&
                 !(add && kHalfY),
             "gemv_quant_xmx: ", count, " parts of K ", k, " at ", m, " rows do not fit");
    XmxParts p;
    p.count = count;
    for (int j = 0; j < count; ++j) {
        p.w[j] = parts[j].w;
        p.y[j] = parts[j].y;
        p.n[j] = parts[j].n;
    }
    prep_parts(q, x, p, m, k, scratch);
    gemv_xmx(q, p, m, k, compute_units, XmxOut{kHalfY, add, -1});
}

bool gemv_quant_xmx_glu_fits(const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, int64_t n, int64_t k) {
    const QuantWeight* ws[2] = {&wg, &wu};
    const int64_t ns[2] = {n, n};
    return (act == UnaryOp::Silu || act == UnaryOp::GeluTanh || act == UnaryOp::Sigmoid) &&
           xmx_weights_fit(ws, ns, 2, k);
}

template <typename X, typename Y>
void gemv_quant_xmx_glu(sycl::queue& q, const X* x, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, Y* y,
                        int64_t m, int64_t n, int64_t k, int64_t compute_units, void* scratch) {
    XS_CHECK(m >= 1 && m <= kXmxMaxRows && gemv_quant_xmx_glu_fits(wg, wu, act, n, k) && block_load_aligned(scratch),
             "gemv_quant_xmx_glu: [", n, ", ", k, "] at ", m, " rows does not fit");
    XmxParts p;
    p.count = 2;
    p.w[0] = wg;
    p.w[1] = wu;
    p.y[0] = p.y[1] = y;
    p.n[0] = p.n[1] = n;
    prep_parts(q, x, p, m, k, scratch);
    gemv_xmx(q, p, m, k, compute_units, XmxOut{std::is_same_v<Y, half>, false, static_cast<int>(act)});
}

template bool gemv_quant_xmx_fits<float>(const QuantPart<float>*, int, int64_t);
template bool gemv_quant_xmx_fits<half>(const QuantPart<half>*, int, int64_t);
template void gemv_quant_xmx<float, float>(sycl::queue&, const float*, const QuantPart<float>*, int, int64_t, int64_t,
                                           int64_t, void*, bool);
template void gemv_quant_xmx<half, float>(sycl::queue&, const half*, const QuantPart<float>*, int, int64_t, int64_t,
                                          int64_t, void*, bool);
template void gemv_quant_xmx<float, half>(sycl::queue&, const float*, const QuantPart<half>*, int, int64_t, int64_t,
                                          int64_t, void*, bool);
template void gemv_quant_xmx<half, half>(sycl::queue&, const half*, const QuantPart<half>*, int, int64_t, int64_t,
                                         int64_t, void*, bool);
template void gemv_quant_xmx_glu<float, float>(sycl::queue&, const float*, const QuantWeight&, const QuantWeight&,
                                               UnaryOp, float*, int64_t, int64_t, int64_t, int64_t, void*);
template void gemv_quant_xmx_glu<half, float>(sycl::queue&, const half*, const QuantWeight&, const QuantWeight&,
                                              UnaryOp, float*, int64_t, int64_t, int64_t, int64_t, void*);
template void gemv_quant_xmx_glu<float, half>(sycl::queue&, const float*, const QuantWeight&, const QuantWeight&,
                                              UnaryOp, half*, int64_t, int64_t, int64_t, int64_t, void*);
template void gemv_quant_xmx_glu<half, half>(sycl::queue&, const half*, const QuantWeight&, const QuantWeight&, UnaryOp,
                                             half*, int64_t, int64_t, int64_t, int64_t, void*);

}  // namespace xs::sycl_be

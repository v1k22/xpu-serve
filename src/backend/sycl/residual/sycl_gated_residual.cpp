// Adapted from Xenithium src/kernels/residual/hc_fused.cpp (norm_fast, up_mix, up_mix_rows) and
// src/kernels/residual/hc.cpp (hc_mixer_rows: the down GEMM split over K, hc_sum_silu's in-order sum of the parts)
// (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0
// (third_party/xenithium/LICENSE). Changes: f32 residual streams, normed streams and outputs in place of bf16; our
// pack's q4 (affine or symmetric) and q8 weights with a scale (and a bias) per group of 32, 64 or 128 columns in their
// stored layout, each lane dequantizing its own output feature's codes into its f16 DPAS B operand, in place of
// int8 / bf16 weights packed for their dense GEMM; f16 DPAS in place of bf16; SIMT kernels written against the IGC
// builtins in place of ESIMD; the combine and norm in rms_norm's structure (a work-group per stream of a row, eight
// values a work-item in two runs of four, one group reduction) with its arithmetic; the decode up GEMM over 1 to 8
// rows reads the down GEMM's f32 output and forms silu in its prologue (theirs from their lora buffer likewise), the
// sigmoid and silu by the hardware's exponential and reciprocal; the many-row path's silu in f16 by a small launch
// before the up GEMM (theirs in the down GEMM's sum); the down and inject GEMMs one launch over the f32 rows of the
// normed streams, staged once per work-group of 64 rows in local memory as f16 for every output, K split between
// work-groups by the rows and the device, the parts added in order by a second launch into the graph's two outputs;
// no cards, owner sums, row parts, W8A8 or unfused path.
//
// Qwen4's gated residual (Qwen4MoeTextGatedResidual; graph.h GatedStreamRead and GatedStreamWrite, built by
// models/qwen3_5/qwen4_layers.cpp) as the SYCL session runs it once plan_gated_residual has found its ops:
//   - gated_write_norm: the previous branch's output into the streams and the four streams' RMS norms, one pass;
//   - the down and inject matmuls of the normed streams: up to kGemvMaxRows rows the GEMV (gemm/), past them
//     gated_down, one split-K launch over x in f32 and the in-order sum of its parts (theirs: hc_mixer_rows' down);
//   - gated_up_mix: silu(down / S), the up matmul and the sigmoid-gated mean of the streams in one launch (past
//     kGemvMaxRows rows after a launch that writes silu's output in f16), so the gates [m, S * d] never reach memory.
// No float atomics: every sum runs in a fixed order, the same bits run to run.

#include "backend/sycl/residual/sycl_residual.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

constexpr int kLanes = 16;   // a sub-group; a tile of 16 output features, a lane each (the DPAS B operand's columns)
constexpr int kSlice = 16;   // K columns a DPAS takes
constexpr int kStep = 128;   // K columns a lane's load of codes covers (64 bytes of q4, 128 of q8)
constexpr int kTm = 8;       // rows of a DPAS tile
constexpr int kStreams = static_cast<int>(kGatedStreams);

bool aligned(const void* p, size_t to) {
    return reinterpret_cast<uintptr_t>(p) % to == 0;
}

int log2_group(int64_t group) {
    int shift = 0;
    while ((int64_t{1} << shift) < group) ++shift;
    return shift;
}

// A lane's codes for kStep columns of its row: 16 dwords of q4, 32 of q8.
template <QuantCode QC>
struct StepCodes {
    static constexpr int kWords = quant_nibbles(QC) ? kStep / 8 : kStep / 4;
    uint32_t w[kWords];

    void load(const uint8_t* row, int64_t col) {
        const auto* src = reinterpret_cast<const sycl::vec<uint32_t, 16>*>(row + (quant_nibbles(QC) ? col / 2 : col));
        #pragma unroll
        for (int v = 0; v < kWords / 16; ++v) {
            const sycl::vec<uint32_t, 16> c = src[v];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[16 * v + i] = c[i];
        }
    }
};

// A lane's scales (and biases) for kStep columns of its row from column `col`: the step's groups (4, 2 or 1), one load
// each, or one load for all four at a group of 32.
struct StepScales {
    half s[kStep / 32];
    half b[kStep / 32];

    template <QuantCode QC>
    void load(const half* scales, const half* biases, int64_t col, int shift) {
        const int64_t g0 = col >> shift;
        if (shift == 5) {
            const sycl::vec<half, 4> sv = *reinterpret_cast<const sycl::vec<half, 4>*>(scales + g0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = sv[i];
            if constexpr (QC == QuantCode::Q4) {
                const sycl::vec<half, 4> bv = *reinterpret_cast<const sycl::vec<half, 4>*>(biases + g0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) b[i] = bv[i];
            }
            return;
        }
        #pragma unroll
        for (int i = 0; i < kStep / 32; ++i) {
            if ((i << shift) >= kStep) break;
            s[i] = scales[g0 + i];
            if constexpr (QC == QuantCode::Q4) b[i] = biases[g0 + i];
        }
    }
    // the group of slice ks
    half scale(int ks, int shift) const { return s[(ks * 16) >> shift]; }
    half bias(int ks, int shift) const { return b[(ks * 16) >> shift]; }
};

// Slice `ks` (16 columns) of a lane's step of codes as a DPAS B operand: the weights in f16, pairs of consecutive
// columns a dword. A code under the exponent of 1024 (0x6400) is the f16 1024 + code exactly, so one packed subtract
// gives the code (q4 symmetric: code - 8; q8, biased to unsigned: code), then a packed multiply by the scale (and add
// of the bias): the value rounded once to f16, as the weight dequantized for a GEMM.
template <QuantCode QC>
inline int8_v dequant_slice(const StepCodes<QC>& c, int ks, half scale, half bias) {
    const _Float16 s = sycl::bit_cast<_Float16>(scale);
    const _Float16 b = sycl::bit_cast<_Float16>(bias);
    const h2_v s2{s, s};
    const h2_v b2{b, b};
    int8_v out;
    if constexpr (quant_nibbles(QC)) {
        constexpr _Float16 kOffset = QC == QuantCode::Q4 ? 1024 : 1032;
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            const uint32_t word = c.w[2 * ks + d];  // columns 8 d .. 8 d + 7, the even one in the low nibble
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t pair = (((word >> (8 * i)) & 0xFFu) * 0x1001u) & 0x000F000Fu;  // its two codes
                const h2_v code = __builtin_bit_cast(h2_v, pair | 0x64006400u) - h2_v{kOffset, kOffset};
                out[4 * d + i] = __builtin_bit_cast(int, QC == QuantCode::Q4 ? code * s2 + b2 : code * s2);
            }
        }
    } else {
        constexpr _Float16 kOffset = 1024 + 128;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint32_t word = c.w[4 * ks + d] ^ 0x80808080u;  // four codes plus 128
            const uint32_t lo = (word & 0xFFu) | ((word & 0xFF00u) << 8);
            const uint32_t hi = ((word >> 16) & 0xFFu) | ((word >> 8) & 0xFF0000u);
            const h2_v c0 = __builtin_bit_cast(h2_v, lo | 0x64006400u) - h2_v{kOffset, kOffset};
            const h2_v c1 = __builtin_bit_cast(h2_v, hi | 0x64006400u) - h2_v{kOffset, kOffset};
            out[2 * d] = __builtin_bit_cast(int, c0 * s2);
            out[2 * d + 1] = __builtin_bit_cast(int, c1 * s2);
        }
    }
    return out;
}

// x in f16, as a DPAS A operand's element; sigmoid(x) and silu(x) by the hardware's exponential and reciprocal (a
// few ulps of f32: the gates multiply values in f16 and weights rounded to f16, the silu goes to f16). Members: the
// device code is their only reader.
struct Elem {
    static short half_bits(float x) { return sycl::bit_cast<short>(static_cast<half>(x)); }
    static float sigmoid(float x) { return sycl::native::recip(1.0f + sycl::native::exp(-x)); }
    static float silu(float x) { return x * sigmoid(x); }
};

// SLM helpers (the host pass sees inert stubs): two 8 x 16 f16 tiles at p, element i of lane l = p[i * 16 + l].
inline short16_v slm_read2(const half* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_bit_cast(short16_v, __builtin_IB_simd_block_read_16_local_h((const XS_SLM unsigned short*)p));
#else
    (void)p;
    return short16_v{};
#endif
}
inline short8_v lo8(short16_v x) {
    return __builtin_shufflevector(x, x, 0, 1, 2, 3, 4, 5, 6, 7);
}
inline short8_v hi8(short16_v x) {
    return __builtin_shufflevector(x, x, 8, 9, 10, 11, 12, 13, 14, 15);
}

// ---- gated_up_mix over 1 to 8 rows (theirs: up_mix) ----
// A work-group per 16 columns of d: a sub-group per stream (KS of them splitting K), each lane the up GEMM's output
// feature st * d + its column for the step's rows, silu(a down) formed in its A operand (rows past MR none, past m
// zero). The parts add up in local memory in part order where the work-group's sub-groups then mix the rows: out =
// scale * sum over the streams in order of sigmoid(u) normed.
template <QuantCode QC, int MR, int KS>
struct UpMixKernel {
    const float* down;
    float a;
    QuantWeight w;
    const float* normed;
    float* out;
    int64_t m, d, rank;
    int group_shift;
    float scale;
    sycl::local_accessor<float, 1> slm;  // the parts' sums: [stream][part][8 rows][16 lanes]

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kLanes>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int st = sgid / KS;
        const int part = sgid % KS;
        const int64_t col = static_cast<int64_t>(it.get_group(0)) * kLanes + lane;
        const int64_t feature = st * d + col;
        const int64_t k_len = rank / KS;
        const int64_t k_lo = part * k_len;
        const int64_t groups = rank >> group_shift;
        const uint8_t* codes = w.codes + feature * (quant_nibbles(QC) ? rank / 2 : rank);
        const half* scales = w.scales + feature * groups;
        const half* biases = QC == QuantCode::Q4 ? w.biases + feature * groups : scales;
        float8_v acc = 0.0f;
        for (int64_t kk = k_lo; kk < k_lo + k_len; kk += kStep) {
            StepCodes<QC> c;
            c.load(codes, kk);
            StepScales sc;
            sc.load<QC>(scales, biases, kk, group_shift);
            #pragma unroll
            for (int ks = 0; ks < kStep / kSlice; ++ks) {
                const int64_t k0 = kk + ks * kSlice;
                short8_v av = 0;
                #pragma unroll
                for (int r = 0; r < MR; ++r) {
                    av[r] = Elem::half_bits(r < m ? Elem::silu(a * down[r * rank + k0 + lane]) : 0.0f);
                }
                const int8_v bv = dequant_slice<QC>(c, ks, sc.scale(ks, group_shift), sc.bias(ks, group_shift));
                acc = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, av, bv);
            }
        }
        #pragma unroll
        for (int r = 0; r < MR; ++r) slm[(sgid * kTm + r) * kLanes + lane] = acc[r];
        sycl::group_barrier(it.get_group());
        for (int64_t r = sgid; r < m; r += kStreams * KS) {
            float mix = 0.0f;
            #pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float u = 0.0f;
                #pragma unroll
                for (int p = 0; p < KS; ++p) u += slm[((j * KS + p) * kTm + r) * kLanes + lane];
                mix += normed[(r * kStreams + j) * d + col] * Elem::sigmoid(u);
            }
            out[r * d + col] = mix * scale;
        }
    }
};

template <QuantCode QC, int MR, int KS>
void up_mix_rows_t(sycl::queue& q, const float* down, float a, const QuantWeight& w, const float* normed, float* out,
                   int64_t m, int64_t d, int64_t rank, float scale) {
    using K = UpMixKernel<QC, MR, KS>;
    const int shift = log2_group(w.group);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(kStreams * KS * kTm * kLanes)), h);
        const auto local = static_cast<size_t>(kStreams * KS * kLanes);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(d / kLanes) * local, local),
                          K{down, a, w, normed, out, m, d, rank, shift, scale, slm});
    });
}

// A stream's K in two parts where it is whole steps of codes (rank 256: 8 DPAS a sub-group), else one.
template <QuantCode QC, int MR>
void up_mix_parts(sycl::queue& q, const float* down, float a, const QuantWeight& w, const float* normed, float* out,
                  int64_t m, int64_t d, int64_t rank, float scale) {
    if (rank % (2 * kStep) == 0) return up_mix_rows_t<QC, MR, 2>(q, down, a, w, normed, out, m, d, rank, scale);
    up_mix_rows_t<QC, MR, 1>(q, down, a, w, normed, out, m, d, rank, scale);
}

inline float q4_unit(uint32_t word, int j) {  // 1 + (nibble j of word) / 16
    const uint32_t m = 4 * j <= 19 ? word << (19 - 4 * j) : word >> (4 * j - 19);
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

// Single-row coalesced SIMT gated_up_mix (m == 1, rank a multiple of 256): each sub-group owns one output column across
// all kStreams streams, lanes striding rank in contiguous 16-element chunks (8 bytes of q4 / 16 bytes of q8 per lane =
// 128 / 256 contiguous bytes per sub-group, no SLM, no barrier, 128 registers).
constexpr int kUpSimtSgs = 8;

template <QuantCode QC, bool kSingleStep>
struct UpMixSimt1Kernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr int kChunk = 16;  // columns per lane (inside any group >= 32)
    static constexpr int kWords = Q4 ? 2 : 4;
    static constexpr int64_t kStepCols = kLanes * kChunk;

    const float* down;
    float a;
    QuantWeight w;
    const float* normed;
    float* out;
    int64_t d, rank;
    int group_shift;
    float scale;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kLanes>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t col = static_cast<int64_t>(it.get_group(0)) * kUpSimtSgs + sgid;
        const int64_t cols = kSingleStep ? kStepCols : rank;
        const int64_t groups = cols >> group_shift;
        const int64_t row_bytes = Q4 ? cols / 2 : cols;
        if constexpr (kSingleStep) {
            const int64_t k0 = static_cast<int64_t>(lane) * kChunk;
            const int64_t g = k0 >> group_shift;
            float xv[kChunk];
            const auto* dp = reinterpret_cast<const sycl::vec<float, 4>*>(down + k0);
            float xsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < kChunk / 4; ++i) {
                const sycl::vec<float, 4> v = dp[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s = Elem::silu(a * v[j]);
                    xv[4 * i + j] = s;
                    if constexpr (Q4) xsum += s;
                }
            }
            float mix = 0.0f;
            #pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const int64_t row = st * d + col;
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(w.codes + row * row_bytes +
                                                                                     (Q4 ? k0 / 2 : k0));
                const float sc = static_cast<float>(w.scales[row * groups + g]);
                const float bi = QC == QuantCode::Q4 ? static_cast<float>(w.biases[row * groups + g])
                                                     : (Q4 ? -8.0f * sc : 0.0f);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t u = c[i];
                    if constexpr (Q4) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u >> (8 * j))), xv[4 * i + j], dot);
                    }
                }
                const float part = Q4 ? sycl::fma(16.0f * sc, dot, (bi - 16.0f * sc) * xsum) : sc * dot;
                const float u = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                if (lane == 0) mix += normed[st * d + col] * Elem::sigmoid(u);
            }
            if (lane == 0) out[col] = mix * scale;
            return;
        }
        float acc[kStreams] = {};
        for (int64_t k0 = static_cast<int64_t>(lane) * kChunk; k0 < rank; k0 += kStepCols) {
            const int64_t g = k0 >> group_shift;
            float xv[kChunk];
            const auto* dp = reinterpret_cast<const sycl::vec<float, 4>*>(down + k0);
            float xsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < kChunk / 4; ++i) {
                const sycl::vec<float, 4> v = dp[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s = Elem::silu(a * v[j]);
                    xv[4 * i + j] = s;
                    if constexpr (Q4) xsum += s;
                }
            }
            #pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const int64_t row = st * d + col;
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(w.codes + row * row_bytes +
                                                                                     (Q4 ? k0 / 2 : k0));
                const float sc = static_cast<float>(w.scales[row * groups + g]);
                const float bi = QC == QuantCode::Q4 ? static_cast<float>(w.biases[row * groups + g])
                                                     : (Q4 ? -8.0f * sc : 0.0f);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t u = c[i];
                    if constexpr (Q4) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u >> (8 * j))), xv[4 * i + j], dot);
                    }
                }
                if constexpr (Q4) {
                    acc[st] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum, acc[st]));
                } else {
                    acc[st] = sycl::fma(sc, dot, acc[st]);
                }
            }
        }
        float mix = 0.0f;
        #pragma unroll
        for (int st = 0; st < kStreams; ++st) {
            const float u = sycl::reduce_over_group(sg, acc[st], sycl::plus<float>());
            if (lane == 0) mix += normed[st * d + col] * Elem::sigmoid(u);
        }
        if (lane == 0) out[col] = mix * scale;
    }
};

// Single-row half-subgroup SIMT gated_up_mix (m == 1, rank == 256, d a multiple of 32): lanes 0..7 and 8..15 each
// handle one output column (32 contiguous columns of K = 16 bytes of q4 / 32 bytes of q8 per lane, one exact group),
// processing 2 pairs (4 columns) per sub-group so silu(a * down) runs once per 4 columns and 512 sub-groups cover
// d = 2,048 in a single wave with zero SLM and zero barriers (128 registers).
constexpr int kUpHalfSgs = 8;
constexpr int kUpHalfRc = 2;

template <QuantCode QC>
struct UpMixHalf1Kernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr int kChunk = 32;  // 8 lanes * 32 = 256 columns
    static constexpr int kWords = Q4 ? 4 : 8;

    const float* down;
    float a;
    QuantWeight w;
    const float* normed;
    float* out;
    int64_t d;
    int group_shift;
    float scale;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kLanes>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int hl = lane & 7;
        const int hid = lane >> 3;
        const int64_t col_base =
            (static_cast<int64_t>(it.get_group(0)) * kUpHalfSgs + sgid) * (2 * kUpHalfRc);
        const int64_t k0 = static_cast<int64_t>(hl) * kChunk;
        const int64_t g = k0 >> group_shift;
        const int64_t groups = 256 >> group_shift;
        const int64_t row_bytes = Q4 ? 128 : 256;
        float xv[kChunk];
        const auto* dp = reinterpret_cast<const sycl::vec<float, 4>*>(down + k0);
        float xsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kChunk / 4; ++i) {
            const sycl::vec<float, 4> v = dp[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s = Elem::silu(a * v[j]);
                xv[4 * i + j] = s;
                if constexpr (Q4) xsum += s;
            }
        }
        #pragma unroll
        for (int rc = 0; rc < kUpHalfRc; ++rc) {
            const int64_t col = col_base + 2 * rc + hid;
            float mix = 0.0f;
            #pragma unroll
            for (int st = 0; st < kStreams; ++st) {
                const int64_t row = st * d + col;
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(w.codes + row * row_bytes +
                                                                                     (Q4 ? k0 / 2 : k0));
                const float sc = static_cast<float>(w.scales[row * groups + g]);
                const float bi = QC == QuantCode::Q4 ? static_cast<float>(w.biases[row * groups + g])
                                                     : (Q4 ? -8.0f * sc : 0.0f);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t u = c[i];
                    if constexpr (Q4) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u >> (8 * j))), xv[4 * i + j], dot);
                    }
                }
                float part = Q4 ? sycl::fma(16.0f * sc, dot, (bi - 16.0f * sc) * xsum) : sc * dot;
                part += sycl::permute_group_by_xor(sg, part, 4);
                part += sycl::permute_group_by_xor(sg, part, 2);
                part += sycl::permute_group_by_xor(sg, part, 1);
                if (hl == 0) mix += normed[st * d + col] * Elem::sigmoid(part);
            }
            if (hl == 0) out[col] = mix * scale;
        }
    }
};

template <QuantCode QC>
void up_mix_decode(sycl::queue& q, const float* down, float a, const QuantWeight& w, const float* normed, float* out,
                   int64_t m, int64_t d, int64_t rank, float scale) {
    if (m == 1 && rank == 256 && d % (kUpHalfSgs * 2 * kUpHalfRc) == 0 && aligned(down, 16)) {
        const size_t wgs = static_cast<size_t>(d / (kUpHalfSgs * 2 * kUpHalfRc));
        constexpr size_t local = kUpHalfSgs * kLanes;
        syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                          UpMixHalf1Kernel<QC>{down, a, w, normed, out, d, log2_group(w.group), scale});
        return;
    }
    if (m == 1 && rank % (kLanes * 16) == 0 && aligned(down, 16)) {
        const size_t wgs = static_cast<size_t>(d / kUpSimtSgs);
        constexpr size_t local = kUpSimtSgs * kLanes;
        if (rank == kLanes * 16) {
            syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                              UpMixSimt1Kernel<QC, true>{down, a, w, normed, out, d, rank, log2_group(w.group), scale});
        } else {
            syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                              UpMixSimt1Kernel<QC, false>{down, a, w, normed, out, d, rank, log2_group(w.group),
                                                          scale});
        }
        return;
    }
    if (m == 1) return up_mix_parts<QC, 1>(q, down, a, w, normed, out, m, d, rank, scale);
    if (m == 2) return up_mix_parts<QC, 2>(q, down, a, w, normed, out, m, d, rank, scale);
    if (m <= 4) return up_mix_parts<QC, 4>(q, down, a, w, normed, out, m, d, rank, scale);
    up_mix_parts<QC, 8>(q, down, a, w, normed, out, m, d, rank, scale);
}

// ---- gated_up_mix past kGemvMaxRows rows (theirs: up_mix_rows) ----
// A work-group per 16 columns of d and 64 rows: a sub-group per (stream, 32 rows); its 32 rows of silu's f16 output
// per 16 columns of K by one 2D block load (rows past m read as zero), four DPAS each slice, sigmoid(u) into local
// memory; then every sub-group mixes 8 of the work-group's rows over the streams in order. (A sub-group of 64 rows a
// stream, each code dequantized once for them, took 1.3 times as long.)
constexpr int kRowsSg = 32;     // rows a sub-group (four DPAS tiles)
constexpr int kRowBlocks = 2;   // row blocks a work-group: 4 streams x 2 = 8 sub-groups, 64 rows
constexpr int kRowsWg = kRowsSg * kRowBlocks;

template <QuantCode QC, typename N>
struct UpMixRowsKernel {
    const half* s;  // silu(a down) [m, rank] f16, 64-byte aligned
    QuantWeight w;
    const N* normed;
    float* out;
    int64_t m, d, rank;
    int group_shift;
    float scale;
    sycl::local_accessor<float, 1> slm;  // sigmoid(u): [stream][row block][32 rows][16 lanes]

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kLanes>}; }

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int st = sgid / kRowBlocks;
        const int rb = sgid % kRowBlocks;
        const auto rg = static_cast<int64_t>(it.get_group(0));
        const int64_t col = static_cast<int64_t>(it.get_group(1)) * kLanes + lane;
        const int64_t m0 = rg * kRowsWg + rb * kRowsSg;
        if (m0 < m) {
            const int64_t feature = st * d + col;
            const int64_t groups = rank >> group_shift;
            const uint8_t* codes = w.codes + feature * (quant_nibbles(QC) ? rank / 2 : rank);
            const half* scales = w.scales + feature * groups;
            const half* biases = QC == QuantCode::Q4 ? w.biases + feature * groups : scales;
            const auto base = reinterpret_cast<long>(s);
            const int width = static_cast<int>(rank * 2) - 1;  // s as an [m, rank] f16 surface
            const int height = static_cast<int>(m) - 1;
            float8_v acc[kRowsSg / kTm];
            #pragma unroll
            for (int j = 0; j < kRowsSg / kTm; ++j) acc[j] = 0.0f;
            for (int64_t kk = 0; kk < rank; kk += kStep) {
                StepCodes<QC> c;
                c.load(codes, kk);
                StepScales sc;
                sc.load<QC>(scales, biases, kk, group_shift);
                #pragma unroll
                for (int ks = 0; ks < kStep / kSlice; ++ks) {
                    const int k0 = static_cast<int>(kk) + ks * kSlice;
                    const int8_v bv = dequant_slice<QC>(c, ks, sc.scale(ks, group_shift), sc.bias(ks, group_shift));
                    const ushort32_v a4 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
                        base, width, height, width, int2_v{k0, static_cast<int>(m0)});
                    #pragma unroll
                    for (int j = 0; j < kRowsSg / kTm; ++j) {
                        short8_v av;
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r) av[r] = static_cast<short>(a4[kTm * j + r]);
                        acc[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[j], av, bv);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < kRowsSg / kTm; ++j) {
                #pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    slm[((st * kRowBlocks + rb) * kRowsSg + j * kTm + r) * kLanes + lane] = Elem::sigmoid(acc[j][r]);
                }
            }
        }
        sycl::group_barrier(it.get_group());
        constexpr int kPerSg = kRowsWg / (kStreams * kRowBlocks);
        #pragma unroll
        for (int i = 0; i < kPerSg; ++i) {
            const int rr = sgid * kPerSg + i;
            const int64_t row = rg * kRowsWg + rr;
            if (row >= m) break;
            float mix = 0.0f;
            #pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                const float gate = slm[((j * kRowBlocks + rr / kRowsSg) * kRowsSg + rr % kRowsSg) * kLanes + lane];
                mix += static_cast<float>(normed[(row * kStreams + j) * d + col]) * gate;
            }
            out[row * d + col] = mix * scale;
        }
    }
};

template <QuantCode QC, typename N>
void up_mix_many(sycl::queue& q, const half* s, const QuantWeight& w, const N* normed, float* out, int64_t m,
                 int64_t d, int64_t rank, float scale) {
    using K = UpMixRowsKernel<QC, N>;
    const int shift = log2_group(w.group);
    const auto rgs = static_cast<size_t>(ceil_div(m, kRowsWg));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(kStreams * kRowsWg * kLanes)), h);
        constexpr size_t local = static_cast<size_t>(kStreams * kRowBlocks * kLanes);
        syclex::nd_launch(h, sycl::nd_range<2>({rgs, static_cast<size_t>(d / kLanes) * local}, {1, local}),
                          K{s, w, normed, out, m, d, rank, shift, scale, slm});
    });
}

// ---- gated_down ----
// A work-group per (64 rows, part of K): a sub-group per 16 output features of every quantized part (lanes past a
// part's N read its last row and store nothing). Per step of 128 columns of K the work-group stages its rows of x in
// local memory once, in f16 as DPAS A tiles (rows past m zero), and every sub-group multiplies them by its features'
// codes: x is read from memory once for all the outputs (each sub-group loading its own tiles, the work-group's 17
// read x 17 times through the caches and took longer), and a code is dequantized once for 64 rows (once for 32 took
// 1.25 times as long). With one part of K the sums go to the outputs, else to the scratch's partial rows, added in
// part order by a second launch.
constexpr int kDownRows = 64;
constexpr int kDownSlices = kStep / kSlice;  // A tiles of a step: [slice][64 rows][16 columns]

struct DownParts {
    QuantWeight w[kQuantGemvParts];
    float* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    int64_t offset[kQuantGemvParts];  // the part's first column of a partial row
    int tile_begin[kQuantGemvParts + 1];  // its first sub-group
    int group_shift[kQuantGemvParts];
    int count = 0;
};

template <QuantCode QC, typename X>
struct DownKernel {
    static constexpr int kSlmHalves = kDownSlices * kDownRows * kSlice;
    const X* x;
    DownParts parts;
    float* partials;  // [k parts][m][n_total], or null with one part of K
    int64_t m, k, k_part, n_total;
    sycl::local_accessor<half, 1> slm;  // a step of x: kDownSlices A tiles of kDownRows rows

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kLanes>}; }

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const auto m0 = static_cast<int64_t>(it.get_group(0)) * kDownRows;
        const auto kp = static_cast<int64_t>(it.get_group(1));
        // this sub-group's part (uniform), selected without indexing the argument arrays
        QuantWeight w = parts.w[0];
        float* y = parts.y[0];
        int64_t n = parts.n[0], offset = parts.offset[0];
        int tile = sgid, shift = parts.group_shift[0];
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (j < parts.count && sgid >= parts.tile_begin[j]) {
                w = parts.w[j];
                y = parts.y[j];
                n = parts.n[j];
                offset = parts.offset[j];
                tile = sgid - parts.tile_begin[j];
                shift = parts.group_shift[j];
            }
        }
        const int64_t feature = tile * kLanes + lane;
        const int64_t row = std::min(feature, n - 1);
        const int64_t groups = k >> shift;
        const uint8_t* codes = w.codes + row * (quant_nibbles(QC) ? k / 2 : k);
        const half* scales = w.scales + row * groups;
        const half* biases = QC == QuantCode::Q4 ? w.biases + row * groups : scales;
        half* tiles = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        const auto lid = static_cast<int>(it.get_local_linear_id());
        const auto wg_items = static_cast<int>(it.get_local_range().size());
        float8_v acc[kDownRows / kTm];
        #pragma unroll
        for (int j = 0; j < kDownRows / kTm; ++j) acc[j] = 0.0f;
        const int64_t k_lo = kp * k_part;
        for (int64_t kk = k_lo; kk < k_lo + k_part; kk += kStep) {
            // stage: a work-item per (slice, row) loads its 16 values and stores them as f16
            for (int pair = lid; pair < kDownSlices * kDownRows; pair += wg_items) {
                const int ks = pair / kDownRows, r = pair % kDownRows;
                sycl::vec<half, 16> h16(static_cast<half>(0.0f));
                if (m0 + r < m) {
                    const X* src = x + (m0 + r) * k + kk + ks * kSlice;
                    if constexpr (std::is_same_v<X, half>) {
                        h16 = *reinterpret_cast<const sycl::vec<half, 16>*>(src);
                    } else {
                        #pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const sycl::vec<half, 4> h4 =
                                reinterpret_cast<const sycl::vec<float, 4>*>(src)[v].template convert<half>();
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) h16[4 * v + e] = h4[e];
                        }
                    }
                }
                *reinterpret_cast<sycl::vec<half, 16>*>(tiles + (ks * kDownRows + r) * kSlice) = h16;
            }
            StepCodes<QC> c;
            c.load(codes, kk);
            StepScales sc;
            sc.load<QC>(scales, biases, kk, shift);
            sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int ks = 0; ks < kDownSlices; ++ks) {
                const int8_v bv = dequant_slice<QC>(c, ks, sc.scale(ks, shift), sc.bias(ks, shift));
                #pragma unroll
                for (int j = 0; j < kDownRows / 16; ++j) {
                    const short16_v a2 = slm_read2(tiles + (ks * kDownRows + 16 * j) * kSlice);
                    acc[2 * j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[2 * j], lo8(a2), bv);
                    acc[2 * j + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[2 * j + 1], hi8(a2), bv);
                }
            }
            sycl::group_barrier(it.get_group());
        }
        if (feature >= n) return;
        #pragma unroll
        for (int j = 0; j < kDownRows / kTm; ++j) {
            #pragma unroll
            for (int r = 0; r < kTm; ++r) {
                const int64_t at = m0 + j * kTm + r;
                if (at >= m) break;
                if (partials == nullptr) {
                    y[at * n + feature] = acc[j][r];
                } else {
                    partials[(kp * m + at) * n_total + offset + feature] = acc[j][r];
                }
            }
        }
    }
};

// Parts of K: enough work-groups for the device's Xe-cores (about two 16-SG work-groups per Xe-core of 8 compute
// units), avoiding excessive split-K partial traffic, each part whole steps of codes and at least four of them.
int64_t down_k_parts(int64_t m, int64_t k, int64_t compute_units) {
    const int64_t blocks = ceil_div(m, kDownRows);
    int64_t parts = 1;
    while (blocks * parts * 4 < compute_units && k % (2 * parts * kStep) == 0 && k / (2 * parts) >= 4 * kStep) {
        parts *= 2;
    }
    return parts;
}

template <QuantCode QC, typename X>
void down_t(sycl::queue& q, const X* x, const DownParts& parts, float* partials, int64_t m, int64_t k,
            int64_t k_parts, int64_t n_total) {
    using K = DownKernel<QC, X>;
    const int sgs = parts.tile_begin[parts.count];
    const auto blocks = static_cast<size_t>(ceil_div(m, kDownRows));
    const auto local = static_cast<size_t>(sgs * kLanes);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<half, 1> slm(sycl::range<1>(K::kSlmHalves), h);
        syclex::nd_launch(h, sycl::nd_range<2>({blocks, static_cast<size_t>(k_parts) * local}, {1, local}),
                          K{x, parts, partials, m, k, k / k_parts, n_total, slm});
    });
}

// ---- gated_down's f16 part: y [m, n] = x @ w^T, n <= 16 ----
// A work-group per 32 rows: 16 sub-groups, each a sixteenth of K; per 16 columns 32 rows of x by 2D block loads
// (rows past m zero; f32 rounded to f16) as four DPAS A operands, the weight's 16 columns of each row as the B operand
// (lanes past n its last row); the sixteen parts summed in local memory in sub-group order. Its own launch: in the
// quantized parts' launch its sub-group's code cost every sub-group a fifth more time.
constexpr int kDenseRows = 32;
constexpr int kDenseParts = 16;

template <typename X>
struct DenseKernel {
    const X* x;
    GatedDense dense;
    int64_t m, k;
    sycl::local_accessor<float, 1> slm;  // the parts' sums: [part][32 rows][16 lanes]

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kLanes>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int part = static_cast<int>(sg.get_group_linear_id());
        const auto m0 = static_cast<int64_t>(it.get_group(0)) * kDenseRows;
        const int64_t n = dense.n;
        const half* w = dense.w + std::min<int64_t>(lane, n - 1) * k;
        const int64_t k_len = k / kDenseParts, k_lo = part * k_len;
        const auto base = reinterpret_cast<long>(x);
        const int height = static_cast<int>(m) - 1;
        float8_v acc[kDenseRows / kTm];
        #pragma unroll
        for (int j = 0; j < kDenseRows / kTm; ++j) acc[j] = 0.0f;
        for (int64_t k0 = k_lo; k0 < k_lo + k_len; k0 += kSlice) {
            const int8_v bv = *reinterpret_cast<const int8_v*>(w + k0);
            const int col = static_cast<int>(k0), row = static_cast<int>(m0);
            if constexpr (std::is_same_v<X, half>) {
                const int width = static_cast<int>(k * 2) - 1;
                const ushort32_v a4 =
                    __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(base, width, height, width, int2_v{col, row});
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    short8_v av;
                    #pragma unroll
                    for (int r = 0; r < kTm; ++r) av[r] = static_cast<short>(a4[kTm * j + r]);
                    acc[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[j], av, bv);
                }
            } else {
                const int width = static_cast<int>(k * 4) - 1;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint16_v t = __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, width, height, width,
                                                                                         int2_v{col, row + 16 * h});
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        short8_v av;
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r) av[r] = Elem::half_bits(sycl::bit_cast<float>(t[kTm * j + r]));
                        acc[2 * h + j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[2 * h + j], av, bv);
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < kDenseRows / kTm; ++j) {
            #pragma unroll
            for (int r = 0; r < kTm; ++r) slm[(part * kDenseRows + j * kTm + r) * kLanes + lane] = acc[j][r];
        }
        sycl::group_barrier(it.get_group());
        #pragma unroll
        for (int i = 0; i < kDenseRows / kDenseParts; ++i) {  // sub-group `part` finishes rows part, part + 16
            const int r = part + i * kDenseParts;
            if (m0 + r >= m || lane >= n) continue;
            float sum = 0.0f;
            for (int p = 0; p < kDenseParts; ++p) sum += slm[(p * kDenseRows + r) * kLanes + lane];
            dense.y[(m0 + r) * n + lane] = sum;
        }
    }
};

template <typename X>
void dense_t(sycl::queue& q, const X* x, const GatedDense& dense, int64_t m, int64_t k) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(kDenseParts * kDenseRows * kLanes), h);
        constexpr size_t local = kDenseParts * kLanes;
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(ceil_div(m, kDenseRows)) * local, local),
                          DenseKernel<X>{x, dense, m, k, slm});
    });
}

}  // namespace

bool gated_write_norm_fits(int64_t d, const void* r, const void* y, const void* w, const void* r_out,
                           const void* normed) {
    return d % 8 == 0 && d <= 8192 && aligned(r, 16) && aligned(y, 16) && aligned(w, 16) && aligned(r_out, 16) &&
           aligned(normed, 8);
}

// One work-group per (row, stream) of d / 8 work-items, eight values each kept from the write to the scaling, as
// rms_norm's (theirs, norm_fast: eight work-items per (row, stream) in ESIMD, the combine fused the same way). A
// work-item's values are two runs of four, d / 2 apart, so each store of a sub-group is 256 contiguous bytes (runs of
// eight, 32 bytes a lane, streamed the B60's f32 writes at two thirds of the rate).
template <typename Y>
void gated_write_norm(sycl::queue& q, const float* r, const float* v, const float* y, const float* w, float* r_out,
                      Y* normed, int64_t rows, int64_t s, int64_t d, int64_t w_rows, float scale, float gain,
                      float eps) {
    using V4 = sycl::vec<float, 4>;
    const auto lanes = static_cast<size_t>(d / 8);
    const int64_t half_d = d / 2;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows * s) * lanes, lanes), [=](sycl::nd_item<1> it) {
        const auto row = static_cast<int64_t>(it.get_group(0));  // t * s + stream
        const auto c = static_cast<int64_t>(it.get_local_id(0)) * 4;
        const int64_t at = row * d + c;
        const float* yr = y + row / s * d + c;
        const float gate = gain / (1.0f + sycl::exp(-scale * v[row]));
        const V4 x0 = *reinterpret_cast<const V4*>(r + at) + gate * *reinterpret_cast<const V4*>(yr);
        const V4 x1 = *reinterpret_cast<const V4*>(r + at + half_d) + gate * *reinterpret_cast<const V4*>(yr + half_d);
        *reinterpret_cast<V4*>(r_out + at) = x0;
        *reinterpret_cast<V4*>(r_out + at + half_d) = x1;
        const V4 sq = x0 * x0 + x1 * x1;
        const float part = (sq[0] + sq[1]) + (sq[2] + sq[3]);
        const float sum = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(d) + eps);
        const float* wr = w + row % w_rows * d + c;
        const V4 o0 = x0 * inv * *reinterpret_cast<const V4*>(wr);
        const V4 o1 = x1 * inv * *reinterpret_cast<const V4*>(wr + half_d);
        *reinterpret_cast<sycl::vec<Y, 4>*>(normed + at) = o0.template convert<Y>();
        *reinterpret_cast<sycl::vec<Y, 4>*>(normed + at + half_d) = o1.template convert<Y>();
    });
}

template void gated_write_norm<float>(sycl::queue&, const float*, const float*, const float*, const float*, float*,
                                      float*, int64_t, int64_t, int64_t, int64_t, float, float, float);
template void gated_write_norm<half>(sycl::queue&, const float*, const float*, const float*, const float*, float*,
                                     half*, int64_t, int64_t, int64_t, int64_t, float, float, float);

bool gated_up_mix_fits(int64_t group, int64_t streams, int64_t d, int64_t rank) {
    return (group == 32 || group == 64 || group == 128) && streams == kGatedStreams && d % kLanes == 0 &&
           rank % kStep == 0 && rank >= kStep && rank <= 4 * kStep && rank % group == 0;
}

size_t gated_up_mix_scratch(int64_t m, int64_t rank) {
    return m > kGemvMaxRows ? static_cast<size_t>(m * rank) * sizeof(half) : 0;
}

template <typename N>
void gated_up_mix(sycl::queue& q, Scratch& scratch, const float* down, float a, const QuantWeight& up, const N* normed,
                  float* out, int64_t m, int64_t d, int64_t rank, float scale) {
    XS_CHECK(up.block == nullptr && up.input_scales == nullptr && gated_up_mix_fits(up.group, kGatedStreams, d, rank),
             "gated_up_mix: a weight or shape it does not take");
    if (m <= kGemvMaxRows) {
        if constexpr (std::is_same_v<N, float>) {
            quant_dispatch(up, [&]<QuantCode QC, bool AWQ>() {
                up_mix_decode<QC>(q, down, a, up, normed, out, m, d, rank, scale);
            });
            return;
        }
        fail("gated_up_mix: f16 normed streams over ", m, " rows (past ", kGemvMaxRows, " only)");
    }
    // silu(a down) in f16, the A operand the rows kernel loads by 2D blocks
    auto* s = static_cast<half*>(scratch.get(gated_up_mix_scratch(m, rank)));
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(m * rank)),
                         [=](sycl::id<1> i) { s[i] = static_cast<half>(Elem::silu(a * down[i])); });
    quant_dispatch(up, [&]<QuantCode QC, bool AWQ>() { up_mix_many<QC>(q, s, up, normed, out, m, d, rank, scale); });
}

template void gated_up_mix<float>(sycl::queue&, Scratch&, const float*, float, const QuantWeight&, const float*,
                                  float*, int64_t, int64_t, int64_t, float);
template void gated_up_mix<half>(sycl::queue&, Scratch&, const float*, float, const QuantWeight&, const half*, float*,
                                 int64_t, int64_t, int64_t, float);

bool gated_down_fits(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t k) {
    if (count < 1 || count > kQuantGemvParts || k % kStep != 0) return false;
    if (dense != nullptr && (dense->w == nullptr || dense->n < 1 || dense->n > kLanes || !aligned(dense->w, 32) ||
                             k % (kDenseParts * kSlice) != 0)) {
        return false;
    }
    int64_t n = 0;
    for (int j = 0; j < count; ++j) {
        const QuantWeight& w = parts[j].w;
        if (!quant_gemv_parts_match(w, parts[0].w) || w.input_scales != nullptr || w.codes == nullptr ||
            (w.group != 32 && w.group != 64 && w.group != 128) || k % w.group != 0) {
            return false;
        }
        n += ceil_div(parts[j].n, kLanes) * kLanes;
    }
    return n <= kGatedDownMaxN;
}

// Single-row fused gated_down + inject SIMT kernel (m == 1, count == 1): each of the first ceil(n / 4) work-groups
// computes 4 quantized rows split across 8 sub-groups along K (reduced in local memory, zero global scratch); each of
// the remaining dense.n work-groups computes one f16 inject row over the same x in the same launch. 128 registers.
constexpr int kDown1Rows = 4;
constexpr int kDown1Ks = 8;

template <QuantCode QC, bool kTwoSteps>
struct GatedDown1Kernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr int kChunk = Q4 ? 32 : 16;
    static constexpr int kWords = 4;
    static constexpr int kStride = kLanes * kChunk;
    static constexpr int kDenseStride = kLanes * 8;
    static constexpr int64_t kFixedK = kTwoSteps ? static_cast<int64_t>(kDown1Ks) * 2 * kStride : 0;

    const float* x;
    QuantWeight w;
    float* y;
    int64_t n, k, q4_wgs, k_slice, k_slice_d;
    int group_shift;
    const half* dense_w;  // null: no inject
    float* dense_y;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kLanes>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t kk = kTwoSteps ? kFixedK : k;
        if (wg < q4_wgs) {
            const int64_t row0 = wg * kDown1Rows;
            const int64_t groups = kk >> group_shift;
            const int64_t row_bytes = Q4 ? kk / 2 : kk;
            int64_t rr[kDown1Rows];
            #pragma unroll
            for (int r = 0; r < kDown1Rows; ++r) rr[r] = std::min<int64_t>(row0 + r, n - 1);
            float acc[kDown1Rows] = {};
            const auto step = [&](int64_t k0) {
                const int64_t g = k0 >> group_shift;
                float xv[kChunk];
                const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k0);
                float xsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kChunk / 4; ++i) {
                    const sycl::vec<float, 4> v = xp[i];
                    xv[4 * i + 0] = v[0];
                    xv[4 * i + 1] = v[1];
                    xv[4 * i + 2] = v[2];
                    xv[4 * i + 3] = v[3];
                    if constexpr (Q4) xsum += (v[0] + v[1]) + (v[2] + v[3]);
                }
                #pragma unroll
                for (int r = 0; r < kDown1Rows; ++r) {
                    const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(w.codes + rr[r] * row_bytes +
                                                                                         (Q4 ? k0 / 2 : k0));
                    const float sc = static_cast<float>(w.scales[rr[r] * groups + g]);
                    const float bi = QC == QuantCode::Q4 ? static_cast<float>(w.biases[rr[r] * groups + g])
                                                         : (Q4 ? -8.0f * sc : 0.0f);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kWords; ++i) {
                        const uint32_t u = c[i];
                        if constexpr (Q4) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u >> (8 * j))), xv[4 * i + j],
                                                dot);
                        }
                    }
                    if constexpr (Q4) {
                        acc[r] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum, acc[r]));
                    } else {
                        acc[r] = sycl::fma(sc, dot, acc[r]);
                    }
                }
            };
            if constexpr (kTwoSteps) {
                const int64_t k_lo = static_cast<int64_t>(sgid) * (2 * kStride);
                step(k_lo + static_cast<int64_t>(lane) * kChunk);
                step(k_lo + kStride + static_cast<int64_t>(lane) * kChunk);
            } else {
                const int64_t k_lo = std::min(kk, sgid * k_slice);
                const int64_t k_hi = std::min(kk, k_lo + k_slice);
                for (int64_t k0 = k_lo + static_cast<int64_t>(lane) * kChunk; k0 < k_hi; k0 += kStride) step(k0);
            }
            #pragma unroll
            for (int r = 0; r < kDown1Rows; ++r) {
                const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0) slm[sgid * kDown1Rows + r] = sum;
            }
            sycl::group_barrier(it.get_group());
            if (sgid == 0 && lane < kDown1Rows && row0 + lane < n) {
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < kDown1Ks; ++s) tot += slm[s * kDown1Rows + lane];
                y[row0 + lane] = tot;
            }
            return;
        }
        const int64_t row = wg - q4_wgs;
        const int64_t k_lo =
            kTwoSteps ? static_cast<int64_t>(sgid) * (kFixedK / kDown1Ks) : std::min(kk, sgid * k_slice_d);
        const int64_t k_hi = kTwoSteps ? k_lo + (kFixedK / kDown1Ks) : std::min(kk, k_lo + k_slice_d);
        float acc = 0.0f;
        for (int64_t k0 = k_lo + static_cast<int64_t>(lane) * 8; k0 < k_hi; k0 += kDenseStride) {
            const sycl::vec<float, 8> xv = *reinterpret_cast<const sycl::vec<float, 8>*>(x + k0);
            const sycl::vec<float, 8> wv =
                reinterpret_cast<const sycl::vec<half, 8>*>(dense_w + row * kk + k0)->template convert<float>();
            const sycl::vec<float, 8> p = wv * xv;
            acc += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) slm[sgid] = sum;
        sycl::group_barrier(it.get_group());
        if (sgid == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int s = 0; s < kDown1Ks; ++s) tot += slm[s];
            dense_y[row] = tot;
        }
    }
};

template <QuantCode QC>
void gated_down_1_t(sycl::queue& q, const float* x, const QuantGemvPart& part, const GatedDense* dense, int64_t k) {
    using K0 = GatedDown1Kernel<QC, false>;
    using K2 = GatedDown1Kernel<QC, true>;
    const int64_t q4_wgs = ceil_div(part.n, kDown1Rows);
    const int64_t wgs = q4_wgs + (dense != nullptr ? dense->n : 0);
    const int64_t k_slice = ceil_div(ceil_div(k, kDown1Ks), K0::kStride) * K0::kStride;
    const int64_t k_slice_d = ceil_div(ceil_div(k, kDown1Ks), K0::kDenseStride) * K0::kDenseStride;
    const int shift = log2_group(part.w.group);
    const half* dw = dense != nullptr ? dense->w : nullptr;
    float* dy = dense != nullptr ? dense->y : nullptr;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(kDown1Ks * kDown1Rows), h);
        constexpr size_t local = kDown1Ks * kLanes;
        if (k == K2::kFixedK) {
            syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                              K2{x, part.w, part.y, part.n, k, q4_wgs, k_slice, k_slice_d, shift, dw, dy, slm});
        } else {
            syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                              K0{x, part.w, part.y, part.n, k, q4_wgs, k_slice, k_slice_d, shift, dw, dy, slm});
        }
    });
}

bool gated_down_decode_fits(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t k) {
    if (count != 1 || !gated_down_fits(parts, count, dense, k)) return false;
    const int64_t stride = kLanes * (parts[0].w.q4 ? 32 : 16);
    return k % stride == 0;
}

size_t gated_down_scratch(const QuantGemvPart* parts, int count, const GatedDense* dense, int64_t m, int64_t k,
                          int64_t compute_units) {
    (void)dense;  // its own launch sums in local memory
    if (m == 1) return 0;
    const int64_t k_parts = down_k_parts(m, k, compute_units);
    if (k_parts == 1) return 0;
    int64_t n = 0;
    for (int j = 0; j < count; ++j) n += parts[j].n;
    return static_cast<size_t>(k_parts * m * n) * sizeof(float);
}

template <typename X>
void gated_down(sycl::queue& q, Scratch& scratch, const X* x, const QuantGemvPart* parts, int count,
                const GatedDense* dense, int64_t m, int64_t k, int64_t compute_units) {
    if (m == 1) {
        if constexpr (std::is_same_v<X, float>) {
            XS_CHECK(gated_down_decode_fits(parts, count, dense, k) && aligned(x, 32),
                     "gated_down: single-row launch takes a shape or alignment it does not handle");
            quant_dispatch(parts[0].w, [&]<QuantCode QC, bool AWQ>() { gated_down_1_t<QC>(q, x, parts[0], dense, k); });
            return;
        }
        fail("gated_down: f16 input at m == 1");
    }
    XS_CHECK(gated_down_fits(parts, count, dense, k) && aligned(x, 64),
             "gated_down: weights or a shape it does not take");
    DownParts dp;
    dp.count = count;
    dp.tile_begin[0] = 0;
    int64_t n_total = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        const QuantGemvPart& p = parts[std::min(j, count - 1)];  // unused slots repeat the last part
        dp.w[j] = p.w;
        dp.y[j] = p.y;
        dp.n[j] = p.n;
        dp.offset[j] = n_total;
        dp.group_shift[j] = log2_group(p.w.group);
        dp.tile_begin[j + 1] = dp.tile_begin[j] + (j < count ? static_cast<int>(ceil_div(p.n, kLanes)) : 0);
        if (j < count) n_total += p.n;
    }
    const int64_t k_parts = down_k_parts(m, k, compute_units);
    float* partials =
        k_parts > 1 ? static_cast<float*>(scratch.get(gated_down_scratch(parts, count, dense, m, k, compute_units)))
                    : nullptr;
    quant_dispatch(parts[0].w,
                   [&]<QuantCode QC, bool AWQ>() { down_t<QC>(q, x, dp, partials, m, k, k_parts, n_total); });
    if (dense != nullptr) dense_t(q, x, *dense, m, k);
    if (partials == nullptr) return;
    // y_p[r][c] = the parts of K in order (theirs: hc_sum_silu's sum, without the silu)
    for (int j = 0; j < count; ++j) {
        float* y = parts[j].y;
        const int64_t n = parts[j].n, offset = dp.offset[j];
        syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(m * n)), [=](sycl::id<1> id) {
            const auto i = static_cast<int64_t>(id[0]);
            const int64_t r = i / n, c = i % n;
            float sum = 0.0f;
            for (int64_t p = 0; p < k_parts; ++p) sum += partials[(p * m + r) * n_total + offset + c];
            y[i] = sum;
        });
    }
}

template void gated_down<float>(sycl::queue&, Scratch&, const float*, const QuantGemvPart*, int, const GatedDense*,
                                int64_t, int64_t, int64_t);
template void gated_down<half>(sycl::queue&, Scratch&, const half*, const QuantGemvPart*, int, const GatedDense*,
                               int64_t, int64_t, int64_t);

}  // namespace xs::sycl_be

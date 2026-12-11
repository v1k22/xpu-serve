#pragma once

// The GEMVs' row loops (gemm/sycl_gemv.cpp), which the expert GEMVs over a bank share (moe/sycl_experts.cpp): the
// rows a sub-group takes, and how a lane reads its chunks of a quantized row. Included by .cpp files only, in an
// anonymous namespace as in the file they came from: with internal linkage the device compiler inlines and
// optimizes them into each kernel as it did there (as inline functions of external linkage, the kernels that read
// quantized rows compiled to other code).

#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_launch.h"

namespace xs::sycl_be {

namespace {

// Each sub-group computes kGemvRows output rows for all m <= M x rows; lanes stride K in chunks of 8. With KS > 1
// the work-group's KS sub-groups of a row pair split K and add up in local memory: a few rows (a gate's) then
// still fill the device.
constexpr int kGemvSgPerWg = 8;
constexpr int kGemvRows = 2;

// Quantized GEMV. A sub-group takes R rows; a lane takes a chunk of CB bytes of codes of each (2 * CB q4 or CB q8
// values, inside one group as group >= 32), so the chunk's x loads once for all R rows and its codes decode once for
// all M inputs. Over a chunk dot(w, x) = scale * dot(q, x) + bias * sum(x), a symmetric weight's bias being -8 scale.
// A q4 code q is read from its bits with no int-to-float conversion: in mantissa bits 19..22 of 1.0f it reads
// u = 1 + q / 16, so dot(q, x) = 16 * (dot(u, x) - sum(x)).
constexpr int kQSgPerWg = 8;

// Rows per sub-group and code bytes per lane by format and inputs, measured on the B60: two rows and 16 bytes
// stream the weight at M = 1 (four with AWQ, which scales each x chunk once for all of them); as M grows, smaller
// chunks keep the decoded codes and the accumulators in registers (q4: 8 bytes up to M = 3, four rows at M = 3).
template <bool Q4, int M, bool AWQ = false>
struct QuantGemvShape {
    static constexpr int kRows = (Q4 && M == 3) || (AWQ && M == 1) ? 4 : 2;
    static constexpr int kBytes = Q4 ? (M == 1 ? 16 : M <= 3 ? 8 : 4) : (M <= 2 ? 16 : M <= 4 ? 8 : 4);
};

inline float q4_unit(uint32_t word, int j) {  // 1 + (nibble j of word) / 16
    const uint32_t m = 4 * j <= 19 ? word << (19 - 4 * j) : word >> (4 * j - 19);
    return sycl::bit_cast<float>((m & 0x00780000u) | 0x3F800000u);
}

// acc[r][m] += dequant(row rows[r] of weight_of(r)) . xs[m] over this lane's chunks of columns [k_lo, k_hi) of the
// K = k (k_lo a whole number of chunks). weight_of(r) is row r's weight: one weight for every row (quant_rows_dot),
// or a gated MLP's gate and up (the weights match in format and group; AWQ's input scales are row 0's).
template <QuantCode QC, bool AWQ, int M, int R, int CB, typename WeightOf>
inline void quant_rows_dot_of(const WeightOf& weight_of, const int64_t (&rows)[R], const float* const (&xs)[M],
                              int lane, int64_t k, int64_t k_lo, int64_t k_hi, float (&acc)[R][M]) {
    constexpr bool Q4 = quant_nibbles(QC);
    constexpr int kWords = CB / 4;
    constexpr int kChunk = Q4 ? 2 * CB : CB;
    const QuantWeight& w = weight_of(0);
    const int64_t groups = k / w.group;
    const int64_t row_bytes = Q4 ? k / 2 : k;
    // the group of a column by a shift (a division is emulated, and ran once per chunk); groups are powers of two
    // in every pack, a division otherwise
    const auto group = static_cast<int32_t>(w.group);
    const bool pow2 = (group & (group - 1)) == 0;
    const int shift = sycl::ctz(group);
    for (int64_t k0 = k_lo + static_cast<int64_t>(lane) * kChunk; k0 < k_hi; k0 += kSubGroup * kChunk) {
        const int64_t g = pow2 ? static_cast<int32_t>(k0) >> shift : static_cast<int32_t>(k0) / group;
        if constexpr (M == 1) {
            // Single input row: stream each row's codes straight into FMA without materializing wv[R][kChunk]
            // (at R = 4, kChunk = 32, wv alone would hold 128 floats per lane).
            float xv[kChunk];
            const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xs[0] + k0);
            float xsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < kChunk / 4; ++i) {
                sycl::vec<float, 4> v = xp[i];
                if constexpr (AWQ) {
                    v *= reinterpret_cast<const sycl::vec<float, 4>*>(w.input_scales + k0)[i];
                }
                xv[4 * i + 0] = v[0];
                xv[4 * i + 1] = v[1];
                xv[4 * i + 2] = v[2];
                xv[4 * i + 3] = v[3];
                if constexpr (Q4) xsum += (v[0] + v[1]) + (v[2] + v[3]);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const QuantWeight& wr = weight_of(r);
                const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(wr.codes + rows[r] * row_bytes +
                                                                                     (Q4 ? k0 / 2 : k0));
                const float sc = static_cast<float>(wr.scales[rows[r] * groups + g]);
                const float bi = QC == QuantCode::Q4 ? static_cast<float>(wr.biases[rows[r] * groups + g])
                                                     : (Q4 ? -8.0f * sc : 0.0f);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t u = c[i];
                    if constexpr (Q4) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            dot = sycl::fma(q4_unit(u, j), xv[8 * i + j], dot);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            dot = sycl::fma(static_cast<float>(static_cast<int8_t>(u >> (8 * j))), xv[4 * i + j], dot);
                    }
                }
                if constexpr (Q4) {
                    acc[r][0] = sycl::fma(16.0f * sc, dot, sycl::fma(bi - 16.0f * sc, xsum, acc[r][0]));
                } else {
                    acc[r][0] = sycl::fma(sc, dot, acc[r][0]);
                }
            }
            continue;
        }
        float wv[R][kChunk];
        float s[R];
        float b[R];
        for (int r = 0; r < R; ++r) {
            const QuantWeight& wr = weight_of(r);
            const auto c = *reinterpret_cast<const sycl::vec<uint32_t, kWords>*>(wr.codes + rows[r] * row_bytes +
                                                                                 (Q4 ? k0 / 2 : k0));
            s[r] = static_cast<float>(wr.scales[rows[r] * groups + g]);
            if constexpr (QC == QuantCode::Q4) {
                b[r] = static_cast<float>(wr.biases[rows[r] * groups + g]);
            } else {
                b[r] = Q4 ? -8.0f * s[r] : 0.0f;
            }
            for (int i = 0; i < kWords; ++i) {
                const uint32_t u = c[i];
                if constexpr (Q4) {
                    for (int j = 0; j < 8; ++j)
                        wv[r][8 * i + j] = q4_unit(u, j);
                } else {
                    for (int j = 0; j < 4; ++j)
                        wv[r][4 * i + j] = static_cast<float>(static_cast<int8_t>(u >> (8 * j)));
                }
            }
        }
        for (int mm = 0; mm < M; ++mm) {
            float xv[kChunk];
            const auto* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xs[mm] + k0);
            for (int i = 0; i < kChunk / 4; ++i) {
                sycl::vec<float, 4> v = xp[i];
                if constexpr (AWQ) {  // (x * input_scales) . dequant(w) == x . (dequant(w) * input_scales)
                    v *= reinterpret_cast<const sycl::vec<float, 4>*>(w.input_scales + k0)[i];
                }
                for (int j = 0; j < 4; ++j)
                    xv[4 * i + j] = v[j];
            }
            float xsum = 0.0f;
            if constexpr (Q4) {
                for (int i = 0; i < kChunk; ++i)
                    xsum += xv[i];
            }
            for (int r = 0; r < R; ++r) {
                float dot = 0.0f;
                for (int i = 0; i < kChunk; ++i)
                    dot += wv[r][i] * xv[i];
                if constexpr (Q4) {
                    acc[r][mm] += 16.0f * s[r] * dot + (b[r] - 16.0f * s[r]) * xsum;
                } else {
                    acc[r][mm] += s[r] * dot;
                }
            }
        }
    }
}

template <QuantCode QC, bool AWQ, int M, int R, int CB>
inline void quant_rows_dot(const QuantWeight& w, const int64_t (&rows)[R], const float* const (&xs)[M], int lane,
                           int64_t k, int64_t k_lo, int64_t k_hi, float (&acc)[R][M]) {
    quant_rows_dot_of<QC, AWQ, M, R, CB>([&](int) -> const QuantWeight& { return w; }, rows, xs, lane, k, k_lo, k_hi,
                                         acc);
}

}  // namespace

}  // namespace xs::sycl_be

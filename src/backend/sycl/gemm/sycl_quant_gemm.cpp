// y [M, N] = x [M, K] @ dequant(w)^T on the matrix engines, reading the q8 / q4 weight once and dequantizing it on
// the way: for a few rows (kGemvMaxRows < M <= kQuantGemmMaxRows, quant_gemm), for decode sizes (M <= kGemvMaxRows,
// gemv_quant_xmx: a speculative verify's rows at the cost of one) and for many (quant_gemm_tiled). With few rows the
// matmul is bound by streaming the weight, so its bytes are what counts (the GEMM path instead dequantizes the whole
// weight to f16 first).
//
// Written against the hardware's DPAS and 2D block load directly (IGC builtins, as Intel's own kernels do): the B
// operand of a DPAS holds, per lane, one column of 16 consecutive K values packed in pairs, which is a weight row, so
// each lane dequantizes its own output feature's codes straight into its B register. (joint_matrix cannot build an
// operand from registers: element access on A and B tiles loses the device.) A sub-group owns 32 output features (16
// past 32 rows, whose accumulators would not fit the registers beside two): a lane loads 64 bytes of codes of each of
// its features' rows (64 columns of K at q8, 128 at q4), and per 16 columns of K one 2D block load brings 32 rows of x
// (four 8-row tiles; rows past M read as zero), each tile multiplying every B register.
// A work-group owns those features and splits K between its sub-groups, which add their accumulators in local
// memory at the end: enough sub-groups to keep the memory busy without writing partial sums out (at 50 rows a split
// between work-groups spent as long on them as on the weight). Weights that read the same x can share a launch, each
// taking a run of the work-groups: a launch alone costs as much as streaming about a megabyte.

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

#include <algorithm>
#include <cstdint>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

typedef float float8_u __attribute__((ext_vector_type(8), aligned(4)));  // in memory, at any float's address

constexpr int kSg = 16;
constexpr int kTm = 8;    // rows of x per tile
constexpr int kTk = 16;   // K per DPAS

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline int pack_half2(half lo, half hi) {
    return static_cast<int>(sycl::bit_cast<uint32_t>(sycl::vec<half, 2>(lo, hi)));
}

// q8 codes to f16 two at a time: a code c < 1024 OR'ed under the exponent of 1024 (0x6400) is exactly the f16
// 1024 + c, so one packed subtract recovers it and one packed multiply scales it: a few 32-bit operations per pair
// instead of a conversion, a multiply and a repack per value. `pair` holds the codes in bits 0-9 and 16-25.
inline int dequant_pair(uint32_t pair, _Float16 offset, h2_v scale) {
    const h2_v c = __builtin_bit_cast(h2_v, pair | 0x64006400u) - h2_v{offset, offset};
    return __builtin_bit_cast(int, c * scale);
}


// The same with a bias: c * scale + bias (q4's affine codes; symmetric ones go through dequant_pair, 8 in the
// offset).
inline uint32_t dequant_pair_affine(uint32_t pair, _Float16 offset, h2_v scale, h2_v bias) {
    const h2_v c = __builtin_bit_cast(h2_v, pair | 0x64006400u) - h2_v{offset, offset};
    return __builtin_bit_cast(uint32_t, c * scale + bias);
}

// The weights of one quant_gemm launch and where each one's work-groups start.
template <typename Y>
struct GemmParts {
    QuantWeight w[kQuantGemvParts];
    Y* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    int group_shift[kQuantGemvParts];  // log2(w.group): no 64-bit division in the loop (it is emulated, and slow)
    int64_t wg_begin[kQuantGemvParts + 1];
    int count = 0;
};

template <QuantCode QC, int MT, bool AWQ, typename Y, bool ADD>
struct QuantGemmKernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    // 16-feature columns per sub-group (each lane: kNt output features); past 4 row tiles one, or the accumulators
    // spill (q4 at 7 tiles ran five times slower with two)
    static constexpr int kNt = MT > 4 ? 1 : 2;
    static constexpr int kFeatures = kNt * kSg;
    // Per step a lane loads 64 bytes of each of its features' codes (a cache line of its own row): kStep columns of
    // K (64 at q8, 128 at q4), kSlices DPAS B operands. Every load is a message the sub-group waits for, and a few
    // rows leave it little else to do, so few and large loads are what makes it fast.
    static constexpr int kStep = Q4 ? 128 : 64;
    static constexpr int kSlices = kStep / kTk;
    static constexpr int kBlocks = (MT + 3) / 4;  // 32-row loads of x per slice
    using Codes = sycl::vec<uint32_t, 16>;

    const half* x;
    GemmParts<Y> parts;
    sycl::local_accessor<float, 1> slm;  // every slice's accumulators: [slice][mt][nt][16 lanes][8 rows]
    int64_t m, k, k_slice;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int slice = static_cast<int>(sg.get_group_linear_id());  // this sub-group's share of K
        const int slices = static_cast<int>(sg.get_group_linear_range());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        // this work-group's part (uniform), selected without indexing the argument arrays
        QuantWeight w = parts.w[0];
        Y* y = parts.y[0];
        int64_t n = parts.n[0];
        int group_shift = parts.group_shift[0];
        int64_t begin = 0;
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (j < parts.count && wg >= parts.wg_begin[j]) {
                w = parts.w[j];
                y = parts.y[j];
                n = parts.n[j];
                group_shift = parts.group_shift[j];
                begin = parts.wg_begin[j];
            }
        }
        const int64_t n0 = (wg - begin) * kFeatures;
        const int64_t k_lo = std::min(k, slice * k_slice);
        const int64_t k_hi = std::min(k, k_lo + k_slice);
        const int64_t groups = k / w.group;
        const int64_t row_bytes = Q4 ? k / 2 : k;
        const int x_width = static_cast<int>(k * 2) - 1;  // x as a [M, K] f16 surface
        const int x_height = static_cast<int>(m) - 1;
        const auto x_base = reinterpret_cast<long>(x);
        const uint8_t* codes[kNt];
        const half* scales[kNt];
        const half* biases[kNt];
        for (int nt = 0; nt < kNt; ++nt) {
            const int64_t row = n0 + nt * kSg + lane;  // this lane's output feature
            codes[nt] = w.codes + row * row_bytes;
            scales[nt] = w.scales + row * groups;
            biases[nt] = BIAS ? w.biases + row * groups : nullptr;
        }

        float8_v acc[MT][kNt];
        for (int mt = 0; mt < MT; ++mt) {
            for (int nt = 0; nt < kNt; ++nt) acc[mt][nt] = 0.0f;
        }
        half scale[kNt];
        half bias[kNt];
        int group = -1;  // the group `scale` and `bias` belong to
        for (int64_t kk = k_lo; kk < k_hi; kk += kStep) {
            Codes c[kNt];
            for (int nt = 0; nt < kNt; ++nt) c[nt] = *reinterpret_cast<const Codes*>(codes[nt] + (Q4 ? kk / 2 : kk));
            #pragma unroll
            for (int ks = 0; ks < kSlices; ++ks) {
                const int col = static_cast<int>(kk) + ks * kTk;
                if (const int g = col >> group_shift; g != group) {  // the same for every lane
                    group = g;
                    for (int nt = 0; nt < kNt; ++nt) {
                        scale[nt] = scales[nt][g];
                        if constexpr (BIAS) bias[nt] = biases[nt][g];
                    }
                }
                int8_v b[kNt];
                #pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    if constexpr (Q4) {
                        // 16 columns = 8 bytes = dwords 2 ks, 2 ks + 1; even column in the low nibble. (The packed
                        // trick below measured 2-3x slower here: the compiler's code for it spilled.)
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            const uint32_t word = c[nt][2 * ks + d];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t byte = (word >> (8 * i)) & 0xFF;
                                if constexpr (BIAS) {
                                    b[nt][4 * d + i] =
                                        pack_half2(sycl::fma(static_cast<half>(byte & 0x0F), scale[nt], bias[nt]),
                                                   sycl::fma(static_cast<half>(byte >> 4), scale[nt], bias[nt]));
                                } else {
                                    const auto lo = static_cast<int32_t>(byte & 0x0F) - 8;
                                    const auto hi = static_cast<int32_t>(byte >> 4) - 8;
                                    b[nt][4 * d + i] = pack_half2(static_cast<half>(lo) * scale[nt],
                                                                  static_cast<half>(hi) * scale[nt]);
                                }
                            }
                        }
                    } else {
                        // 16 columns = 16 bytes = dwords 4 ks .. 4 ks + 3; codes biased to unsigned (c + 128)
                        const _Float16 sf = sycl::bit_cast<_Float16>(scale[nt]);
                        const h2_v s2{sf, sf};
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const uint32_t w8 = c[nt][4 * ks + d] ^ 0x80808080u;
                            b[nt][2 * d] = dequant_pair((w8 & 0xFFu) | ((w8 & 0xFF00u) << 8), 1152, s2);
                            b[nt][2 * d + 1] = dequant_pair(((w8 >> 16) & 0xFFu) | ((w8 >> 8) & 0xFF0000u), 1152, s2);
                        }
                    }
                    if constexpr (AWQ) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int64_t at = col + 2 * i;
                            const auto p = sycl::bit_cast<sycl::vec<half, 2>>(static_cast<uint32_t>(b[nt][i]));
                            b[nt][i] = pack_half2(static_cast<half>(static_cast<float>(p[0]) * w.input_scales[at]),
                                                  static_cast<half>(static_cast<float>(p[1]) * w.input_scales[at + 1]));
                        }
                    }
                }
                // x: 32 rows a load (four A operands; rows past M read as zero)
                #pragma unroll
                for (int blk = 0; blk < kBlocks; ++blk) {
                    const ushort32_v a4 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
                        x_base, x_width, x_height, x_width, int2_v{col, blk * 4 * kTm});
                    #pragma unroll
                    for (int j = 0; j < 4 && blk * 4 + j < MT; ++j) {
                        ushort8_v a;
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r) a[r] = a4[kTm * j + r];
                        #pragma unroll
                        for (int nt = 0; nt < kNt; ++nt) {
                            acc[blk * 4 + j][nt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                acc[blk * 4 + j][nt], __builtin_bit_cast(short8_v, a), b[nt]);
                        }
                    }
                }
            }
        }
        // The slices add up in local memory, each one finishing the row tiles mt = slice, slice + slices, ...; a
        // lane stores and loads its eight rows of a tile at once.
        const auto tile = [&](int sl, int mt, int nt) {
            return reinterpret_cast<float8_u*>(&slm[(((sl * MT + mt) * kNt + nt) * kSg + lane) * kTm]);
        };
        for (int mt = 0; mt < MT; ++mt) {
            for (int nt = 0; nt < kNt; ++nt) *tile(slice, mt, nt) = acc[mt][nt];
        }
        sycl::group_barrier(it.get_group());
        for (int mt = slice; mt < MT; mt += slices) {
            for (int nt = 0; nt < kNt; ++nt) {
                float8_v sum = 0.0f;
                for (int s = 0; s < slices; ++s) sum += *tile(s, mt, nt);
                // element r, lane l: y row mt * 8 + r, feature n0 + nt * 16 + l
                for (int r = 0; r < kTm; ++r) {
                    const int64_t row = mt * kTm + r;
                    if (row >= m) break;
                    Y& out = y[row * n + n0 + nt * kSg + lane];
                    out = ADD ? out + static_cast<Y>(sum[r]) : static_cast<Y>(sum[r]);
                }
            }
        }
    }
};

template <QuantCode QC, int MT, bool AWQ, typename Y, bool ADD>
void quant_gemm_t(sycl::queue& q, const half* x, GemmParts<Y> parts, int64_t m, int64_t k, int64_t slices) {
    using K = QuantGemmKernel<QC, MT, AWQ, Y, ADD>;
    const int64_t k_slice = ceil_div(ceil_div(k, slices), 128) * 128;  // whole steps (64 or 128 columns)
    parts.wg_begin[0] = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        parts.wg_begin[j + 1] = parts.wg_begin[j] + (j < parts.count ? parts.n[j] / K::kFeatures : 0);
        parts.group_shift[j] = 0;
        while (j < parts.count && (int64_t{1} << parts.group_shift[j]) < parts.w[j].group) ++parts.group_shift[j];
    }
    const auto wgs = static_cast<size_t>(parts.wg_begin[parts.count]);
    const auto slm_floats = static_cast<size_t>(slices * MT * K::kNt * kTm * kSg);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        const auto local = static_cast<size_t>(slices) * kSg;
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * local, local), K{x, parts, slm, m, k, k_slice});
    });
}

template <QuantCode QC, bool AWQ, typename Y, bool ADD>
void quant_gemm_q(sycl::queue& q, const half* x, const GemmParts<Y>& parts, int64_t m, int64_t k, int64_t slices) {
    const int64_t mt = ceil_div(m, kTm);
    if (mt <= 2) {
        quant_gemm_t<QC, 2, AWQ, Y, ADD>(q, x, parts, m, k, slices);
    } else if (mt <= 4) {
        quant_gemm_t<QC, 4, AWQ, Y, ADD>(q, x, parts, m, k, slices);
    } else if (mt <= 7) {
        quant_gemm_t<QC, 7, AWQ, Y, ADD>(q, x, parts, m, k, slices);
    } else {
        quant_gemm_t<QC, 8, AWQ, Y, ADD>(q, x, parts, m, k, slices);
    }
}

// The GEMV on the matrix engines (gemv_quant_xmx), M <= 8, described for q4. A sub-group owns 16 output features, one
// per lane (the DPAS B operand's columns), and a slice of K. Per step of 256 columns a lane loads its feature's 128
// bytes of codes (whole cache lines) and the step's scales and biases as one vector each: per lane, every load is a row
// of its own, so loading few and wide is what keeps the memory busy (the transposed 2D block loads quant_gemm uses, 32
// bytes a row, and a scale per 16 columns, streamed under half as fast on the Arc Pro B60). Per 16 columns an 8 x 16
// tile of x (one 2D block load, rows past M read as zero) is the A operand, and the codes become the B operand as f16 1
// + q / 1024: a byte holds two codes, and byte * 0x1001 puts them 16 bits apart. The group's scale and bias then apply
// to its sums: with d = x . (1 + q / 1024) and s = sum(x), x . (q scale + bias) = 1024 scale d + (bias - 1024 scale) s
// (a symmetric weight has no biases to load: its bias is -8 scale). x in f16 and s per group come from one small launch
// before (xmx_prep), shared by the weights that read the same x: converting x and summing it (a DPAS by ones) in every
// sub-group was a third of the kernel's arithmetic, and the f32 x twice the bytes a sub-group reads beside the weight.
// Dequantizing every code first cost a fifth more time; the weight as the A operand (lanes along K, as the GEMV reads
// it) reloaded x per DPAS and ran slower, and so did two feature tiles a sub-group (one load of x for both) on an
// integrated GPU. q8 reads a step's 256 bytes of codes and has no bias: its B operands are the codes themselves
// (q8_pair), and x's sums go unread.
constexpr int kXmxStep = 256;  // columns per step

struct XmxParts {  // the weights of one launch, each one's x (f16 [M, K]) and group sums, where its work-groups start
    QuantWeight w[kQuantGemvParts];
    float* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    const half* xh[kQuantGemvParts];
    const float* xs[kQuantGemvParts];
    int64_t wg_begin[kQuantGemvParts + 1];
    int count = 0;
};

}  // namespace

size_t xmx_x_bytes(int64_t m, int64_t k) {
    return (static_cast<size_t>(m * k) * sizeof(half) + 63) / 64 * 64;
}

size_t xmx_prep_bytes(int64_t m, int64_t k, int group) {
    return xmx_x_bytes(m, k) + (static_cast<size_t>(k / group * kTm) * sizeof(float) + 63) / 64 * 64;
}

void xmx_prep(sycl::queue& q, const float* x, const float* in_scales, void* out, int64_t m, int64_t k, int group) {
    auto* xh = static_cast<half*>(out);
    auto* xs = reinterpret_cast<float*>(static_cast<char*>(out) + xmx_x_bytes(m, k));
    // a work-item per group and row: the launch is over in a few microseconds, and a verify step runs hundreds
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(k / group), kTm), [=](sycl::item<2> it) {
        const auto g = static_cast<int64_t>(it[0]);
        const auto r = static_cast<int64_t>(it[1]);
        // The sums must be of the f16 values the kernel multiplies (1024 scale s cancels against d's). Summing the
        // converted value directly, the compiler folds the conversion pair away and sums x itself: an exclusive or
        // with a zero it cannot know keeps the rounding.
        const auto zero = static_cast<uint16_t>(k >> 40);
        float sum = 0.0f;
        if (r < m) {
            for (int c = 0; c < group; ++c) {
                const int64_t col = g * group + c;
                const float v = in_scales != nullptr ? x[r * k + col] * in_scales[col] : x[r * k + col];
                const half h = static_cast<half>(v);
                xh[r * k + col] = h;
                sum += static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(sycl::bit_cast<uint16_t>(h) ^ zero)));
            }
        }
        xs[g * kTm + r] = sum;
    });
}


namespace {

// Two q8 codes (the low two bytes of `two`) as a B operand word: a code plus 128 under the exponent of 1024 is the
// f16 1152 + code, so one packed subtract makes the pair, exact.
inline int q8_pair(uint32_t two) {
    constexpr auto kBias = static_cast<_Float16>(1024 + 128);
    const uint32_t spread = (two | (two << 8)) & 0x00FF00FFu;
    return __builtin_bit_cast(int, __builtin_bit_cast(h2_v, spread ^ 0x64806480u) - h2_v{kBias, kBias});
}

template <int G, QuantCode QC>
struct GemvXmxKernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    static constexpr int kPerGroup = G / kTk;              // DPAS per group
    static constexpr int kScaleWords = kXmxStep / G / 2;   // a step's scales (or biases) in pairs
    static constexpr int kCodeLines = Q4 ? 2 : 4;          // a step's codes in cache lines
    using ScaleVec = sycl::vec<uint32_t, kScaleWords>;
    using GroupSums = sycl::vec<float, kTm>;

    XmxParts parts;
    sycl::local_accessor<float, 1> slm;  // every slice's sums: [slice][8 rows][16 lanes]
    int64_t m, k, k_slice;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    static float scale_at(const ScaleVec& v, int g) {
        return static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(v[g / 2] >> (16 * (g & 1)))));
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int slice = static_cast<int>(sg.get_group_linear_id());
        const int slices = static_cast<int>(sg.get_group_linear_range());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        // this work-group's part (uniform), selected without indexing the argument arrays
        QuantWeight w = parts.w[0];
        float* y = parts.y[0];
        int64_t n = parts.n[0];
        const half* xh = parts.xh[0];
        const float* xs = parts.xs[0];
        int64_t begin = 0;
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (j < parts.count && wg >= parts.wg_begin[j]) {
                w = parts.w[j];
                y = parts.y[j];
                n = parts.n[j];
                xh = parts.xh[j];
                xs = parts.xs[j];
                begin = parts.wg_begin[j];
            }
        }
        const int64_t row = (wg - begin) * kSg + lane;  // this lane's output feature
        const int64_t k_lo = std::min(k, slice * k_slice);
        const int64_t k_hi = std::min(k, k_lo + k_slice);
        const uint8_t* codes = w.codes + row * (Q4 ? k / 2 : k);
        const half* scales = w.scales + row * (k / G);
        const half* biases = BIAS ? w.biases + row * (k / G) : scales;  // only affine codes have them
        const int x_width = static_cast<int>(k * 2) - 1;  // x as an [M, K] f16 surface
        const int x_height = static_cast<int>(m) - 1;
        const auto x_base = reinterpret_cast<long>(xh);
        float8_v acc = 0.0f;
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
                float8_v dot = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < kPerGroup; ++sl) {
                    const int ks = g * kPerGroup + sl;  // 16 columns: code dwords 2 ks, 2 ks + 1
                    const int col = static_cast<int>(kk) + ks * kTk;
                    const short8_v a = __builtin_bit_cast(
                        short8_v, __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(x_base, x_width, x_height, x_width,
                                                                                    int2_v{col, 0}));
                    int8_v bq;
                    if constexpr (Q4) {
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            const uint32_t word = c[ks / 8][(2 * ks + d) % 16];
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t pair = (word >> (8 * i)) & 0xFFu;  // two codes
                                bq[4 * d + i] = static_cast<int>(((pair * 0x1001u) & 0x000F000Fu) | 0x3C003C00u);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            const uint32_t word = c[ks / 4][(4 * ks + d) % 16];
                            bq[2 * d] = q8_pair(word & 0xFFFFu);
                            bq[2 * d + 1] = q8_pair(word >> 16);
                        }
                    }
                    dot = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot, a, bq);
                }
                if constexpr (Q4) {
                    const GroupSums xsum = *reinterpret_cast<const GroupSums*>(xs + (kk / G + g) * kTm);
                    const float sc = scale_at(s, g) * 1024.0f;
                    const float bc = (BIAS ? scale_at(b, g) : -8.0f * scale_at(s, g)) - sc;
                    #pragma unroll
                    for (int r = 0; r < kTm; ++r) acc[r] = sycl::fma(sc, dot[r], sycl::fma(bc, xsum[r], acc[r]));
                } else {
                    const float sc = scale_at(s, g);
                    #pragma unroll
                    for (int r = 0; r < kTm; ++r) acc[r] = sycl::fma(sc, dot[r], acc[r]);
                }
            }
        }
        // The slices add up in local memory; element r of acc at lane l is y[r][row].
        for (int r = 0; r < kTm; ++r) slm[(slice * kTm + r) * kSg + lane] = acc[r];
        sycl::group_barrier(it.get_group());
        if (slice == 0) {
            for (int r = 0; r < kTm && r < m; ++r) {
                float sum = 0.0f;
                for (int s2 = 0; s2 < slices; ++s2) sum += slm[(s2 * kTm + r) * kSg + lane];
                y[r * n + row] = sum;
            }
        }
    }
};

template <int G, QuantCode QC>
void gemv_xmx_t(sycl::queue& q, XmxParts parts, int64_t m, int64_t k, int64_t compute_units) {
    using K = GemvXmxKernel<G, QC>;
    for (int j = 0; j < kQuantGemvParts; ++j)
        parts.wg_begin[j + 1] = parts.wg_begin[j] + (j < parts.count ? parts.n[j] / kSg : 0);
    const int64_t wgs = parts.wg_begin[parts.count];
    // Sub-groups splitting K: about 32 per compute unit, several for each of the device's threads, so that a thread
    // that finishes its slice takes another while the launch lasts (with about one sub-group a thread, the last of
    // them ran beside idle threads). Each slice of K at least four steps: shorter ones cost more to start and to
    // add up than they balance.
    int64_t slices = 1;
    while (slices < kQuantGemmMaxSlices && wgs * slices < 32 * compute_units && k / (slices * 2) >= 4 * kXmxStep)
        slices *= 2;
    const int64_t k_slice = ceil_div(ceil_div(k, slices), kXmxStep) * kXmxStep;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(slices * kTm * kSg)), h);
        const auto local = static_cast<size_t>(slices * kSg);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local), K{parts, slm, m, k, k_slice});
    });
}

// The many-row kernel (quant_gemm_tiled). A work-group owns 64 output features and 512 rows; per step of
// 64 columns its 16 weight tiles (4 feature tiles x 4 slices of 16 columns, each a DPAS B operand) are dequantized once,
// shared out between its sub-groups, into one of two local buffers, and every sub-group multiplies its 64 rows by its
// 32 features from there: dequantizing per sub-group instead spent as long on the arithmetic as on the matrix engines.
// While a step multiplies, the next step's codes are in flight and its tiles are written to the other buffer; one
// barrier per step.
constexpr int kTiledMt = 8;         // row tiles of 8 per sub-group (64 rows)
constexpr int kTiledWm = 8;         // sub-groups across rows: a work-group owns 512 rows (fewer rows per work-group
                                    // left each sub-group more tiles to dequantize, and ran slower at any row count)
constexpr int kTiledNt = 2;         // feature tiles of 16 per sub-group (32 features)
constexpr int kTiledWn = 2;         // sub-groups across features: a work-group owns 64 features
constexpr int kTiledSlices = 4;     // 16-column slices per step
constexpr int kTiledStep = kTiledSlices * kTk;
constexpr int kTiledFeatures = kTiledWn * kTiledNt * kSg;
constexpr int kTiledTiles = kTiledWn * kTiledNt * kTiledSlices;  // B tiles per step
constexpr int kTileWords = 8 * kSg;  // a B tile: 8 dwords per lane, stored [dword][lane]

template <QuantCode QC, bool AWQ, typename Y, bool ADD>
struct QuantGemmTiledKernel {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr int kSgs = kTiledWm * kTiledWn;
    static constexpr int kRows = kTiledWm * kTiledMt * kTm;
    static constexpr int kPerSg = kTiledTiles / kSgs;  // tiles each sub-group dequantizes per step
    static constexpr int kWords = Q4 ? 2 : 4;          // code dwords per lane per tile
    static_assert(kTiledTiles % kSgs == 0, "the tiles of a step split evenly between the sub-groups");

    const half* x;
    QuantWeight w;
    Y* y;
    sycl::local_accessor<uint32_t, 1> slm;  // two buffers of kTiledTiles tiles
    int64_t m, n, k, m_blocks;
    int group_shift;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sm = sgid / kTiledWn;
        const int sn = sgid % kTiledWn;
        const int64_t wg = it.get_group(0);
        const int64_t m0 = (wg % m_blocks) * kRows + sm * kTiledMt * kTm;
        const int64_t wn0 = (wg / m_blocks) * kTiledFeatures;
        const int64_t groups = k / w.group;
        const int64_t row_bytes = Q4 ? k / 2 : k;
        const int x_width = static_cast<int>(k * 2) - 1;  // x as a [M, K] f16 surface
        const int x_height = static_cast<int>(m) - 1;
        const auto x_base = reinterpret_cast<long>(x);
        uint32_t* const tiles = &slm[0];
        // Every loop of fixed count is unrolled: the codes, the accumulators and the tile arrays stay in registers (a
        // loop over a sub-group's tiles left them in scratch memory: 5 to 8 times slower).

        // tile t of a step: feature tile t / kTiledSlices, slice t % kTiledSlices; this sub-group's are sgid + j kSgs
        const auto load_codes = [&](int64_t kk, uint32_t (&c)[kPerSg][kWords]) {
            #pragma unroll
            for (int j = 0; j < kPerSg; ++j) {
                const int t = sgid + j * kSgs;
                const int64_t row = wn0 + (t / kTiledSlices) * kSg + lane;
                const int64_t col = kk + (t % kTiledSlices) * kTk;
                const auto* src = reinterpret_cast<const uint32_t*>(w.codes + row * row_bytes + (Q4 ? col / 2 : col));
                #pragma unroll
                for (int d = 0; d < kWords; ++d) c[j][d] = src[d];
            }
        };
        const auto dequant = [&](int64_t kk, const uint32_t (&c)[kPerSg][kWords], int buf) {
            #pragma unroll
            for (int j = 0; j < kPerSg; ++j) {
                const int t = sgid + j * kSgs;
                const int64_t row = wn0 + (t / kTiledSlices) * kSg + lane;
                const int64_t col = kk + (t % kTiledSlices) * kTk;
                const int64_t g = row * groups + (static_cast<int>(col) >> group_shift);
                const _Float16 sf = sycl::bit_cast<_Float16>(w.scales[g]);
                const h2_v s2{sf, sf};
                uint32_t pairs[8];
                if constexpr (QC == QuantCode::Q4) {  // 16 columns = 2 dwords; even column in the low nibble
                    const _Float16 bf = sycl::bit_cast<_Float16>(w.biases[g]);
                    const h2_v b2{bf, bf};
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t v = c[j][d] >> (8 * i);
                            pairs[4 * d + i] = dequant_pair_affine((v & 0x0Fu) | ((v & 0xF0u) << 12), 1024, s2, b2);
                        }
                    }
                } else if constexpr (QC == QuantCode::Q4Sym) {  // the same codes, read around 8
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t v = c[j][d] >> (8 * i);
                            pairs[4 * d + i] =
                                static_cast<uint32_t>(dequant_pair((v & 0x0Fu) | ((v & 0xF0u) << 12), 1032, s2));
                        }
                    }
                } else {  // 16 columns = 4 dwords; codes biased to unsigned (c + 128)
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const uint32_t w8 = c[j][d] ^ 0x80808080u;
                        pairs[2 * d] = static_cast<uint32_t>(dequant_pair((w8 & 0xFFu) | ((w8 & 0xFF00u) << 8), 1152, s2));
                        pairs[2 * d + 1] =
                            static_cast<uint32_t>(dequant_pair(((w8 >> 16) & 0xFFu) | ((w8 >> 8) & 0xFF0000u), 1152, s2));
                    }
                }
                if constexpr (AWQ) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const auto p = sycl::bit_cast<sycl::vec<half, 2>>(pairs[i]);
                        pairs[i] = static_cast<uint32_t>(
                            pack_half2(static_cast<half>(static_cast<float>(p[0]) * w.input_scales[col + 2 * i]),
                                       static_cast<half>(static_cast<float>(p[1]) * w.input_scales[col + 2 * i + 1])));
                    }
                }
                uint32_t* dst = tiles + (buf * kTiledTiles + t) * kTileWords + lane;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i * kSg] = pairs[i];
            }
        };

        float8_v acc[kTiledMt][kTiledNt];
        #pragma unroll
        for (int mt = 0; mt < kTiledMt; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < kTiledNt; ++nt) acc[mt][nt] = 0.0f;
        }
        uint32_t codes[kPerSg][kWords];
        load_codes(0, codes);
        dequant(0, codes, 0);
        sycl::group_barrier(it.get_group());
        const int64_t steps = k / kTiledStep;
        for (int64_t s = 0; s < steps; ++s) {
            const int64_t kk = s * kTiledStep;
            const int cur = static_cast<int>(s & 1);
            if (s + 1 < steps) load_codes(kk + kTiledStep, codes);
            #pragma unroll
            for (int ks = 0; ks < kTiledSlices; ++ks) {
                int8_v b[kTiledNt];
                #pragma unroll
                for (int nt = 0; nt < kTiledNt; ++nt) {
                    uint32_t* src = tiles + (cur * kTiledTiles + (sn * kTiledNt + nt) * kTiledSlices + ks) * kTileWords;
                    const auto lp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                             sycl::access::decorated::yes>(src);
                    sycl::vec<uint32_t, 8> v;
                    syclex::group_load(sg, lp, v,
                                       syclex::properties{syclex::data_placement_striped, syclex::contiguous_memory,
                                                          syclex::full_group});
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b[nt][i] = static_cast<int>(v[i]);
                }
                #pragma unroll
                for (int m4 = 0; m4 < kTiledMt; m4 += 4) {
                    const int2_v at = {static_cast<int>(kk + ks * kTk), static_cast<int>(m0 + m4 * kTm)};
                    const ushort32_v a4 =
                        __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(x_base, x_width, x_height, x_width, at);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ushort8_v a;
                        #pragma unroll
                        for (int r = 0; r < kTm; ++r) a[r] = a4[kTm * j + r];
                        #pragma unroll
                        for (int nt = 0; nt < kTiledNt; ++nt) {
                            acc[m4 + j][nt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
                                acc[m4 + j][nt], __builtin_bit_cast(short8_v, a), b[nt]);
                        }
                    }
                }
            }
            if (s + 1 < steps) dequant(kk + kTiledStep, codes, cur ^ 1);
            sycl::group_barrier(it.get_group());
        }
        // element r, lane l of acc[mt][nt]: y row m0 + mt * 8 + r, feature wn0 + (sn * 2 + nt) * 16 + l
        #pragma unroll
        for (int mt = 0; mt < kTiledMt; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < kTiledNt; ++nt) {
                #pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const int64_t row = m0 + mt * kTm + r;
                    if (row >= m) break;
                    Y& out = y[row * n + wn0 + (sn * kTiledNt + nt) * kSg + lane];
                    out = ADD ? out + static_cast<Y>(acc[mt][nt][r]) : static_cast<Y>(acc[mt][nt][r]);
                }
            }
        }
    }
};

template <QuantCode QC, bool AWQ, typename Y, bool ADD>
void quant_gemm_tiled_t(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k) {
    using K = QuantGemmTiledKernel<QC, AWQ, Y, ADD>;
    const int64_t m_blocks = ceil_div(m, K::kRows);
    const auto wgs = static_cast<size_t>(m_blocks * (n / kTiledFeatures));
    int shift = 0;
    while ((int64_t{1} << shift) < w.group) ++shift;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(2 * kTiledTiles * kTileWords), h);
        constexpr size_t local = K::kSgs * kSg;
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * local, local), K{x, w, y, slm, m, n, k, m_blocks, shift});
    });
}


}  // namespace

bool block_load_aligned(const void* x) {
    return reinterpret_cast<uintptr_t>(x) % 64 == 0;
}

bool quant_gemm_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w) {
    // 2D block loads of x: rows of at least 64 bytes and a multiple of 16. The codes ([N, K] bytes at q8, [N, K / 2]
    // at q4) are read 64 aligned bytes a lane: a 64-byte aligned base, rows a multiple of 64 bytes
    const bool pow2_group = w.group >= kTk && (w.group & (w.group - 1)) == 0;
    return m > 0 && m <= kQuantGemmMaxRows && n % (2 * kSg) == 0 && k % 128 == 0 && pow2_group &&
           block_load_aligned(w.codes) && k * 2 < (int64_t{1} << 24) && n < (int64_t{1} << 24);
}

int64_t quant_gemm_slices(int64_t m, int64_t n, int64_t k, int64_t compute_units) {
    // Sub-groups streaming the weight, each slice at least 128 columns of K. Up to 32 rows about 16 per compute
    // unit, several for each of the device's threads, as gemv_xmx_t splits K. Past them a sub-group owns half the
    // features and twice the accumulators, which every slice writes out to be added: about 8.
    const int64_t per_unit = m > 32 ? 4 : 16;  // of the sub-groups at 32 features each
    const int64_t blocks = n / (2 * kSg);
    int64_t slices = 1;
    while (slices < kQuantGemmMaxSlices && blocks * slices < compute_units * per_unit && k / (slices * 2) >= 128)
        slices *= 2;
    return slices;
}

template <typename Y>
void quant_gemm(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                int64_t slices, bool add) {
    GemmParts<Y> parts;
    parts.w[0] = w;
    parts.y[0] = y;
    parts.n[0] = n;
    parts.count = 1;
    quant_dispatch(w, [&]<QuantCode QC, bool AWQ>() {
        add ? quant_gemm_q<QC, AWQ, Y, true>(q, x, parts, m, k, slices)
            : quant_gemm_q<QC, AWQ, Y, false>(q, x, parts, m, k, slices);
    });
}

template <typename Y>
void quant_gemm_parts(sycl::queue& q, const half* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                      int64_t slices) {
    XS_CHECK(count >= 1 && count <= kQuantGemvParts, "quant_gemm_parts: ", count, " parts");
    GemmParts<Y> p;
    p.count = count;
    for (int j = 0; j < count; ++j) {
        XS_CHECK(quant_gemm_fits(m, parts[j].n, k, parts[j].w) && quant_gemv_parts_match(parts[j].w, parts[0].w),
                 "quant_gemm_parts: part ", j, " (N ", parts[j].n, ", K ", k, ") does not fit beside the first");
        p.w[j] = parts[j].w;
        p.y[j] = parts[j].y;
        p.n[j] = parts[j].n;
    }
    quant_dispatch(parts[0].w,
                   [&]<QuantCode QC, bool AWQ>() { quant_gemm_q<QC, AWQ, Y, false>(q, x, p, m, k, slices); });
}

bool gemv_quant_xmx_fits(const QuantGemvPart* parts, int count, int64_t k) {
    if (count < 1 || count > kQuantGemvParts || k % kXmxStep != 0 || k * 2 >= (int64_t{1} << 24)) return false;
    const QuantWeight& first = parts[0].w;
    for (int j = 0; j < count; ++j) {
        const QuantWeight& w = parts[j].w;
        // codes and a step's scales and biases read as aligned vectors (each row's start is, given K)
        const bool aligned = block_load_aligned(w.codes) && reinterpret_cast<uintptr_t>(w.scales) % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(w.biases) % 16 == 0;
        if (quant_code(w) != quant_code(first) || (w.group != 32 && w.group != 64 && w.group != 128) ||
            w.group != first.group || (w.input_scales != nullptr) != (first.input_scales != nullptr) ||
            parts[j].n % kSg != 0 || !aligned)
            return false;
    }
    return true;
}

// One prepared x per launch: all the parts share it, unless they carry AWQ input scales, which make each part's x its
// own.
size_t gemv_quant_xmx_scratch(const QuantGemvPart* parts, int count, int64_t m, int64_t k) {
    return (parts[0].w.input_scales != nullptr ? count : 1) * xmx_prep_bytes(m, k, parts[0].w.group);
}

void gemv_quant_xmx(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k,
                    int64_t compute_units, void* scratch) {
    XS_CHECK(m >= 1 && m <= kGemvMaxRows && gemv_quant_xmx_fits(parts, count, k) && block_load_aligned(scratch),
             "gemv_quant_xmx: ", count, " parts of K ", k, " at ", m, " rows do not fit");
    const int group = parts[0].w.group;
    XmxParts p;
    p.count = count;
    for (int j = 0; j < count; ++j) {
        p.w[j] = parts[j].w;
        p.y[j] = parts[j].y;
        p.n[j] = parts[j].n;
        if (j == 0 || parts[j].w.input_scales != nullptr) {
            char* prep = static_cast<char*>(scratch) + j * xmx_prep_bytes(m, k, group);
            xmx_prep(q, x, parts[j].w.input_scales, prep, m, k, group);
            p.xh[j] = reinterpret_cast<const half*>(prep);
            p.xs[j] = reinterpret_cast<const float*>(prep + xmx_x_bytes(m, k));
        } else {
            p.xh[j] = p.xh[0];
            p.xs[j] = p.xs[0];
        }
    }
    p.wg_begin[0] = 0;
    const auto run = [&]<QuantCode QC>() {
        switch (group) {
            case 32: return gemv_xmx_t<32, QC>(q, p, m, k, compute_units);
            case 64: return gemv_xmx_t<64, QC>(q, p, m, k, compute_units);
            default: return gemv_xmx_t<128, QC>(q, p, m, k, compute_units);
        }
    };
    switch (quant_code(parts[0].w)) {
        case QuantCode::Q8: return run.template operator()<QuantCode::Q8>();
        case QuantCode::Q4: return run.template operator()<QuantCode::Q4>();
        case QuantCode::Q4Sym: return run.template operator()<QuantCode::Q4Sym>();
    }
}

bool quant_gemm_tiled_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w) {
    // every 16-column slice in one group; the codes read in dwords
    const bool pow2_group = w.group >= kTk && (w.group & (w.group - 1)) == 0;
    return m > 0 && n % kTiledFeatures == 0 && k % kTiledStep == 0 && pow2_group &&
           reinterpret_cast<uintptr_t>(w.codes) % 16 == 0 && k * 2 < (int64_t{1} << 24) && m < (int64_t{1} << 24);
}

template <typename Y>
void quant_gemm_tiled(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                      bool add) {
    quant_dispatch(w, [&]<QuantCode QC, bool AWQ>() {
        add ? quant_gemm_tiled_t<QC, AWQ, Y, true>(q, x, w, y, m, n, k)
            : quant_gemm_tiled_t<QC, AWQ, Y, false>(q, x, w, y, m, n, k);
    });
}

template void quant_gemm_tiled<float>(sycl::queue&, const half*, const QuantWeight&, float*, int64_t, int64_t, int64_t,
                                      bool);
template void quant_gemm_tiled<half>(sycl::queue&, const half*, const QuantWeight&, half*, int64_t, int64_t, int64_t,
                                     bool);

template void quant_gemm_parts<float>(sycl::queue&, const half*, const QuantPart<float>*, int, int64_t, int64_t,
                                      int64_t);
template void quant_gemm_parts<half>(sycl::queue&, const half*, const QuantPart<half>*, int, int64_t, int64_t, int64_t);
template void quant_gemm<float>(sycl::queue&, const half*, const QuantWeight&, float*, int64_t, int64_t, int64_t,
                                int64_t, bool);
template void quant_gemm<half>(sycl::queue&, const half*, const QuantWeight&, half*, int64_t, int64_t, int64_t,
                               int64_t, bool);

}  // namespace xs::sycl_be

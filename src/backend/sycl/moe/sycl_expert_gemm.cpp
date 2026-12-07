// ExpertMatMul over a pack's q8 / q4 expert bank for many (token, expert) pairs on the matrix engines
// (expert_gemm_quant): a grouped GEMM that reads the bank's codes where they are, with no f16 copy of the bank.
//
// Before the GEMM, four small launches: the pairs counted by expert, one work-group scanning the counts into offsets
// and a table of passes (up to kPassRows rows of one expert each), the pairs placed in expert order, and x gathered in
// that order as f16 (times the AWQ input scales) with each group's sum of it. A work-group owns a pass and kFeatures
// output features: kSgs sub-groups side by side, each the pass's rows (row tiles of 8 by its size: 1, 2 or 4) times
// 16 features (a lane each) over the whole of K, with no local memory and no barrier; they share x's tiles through the
// cache. Per step of 64 bytes of codes a row (128 columns at q4, 64 at q8) a lane loads its feature's codes and its
// groups' scales, the next step's on their way while this one multiplies; each 16 columns one 2D block load brings
// the pass's rows of x.
// The arithmetic keeps decoding to two integer operations a dword (the GEMVs on the matrix engines do the same): the B
// operand holds each code as the f16 1 + code / 1024 (q8: 1 + (code + 128) / 1024), exact, and with xs a group's sum
// of x, x . (code s + b) = 1024 s (x . (1 + code / 1024)) + (b - 1024 s) xs. A group's DPAS products gather apart and
// join the accumulator times 1024 s at its last column; the second term is a DPAS of its own over the groups, 16 a
// time, x's sums and the factors b - 1024 s each as an f16 pair hi + lo. Decoding the weights to f16 in registers
// (a mad a value) cost more at every pair count: the compiler splits each lane's pair of halves and packs them again.
// The B operand's dwords hold the codes as they lie in a dword of the pack (q4: columns i and i + 4 of eight, q8:
// columns i and i + 2 of four); x is gathered with its columns in that order, so the products pair up.
// Each output element is one lane's sum over K in a fixed order, whichever pass its row lands in: the same bits run
// to run (the order of an expert's pairs is not fixed, and does not matter).

#include <algorithm>
#include <cstdint>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/moe/sycl_moe.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kTm = 8;                   // rows of x per DPAS
constexpr int kTk = 16;                  // K per DPAS
constexpr int kMaxMt = 4;                // row tiles of a pass
constexpr int kPassRows = kMaxMt * kTm;  // rows of one expert a pass
constexpr int kSgs = 16;                 // sub-groups of a work-group, 16 features each
constexpr int kFeatures = kSgs * kSg;    // features of a work-group
constexpr int kStepBytes = 64;           // codes of a feature row a step
constexpr int kTail = 32;                // columns of a step past the last whole one (K is a multiple of 32)
constexpr int kPassFields = 3;           // a pass in the table: its expert, its first row, its rows
constexpr int kScanItems = 1024;         // work-items of the grouping's scan

typedef uint32_t codes16_v __attribute__((ext_vector_type(16), aligned(16)));  // a row's 64 bytes of codes
typedef uint32_t codes8_v __attribute__((ext_vector_type(8), aligned(16)));
typedef uint32_t codes4_v __attribute__((ext_vector_type(4), aligned(16)));
typedef float float4_u __attribute__((ext_vector_type(4), aligned(16)));

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// v as an f16 pair hi + lo, to 22 bits. `zero` is a zero the compiler cannot know: without it, it folds the
// conversion of hi back to f32 away and lo comes out zero.
inline void split_half(float v, uint16_t zero, half& hi, half& lo) {
    hi = static_cast<half>(v);
    lo = static_cast<half>(
        v - static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(sycl::bit_cast<uint16_t>(hi) ^ zero))));
}

// Most passes a grouping can make: an expert's rows kPassRows at a time, its last pass the rows left over.
int64_t max_passes(int64_t pairs, int64_t experts) {
    return pairs / kPassRows + std::min(pairs, experts);
}

// x's sums per group of columns as f16 pairs, a row [hi: padded groups | lo: padded groups]: the groups padded with
// zeros to a multiple of 16 and at least 32 (a 2D block load's rows of at least 64 bytes).
int64_t padded_groups(int64_t groups) {
    return std::max<int64_t>(32, (groups + 15) / 16 * 16);
}

// The grouping: counts [E], offsets [E + 1] (a cursor while placing), the pairs in expert order [pairs], the pass
// table (its number, then kPassFields each); then x gathered in f16 [pairs, K] and its sums [pairs, 2 padded groups].
struct Scratch {
    size_t offsets, order, passes, x, sums, bytes;
    Scratch(int64_t pairs, int64_t experts, int64_t k, int64_t group) {
        const auto align = [](size_t v) { return (v + 63) / 64 * 64; };
        offsets = align(static_cast<size_t>(experts) * sizeof(int32_t));
        order = offsets + align(static_cast<size_t>(experts + 1) * sizeof(int32_t));
        passes = order + align(static_cast<size_t>(pairs) * sizeof(int32_t));
        x = passes + align(static_cast<size_t>(1 + max_passes(pairs, experts) * kPassFields) * sizeof(int32_t));
        sums = x + align(static_cast<size_t>(pairs * k) * sizeof(half));
        bytes = sums + align(static_cast<size_t>(pairs * 2 * padded_groups(k / group)) * sizeof(half));
    }
};

// Counts the pairs of each expert (ids outside [0, E) read expert 0).
template <typename I>
void count_experts(sycl::queue& q, const I* idx, int64_t pairs, int64_t experts, int32_t* counts) {
    q.memset(counts, 0, static_cast<size_t>(experts) * sizeof(int32_t));
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(pairs)), [=](sycl::id<1> i) {
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(
            counts[expert_of(idx, static_cast<int64_t>(i[0]), experts)])
            .fetch_add(1);
    });
}

// One work-group: offsets by an exclusive scan of the counts, and the pass table (each expert's passes in expert
// order, the pass count by a second scan).
void scan_experts(sycl::queue& q, const int32_t* counts, int64_t experts, int32_t* offsets, int32_t* passes) {
    syclex::nd_launch(q, sycl::nd_range<1>(kScanItems, kScanItems), [=](sycl::nd_item<1> it) {
        const auto g = it.get_group();
        const auto lid = static_cast<int64_t>(it.get_local_linear_id());
        int32_t row_base = 0, pass_base = 0;
        for (int64_t e0 = 0; e0 < experts; e0 += kScanItems) {
            const int64_t e = e0 + lid;
            const int32_t c = e < experts ? counts[e] : 0;
            const int32_t np = static_cast<int32_t>((c + kPassRows - 1) / kPassRows);
            const int32_t first = row_base + sycl::exclusive_scan_over_group(g, c, sycl::plus<int32_t>());
            const int32_t p0 = pass_base + sycl::exclusive_scan_over_group(g, np, sycl::plus<int32_t>());
            if (e < experts) {
                offsets[e] = first;
                for (int32_t j = 0; j < np; ++j) {
                    int32_t* entry = passes + 1 + (p0 + j) * kPassFields;
                    entry[0] = static_cast<int32_t>(e);
                    entry[1] = first + j * kPassRows;
                    entry[2] = std::min<int32_t>(kPassRows, c - j * kPassRows);
                }
            }
            row_base += sycl::reduce_over_group(g, c, sycl::plus<int32_t>());
            pass_base += sycl::reduce_over_group(g, np, sycl::plus<int32_t>());
        }
        if (lid == 0) {
            offsets[experts] = row_base;
            passes[0] = pass_base;
        }
    });
}

// order[offsets[e] + j] = the pairs of expert e, in no fixed order (each pair's output is computed the same wherever
// it lands); offsets[e] ends at offsets[e + 1], which the main kernel then no longer reads.
template <typename I>
void place_pairs(sycl::queue& q, const I* idx, int64_t pairs, int64_t experts, int32_t* cursor, int32_t* order) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(pairs)), [=](sycl::id<1> i) {
        const auto p = static_cast<int64_t>(i[0]);
        const int32_t pos =
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(cursor[expert_of(idx, p, experts)])
                .fetch_add(1);
        order[pos] = static_cast<int32_t>(p);
    });
}

// xh [pairs, K] f16: row i is x's row of pair order[i] (x [T, K] by its token, or per_slot [T, S, K] by the pair) times
// the AWQ input scales (or null), each 8 columns in a code dword's order (position 2 d + e holds column d + (perm / 2)
// e of its run of `perm`, 8 at q4, 4 at q8); sums [pairs, 2 padded groups]: the f32 sum of each group's f16 values as
// an f16 pair hi + lo (to 22 bits). A work-item per (row, group).
void gather_x(sycl::queue& q, const float* x, const float* in_scales, bool per_slot, int64_t slots,
              const int32_t* order, int64_t pairs, int64_t k, int64_t group, int perm, half* xh, half* sums) {
    const int64_t groups = k / group;
    const int64_t padded = padded_groups(groups);
    syclex::parallel_for(
        q, sycl::range<2>(static_cast<size_t>(pairs), static_cast<size_t>(padded)), [=](sycl::item<2> it) {
            const auto i = static_cast<int64_t>(it[0]);
            const auto g = static_cast<int64_t>(it[1]);
            half* row_sums = sums + i * 2 * padded;
            if (g >= groups) {
                row_sums[g] = row_sums[padded + g] = 0.0f;
                return;
            }
            const int64_t p = order[i];
            const float* src = x + (per_slot ? p : p / slots) * k;
            // The sums must be of the f16 values the kernel multiplies: an exclusive or with a zero the compiler cannot
            // know keeps it from folding the conversion pair away (xmx_prep's way).
            const auto zero = static_cast<uint32_t>(k >> 40);
            float sum = 0.0f;
            for (int64_t col = g * group; col < (g + 1) * group; col += kTk) {
                float v[kTk];
                for (int qd = 0; qd < 4; ++qd) {
                    float4_u f = *reinterpret_cast<const float4_u*>(src + col + 4 * qd);
                    if (in_scales != nullptr) f *= *reinterpret_cast<const float4_u*>(in_scales + col + 4 * qd);
                    for (int j = 0; j < 4; ++j)
                        v[4 * qd + j] = f[j];
                }
                uint8_v h;
                for (int d = 0; d < 8; ++d) {
                    const int c = (2 * d / perm) * perm + d % (perm / 2);
                    h[d] = __builtin_bit_cast(
                               uint32_t, h2_v{static_cast<_Float16>(v[c]), static_cast<_Float16>(v[c + perm / 2])}) ^
                           zero;
                    sum += static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(h[d] & 0xFFFFu))) +
                           static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(h[d] >> 16)));
                }
                *reinterpret_cast<uint8_v*>(xh + i * k + col) = h;
            }
            split_half(sum, static_cast<uint16_t>(zero), row_sums[g], row_sums[padded + g]);
        });
}

template <QuantCode QC, int G>
struct ExpertGemmQuant {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    static constexpr int kCols = Q4 ? 2 * kStepBytes : kStepBytes;  // columns of a whole step

    const half* xh;    // [pairs, K], the pairs in expert order
    const half* sums;  // [pairs, 2 padded groups]
    const uint8_t* codes;
    const half* scales;
    const half* biases;
    const int32_t* order;
    const int32_t* passes;
    float* out;
    int64_t pairs, n, k, blocks;  // blocks: work-groups of a pass (its features kFeatures at a time)
    bool vec_scales;              // a whole step's scales are aligned as a vector: K a multiple of kCols

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    // The B operand of 16 columns of a lane's feature from its code dwords `c` (Q4: two, Q8: four), each code as the
    // f16 1 + code / 1024 (Q8: 1 + (code + 128) / 1024), exact: two integer operations a dword.
    static int8_v operand(const uint32_t* c) {
        int8_v b;
        if constexpr (Q4) {
#pragma unroll
            for (int d = 0; d < 2; ++d) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    b[4 * d + i] = static_cast<int>(((c[d] >> (4 * i)) & 0x000F000Fu) | 0x3C003C00u);
            }
        } else {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                b[2 * d] = static_cast<int>((c[d] & 0x00FF00FFu) ^ 0x3C803C80u);
                b[2 * d + 1] = static_cast<int>(((c[d] >> 8) & 0x00FF00FFu) ^ 0x3C803C80u);
            }
        }
        return b;
    }

    // A step's codes, and the scales of the groups it touches, of a lane's feature.
    template <int COLS>
    struct Weights {
        static constexpr int kWords = (Q4 ? COLS / 2 : COLS) / 4;  // code dwords
        static constexpr int kGroups = COLS >= G ? COLS / G : 1;
        typedef uint16_t Groups __attribute__((ext_vector_type(kGroups)));
        uint32_t c[kWords];
        float sc[kGroups];  // 1024 s
    };

    template <int COLS>
    void load(int64_t row, int64_t kk, Weights<COLS>& w) const {
        using W = Weights<COLS>;
        const uint8_t* src = codes + row * (Q4 ? k / 2 : k) + (Q4 ? kk / 2 : kk);
        if constexpr (W::kWords == 16) {
            const codes16_v v = *reinterpret_cast<const codes16_v*>(src);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                w.c[i] = v[i];
        } else if constexpr (W::kWords == 8) {
            const codes8_v v = *reinterpret_cast<const codes8_v*>(src);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                w.c[i] = v[i];
        } else {
            const codes4_v v = *reinterpret_cast<const codes4_v*>(src);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                w.c[i] = v[i];
        }
        const int64_t at = row * (k / G) + kk / G;
        if (W::kGroups > 1 && vec_scales) {  // the step's groups in one load
            const typename W::Groups sv = *reinterpret_cast<const typename W::Groups*>(scales + at);
#pragma unroll
            for (int g = 0; g < W::kGroups; ++g)
                w.sc[g] = 1024.0f * static_cast<float>(sycl::bit_cast<half>(sv[g]));
        } else {
#pragma unroll
            for (int g = 0; g < W::kGroups; ++g)
                w.sc[g] = 1024.0f * static_cast<float>(scales[at + g]);
        }
    }

    // `rows` (8 t, a multiple of 8) of x's 2D surface `base` (width_m1 + 1 bytes a row, height_m1 + 1 rows) at column
    // `col` from row `first`, as A operands; rows past the surface read as zero.
    template <int MT>
    static void a_tiles(long base, int width_m1, int height_m1, int col, int32_t first, short8_v (&a)[MT]) {
        if constexpr (MT >= 4) {
#pragma unroll
            for (int t4 = 0; t4 < MT / 4; ++t4) {
                const ushort32_v v = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
                    base, width_m1, height_m1, width_m1, int2_v{col, first + 32 * t4});
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    ushort8_v u;
#pragma unroll
                    for (int r = 0; r < kTm; ++r)
                        u[r] = v[kTm * t + r];
                    a[4 * t4 + t] = __builtin_bit_cast(short8_v, u);
                }
            }
        } else if constexpr (MT == 2) {
            const ushort16_v v = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, width_m1, height_m1, width_m1,
                                                                                    int2_v{col, first});
            a[0] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7));
            a[1] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15));
        } else {
            a[0] = __builtin_bit_cast(short8_v, __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                                                    base, width_m1, height_m1, width_m1, int2_v{col, first}));
        }
    }

    // dot[mt] += x's pass rows (from `first`) over columns [kk, kk + COLS) times the codes as 1 + code / 1024; at the
    // end of each group acc[mt] += 1024 s dot[mt] and dot restarts. With xs a group's sum of x,
    // x . (code s + b) = 1024 s (x . (1 + code / 1024)) + (b - 1024 s) xs, whose second term bias() adds.
    template <int MT, int COLS>
    void compute(const Weights<COLS>& w, int32_t first, int64_t kk, float8_v (&dot)[MT], float8_v (&acc)[MT]) const {
        const int width = static_cast<int>(k * 2) - 1;  // x as a [pairs, K] f16 surface
        const int height = static_cast<int>(pairs) - 1;
        const auto base = reinterpret_cast<long>(xh);
#pragma unroll
        for (int sl = 0; sl < COLS / kTk; ++sl) {
            short8_v a[MT];
            a_tiles<MT>(base, width, height, static_cast<int>(kk) + sl * kTk, first, a);
            const int8_v bop = operand(&w.c[sl * (Q4 ? 2 : 4)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                dot[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(dot[mt], a[mt], bop);
            if constexpr (COLS >= G) {
                if ((sl + 1) * kTk % G == 0) {
                    const float sc = w.sc[(sl + 1) * kTk / G - 1];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        acc[mt] = __builtin_elementwise_fma(float8_v(sc), dot[mt], acc[mt]);
                        dot[mt] = 0.0f;
                    }
                }
            }
        }
        if constexpr (COLS < G) {  // a group over several steps: scaled at its last
            if ((kk + COLS) % G == 0) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt] = __builtin_elementwise_fma(float8_v(w.sc[0]), dot[mt], acc[mt]);
                    dot[mt] = 0.0f;
                }
            }
        }
    }

    // acc[mt] += sum over the groups of (b - 1024 s) xs (symmetric q4: b = -8 s; q8: the codes read as
    // 1 + (code + 128) / 1024, so -1152 s xs): sixteen groups a DPAS, both factors as f16 pairs hi + lo (the
    // product of the two lows left out).
    template <int MT>
    void bias(int64_t row, int32_t first, float8_v (&acc)[MT]) const {
        const int64_t groups = k / G;
        const int64_t padded = padded_groups(groups);
        const int width = static_cast<int>(padded * 4) - 1;  // the sums as a [pairs, 2 padded] f16 surface
        const int height = static_cast<int>(pairs) - 1;
        const auto base = reinterpret_cast<long>(sums);
        for (int64_t g0 = 0; g0 < groups; g0 += 16) {
            // the sixteen groups' scales and biases: one load each when they lie whole in the row
            half s16[16], b16[16];
            if (groups % 16 == 0) {
                typedef uint16_t u16x16 __attribute__((ext_vector_type(16)));
                const u16x16 sh = *reinterpret_cast<const u16x16*>(scales + row * groups + g0);
                u16x16 bh = 0;
                if constexpr (BIAS) bh = *reinterpret_cast<const u16x16*>(biases + row * groups + g0);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s16[j] = sycl::bit_cast<half>(sh[j]);
                    b16[j] = sycl::bit_cast<half>(bh[j]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool in = g0 + j < groups;
                    s16[j] = in ? scales[row * groups + g0 + j] : half(0.0f);
                    b16[j] = in && BIAS ? biases[row * groups + g0 + j] : half(0.0f);
                }
            }
            int8_v bhi, blo;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                half h[2], l[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float sf = static_cast<float>(s16[2 * d + e]);
                    const float bc = QC == QuantCode::Q4      ? static_cast<float>(b16[2 * d + e]) - 1024.0f * sf
                                     : QC == QuantCode::Q4Sym ? -1032.0f * sf
                                                              : -1152.0f * sf;
                    split_half(bc, static_cast<uint16_t>(k >> 40), h[e], l[e]);
                }
                bhi[d] = static_cast<int>(sycl::bit_cast<uint16_t>(h[0]) | (sycl::bit_cast<uint16_t>(h[1]) << 16));
                blo[d] = static_cast<int>(sycl::bit_cast<uint16_t>(l[0]) | (sycl::bit_cast<uint16_t>(l[1]) << 16));
            }
            short8_v ahi[MT], alo[MT];
            a_tiles<MT>(base, width, height, static_cast<int>(g0), first, ahi);
            a_tiles<MT>(base, width, height, static_cast<int>(padded + g0), first, alo);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], ahi[mt], bhi);
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], alo[mt], bhi);
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], ahi[mt], blo);
            }
        }
    }

    template <int MT>
    void pass(const sycl::nd_item<1>& it, int64_t expert, int32_t first, int rows) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t n0 = (static_cast<int64_t>(it.get_group(0)) % blocks) * kFeatures + sgid * kSg;
        if (n0 >= n) return;  // a sub-group of its own: no barrier waits for it
        // this lane's row of the bank (features past N read the last one's and are not stored)
        const int64_t row = expert * n + std::min<int64_t>(n0 + lane, n - 1);
        float8_v acc[MT], dot[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[mt] = 0.0f;
            dot[mt] = 0.0f;
        }
        // Whole steps, the next one's weights loading while a step multiplies.
        const int64_t steps = k / kCols;
        if (steps > 0) {
            Weights<kCols> cur;
            load(row, 0, cur);
            for (int64_t s = 0; s < steps; ++s) {
                Weights<kCols> nxt;
                if (s + 1 < steps) load(row, (s + 1) * kCols, nxt);
                compute<MT>(cur, first, s * kCols, dot, acc);
                cur = nxt;
            }
        }
        for (int64_t kk = steps * kCols; kk < k; kk += kTail) {  // the columns past them (K a multiple of kTail)
            Weights<kTail> w;
            load(row, kk, w);
            compute<MT>(w, first, kk, dot, acc);
        }
        bias<MT>(row, first, acc);
        // element r of acc[mt] at lane l: row 8 mt + r of the pass, feature n0 + l
        const int64_t f = n0 + lane;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < kTm; ++r) {
                const int pr = mt * kTm + r;
                if (pr >= rows) break;
                if (f < n) out[static_cast<int64_t>(order[first + pr]) * n + f] = acc[mt][r];
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t p = static_cast<int64_t>(it.get_group(0)) / blocks;
        if (p >= passes[0]) return;  // uniform across the work-group
        const int32_t* entry = passes + 1 + p * kPassFields;
        const int rows = entry[2];
        if (rows <= kTm) {
            pass<1>(it, entry[0], entry[1], rows);
        } else if (rows <= 2 * kTm) {
            pass<2>(it, entry[0], entry[1], rows);
        } else if (rows <= 4 * kTm) {
            pass<4>(it, entry[0], entry[1], rows);
        } else {
            pass<kMaxMt>(it, entry[0], entry[1], rows);
        }
    }
};

template <QuantCode QC, int G>
void expert_gemm_quant_t(sycl::queue& q, const half* xh, const half* sums, const QuantWeight& w, const int32_t* order,
                         const int32_t* passes, float* out, int64_t pairs, int64_t experts, int64_t n, int64_t k) {
    using K = ExpertGemmQuant<QC, G>;
    const int64_t blocks = ceil_div(n, kFeatures);
    const auto wgs = static_cast<size_t>(max_passes(pairs, experts) * blocks);
    syclex::nd_launch(
        q, sycl::nd_range<1>(wgs * kSgs * kSg, kSgs * kSg),
        K{xh, sums, w.codes, w.scales, w.biases, order, passes, out, pairs, n, k, blocks, k % K::kCols == 0});
}

}  // namespace

bool expert_gemm_quant_fits(const QuantWeight& w, int64_t pairs, int64_t experts, int64_t n, int64_t k) {
    // codes read 16 aligned bytes at a time (every row's start is, K being a multiple of 32), x and the AWQ scales
    // 16 at a time; x in f16 by 2D block loads (a surface of K * 2 bytes a row, at most 2^24 of them and of bytes)
    const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
    return w.block == nullptr && (w.group == 32 || w.group == 64 || w.group == 128) && k % w.group == 0 &&
           k % kTail == 0 && n > 0 && experts > 0 && aligned(w.codes, 16) && aligned(w.input_scales, 16) && pairs > 0 &&
           pairs < (int64_t{1} << 24) && k * 2 < (int64_t{1} << 24);
}

size_t expert_gemm_quant_scratch(int64_t pairs, int64_t experts, int64_t k, int64_t group) {
    return Scratch(pairs, experts, k, group).bytes;
}

template <typename I>
void expert_gemm_quant(sycl::queue& q, const float* x, bool per_slot, const QuantWeight& w, const I* idx, float* out,
                       int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k, void* scratch) {
    const int64_t pairs = tokens * slots;
    XS_CHECK(expert_gemm_quant_fits(w, pairs, experts, n, k) && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
                 reinterpret_cast<uintptr_t>(scratch) % 64 == 0,
             "sycl expert_gemm_quant: a ", w.q4 ? "q4" : "q8", " bank [", experts, ", ", n, ", ", k, "] of group ",
             w.group, " at ", pairs, " pairs");
    const Scratch at(pairs, experts, k, w.group);
    char* base = static_cast<char*>(scratch);
    auto* counts = reinterpret_cast<int32_t*>(base);
    auto* offsets = reinterpret_cast<int32_t*>(base + at.offsets);
    auto* order = reinterpret_cast<int32_t*>(base + at.order);
    auto* passes = reinterpret_cast<int32_t*>(base + at.passes);
    auto* xh = reinterpret_cast<half*>(base + at.x);
    auto* sums = reinterpret_cast<half*>(base + at.sums);
    count_experts(q, idx, pairs, experts, counts);
    scan_experts(q, counts, experts, offsets, passes);
    place_pairs(q, idx, pairs, experts, offsets, order);
    gather_x(q, x, w.input_scales, per_slot, slots, order, pairs, k, w.group, w.q4 ? 8 : 4, xh, sums);
    const auto run = [&]<QuantCode QC>() {
        switch (w.group) {
            case 32:
                return expert_gemm_quant_t<QC, 32>(q, xh, sums, w, order, passes, out, pairs, experts, n, k);
            case 64:
                return expert_gemm_quant_t<QC, 64>(q, xh, sums, w, order, passes, out, pairs, experts, n, k);
            default:
                return expert_gemm_quant_t<QC, 128>(q, xh, sums, w, order, passes, out, pairs, experts, n, k);
        }
    };
    switch (quant_code(w)) {
        case QuantCode::Q8:
            return run.template operator()<QuantCode::Q8>();
        case QuantCode::Q4:
            return run.template operator()<QuantCode::Q4>();
        case QuantCode::Q4Sym:
            return run.template operator()<QuantCode::Q4Sym>();
    }
}

template void expert_gemm_quant<int32_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int32_t*, float*,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, void*);
template void expert_gemm_quant<int64_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int64_t*, float*,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, void*);

}  // namespace xs::sycl_be

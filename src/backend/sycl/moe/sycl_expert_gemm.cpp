// ExpertMatMul over a pack's q8 / q4 expert bank for many (token, expert) pairs on the matrix engines
// (expert_gemm_quant): a grouped GEMM that reads the bank's codes where they are, with no f16 copy of the bank.
// moe_block's two GEMMs past kMoeBlockRows rows (moe_gemm) run the same body over its (row, pick) pairs: the shared
// expert's rows as one more expert beside the bank's, gate and up in one launch with silu(gate) * up in its epilogue
// (h in f16 with its group sums, in the pairs' grouped order), and down reading h where it lies and leaving y there for
// the block's combine; the pairs grouped once for both by one work-group (group_pairs). The ideas are Xenithium's
// prefill MoE (src/kernels/moe/moe_rows.cpp, moe_rows_gu.cpp gate_up_both: the GLU epilogue, the list order kept
// between the two GEMMs, a weighted combine; https://github.com/Niluthon/Xenithium, commit ab8e45b, Apache-2.0); the
// code is ours.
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
typedef float float4_unaligned __attribute__((ext_vector_type(4), aligned(4)));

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

// Most passes a grouping can make: an expert's rows pass_rows at a time, its last pass the rows left over.
int64_t max_passes(int64_t pairs, int64_t experts, int32_t pass_rows = kPassRows) {
    return pairs / pass_rows + std::min(pairs, experts);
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

// The pairs grouped as count_experts, scan_experts and place_pairs do, in one work-group of kScanItems with the
// counts and cursors in local memory (no atomics to device memory: one launch for a MoE block's both GEMMs).
// idx [pairs] int32 ids in [0, E); order and place [pairs], the pass table as scan_experts writes it.
void group_pairs(sycl::queue& q, const int32_t* idx, int64_t pairs, int64_t experts, int32_t* order, int32_t* place,
                 int32_t* passes, int32_t pass_rows = kPassRows) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int32_t, 1> counts(sycl::range<1>(static_cast<size_t>(experts)), cgh);
        syclex::nd_launch(cgh, sycl::nd_range<1>(kScanItems, kScanItems), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const auto lid = static_cast<int64_t>(it.get_local_linear_id());
            using LocalRef = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                              sycl::access::address_space::local_space>;
            for (int64_t e = lid; e < experts; e += kScanItems)
                counts[e] = 0;
            sycl::group_barrier(g);
            for (int64_t p = lid; p < pairs; p += kScanItems)
                LocalRef(counts[idx[p]]).fetch_add(1);
            sycl::group_barrier(g);
            int32_t row_base = 0, pass_base = 0;
            for (int64_t e0 = 0; e0 < experts; e0 += kScanItems) {
                const int64_t e = e0 + lid;
                const int32_t c = e < experts ? counts[e] : 0;
                const int32_t np = static_cast<int32_t>((c + pass_rows - 1) / pass_rows);
                const int32_t first = row_base + sycl::exclusive_scan_over_group(g, c, sycl::plus<int32_t>());
                const int32_t p0 = pass_base + sycl::exclusive_scan_over_group(g, np, sycl::plus<int32_t>());
                if (e < experts) {
                    for (int32_t j = 0; j < np; ++j) {
                        int32_t* entry = passes + 1 + (p0 + j) * kPassFields;
                        entry[0] = static_cast<int32_t>(e);
                        entry[1] = first + j * pass_rows;
                        entry[2] = std::min<int32_t>(pass_rows, c - j * pass_rows);
                    }
                }
                row_base += sycl::reduce_over_group(g, c, sycl::plus<int32_t>());
                pass_base += sycl::reduce_over_group(g, np, sycl::plus<int32_t>());
                sycl::group_barrier(g);              // every item has read its count
                if (e < experts) counts[e] = first;  // the expert's cursor
            }
            if (lid == 0) passes[0] = pass_base;
            sycl::group_barrier(g);
            for (int64_t p = lid; p < pairs; p += kScanItems) {
                const int32_t pos = LocalRef(counts[idx[p]]).fetch_add(1);
                order[pos] = static_cast<int32_t>(p);
                place[p] = pos;
            }
        });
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

// Where a lane's feature row lies: expert e's rows of the bank (per_expert a expert, from `offset`), or for e =
// experts (the MoE block's shared expert, moe_gemm) row f of `alt`.
struct ExpertRows {
    QuantWeight bank, alt;
    int64_t experts = 0, per_expert = 0, offset = 0;
};
struct RowRef {
    const uint8_t* codes;
    const half* scales;
    const half* biases;
};

// What a GEMM reads and writes: Plain, expert_gemm_quant's (x gathered with its sums, the outputs scattered to the
// pairs' rows); Glu, moe_gemm's gate_up (gate and up rows by halves of the work-group's sub-groups, h = silu(gate) *
// up in f16 in the grouped order, its columns in the order the down codes lie in a dword, and its sums per group as
// gather_x writes x's); Ordered, moe_gemm's down (x = that h, read where it lies, the outputs in the grouped order).
enum class GemmMode { Plain, Glu, Ordered };

template <QuantCode QC, int G, GemmMode MODE>
struct ExpertGemmQuant {
    static constexpr bool Q4 = quant_nibbles(QC);
    static constexpr bool BIAS = QC == QuantCode::Q4;
    static constexpr bool GLU = MODE == GemmMode::Glu;
    static constexpr int kCols = Q4 ? 2 * kStepBytes : kStepBytes;  // columns of a whole step
    static constexpr int kWgFeatures = GLU ? kFeatures / 2 : kFeatures;  // a Glu work-group's halves share features

    const half* xh;    // [pairs, K], the pairs in expert order
    const half* sums;  // [pairs, 2 padded groups]
    ExpertRows rows;   // Glu: the gate's
    ExpertRows up;     // Glu: the up's
    const int32_t* order;
    const int32_t* passes;
    float* out;   // Plain, Ordered: [pairs, N]
    half* h;      // Glu: [pairs, N]
    half* hsums;  // Glu: h's sums [pairs, 2 padded groups of N]
    // Glu: the up halves' sums [8 sub-groups][kMaxMt 8 rows][16 lanes], then the gate halves' 16 columns' sums of h
    // [8 sub-groups][kPassRows]
    sycl::local_accessor<float, 1> slm;
    int64_t pairs, n, k, blocks;  // blocks: work-groups of a pass (kWgFeatures at a time)
    bool vec_scales;              // a whole step's scales are aligned as a vector: K a multiple of kCols
    int perm;                     // Glu: the down codes' run (8 at q4, 4 at q8)

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    static RowRef row_ref(const ExpertRows& r, int64_t expert, int64_t f, int64_t k) {
        const bool alt = expert >= r.experts;
        const QuantWeight& w = alt ? r.alt : r.bank;
        const int64_t row = alt ? f : expert * r.per_expert + r.offset + f;
        const half* scales = w.scales + row * (k / G);
        return {w.codes + row * (Q4 ? k / 2 : k), scales, BIAS ? w.biases + row * (k / G) : scales};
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
    void load(const RowRef& rr, int64_t kk, Weights<COLS>& w) const {
        using W = Weights<COLS>;
        const uint8_t* src = rr.codes + (Q4 ? kk / 2 : kk);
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
        const half* scales = rr.scales + kk / G;
        if (W::kGroups > 1 && vec_scales) {  // the step's groups in one load
            const typename W::Groups sv = *reinterpret_cast<const typename W::Groups*>(scales);
#pragma unroll
            for (int g = 0; g < W::kGroups; ++g)
                w.sc[g] = 1024.0f * static_cast<float>(sycl::bit_cast<half>(sv[g]));
        } else {
#pragma unroll
            for (int g = 0; g < W::kGroups; ++g)
                w.sc[g] = 1024.0f * static_cast<float>(scales[g]);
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

    // x's sums of groups [g0, g0 + 16) of the 8 rows of each tile from `first`, hi and lo, as A operands (lane l:
    // group g0 + l): 2D block loads of the sums surface.
    template <int MT>
    void sum_tiles(int32_t first, int64_t g0, short8_v (&ahi)[MT], short8_v (&alo)[MT]) const {
        const int64_t padded = padded_groups(k / G);
        const int width = static_cast<int>(padded * 4) - 1;  // the sums as a [pairs, 2 padded] f16 surface
        const int height = static_cast<int>(pairs) - 1;
        const auto base = reinterpret_cast<long>(sums);
        a_tiles<MT>(base, width, height, static_cast<int>(g0), first, ahi);
        a_tiles<MT>(base, width, height, static_cast<int>(padded + g0), first, alo);
    }

    // acc[mt] += sum over the groups of (b - 1024 s) xs (symmetric q4: b = -8 s; q8: the codes read as
    // 1 + (code + 128) / 1024, so -1152 s xs): sixteen groups a DPAS, both factors as f16 pairs hi + lo (the
    // product of the two lows left out).
    template <int MT>
    void bias(const RowRef& rr, int32_t first, float8_v (&acc)[MT]) const {
        const int64_t groups = k / G;
        for (int64_t g0 = 0; g0 < groups; g0 += 16) {
            // the sixteen groups' scales and biases: one load each when they lie whole in the row
            half s16[16], b16[16];
            if (groups % 16 == 0) {
                typedef uint16_t u16x16 __attribute__((ext_vector_type(16)));
                const u16x16 sh = *reinterpret_cast<const u16x16*>(rr.scales + g0);
                u16x16 bh = 0;
                if constexpr (BIAS) bh = *reinterpret_cast<const u16x16*>(rr.biases + g0);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s16[j] = sycl::bit_cast<half>(sh[j]);
                    b16[j] = sycl::bit_cast<half>(bh[j]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const bool in = g0 + j < groups;
                    s16[j] = in ? rr.scales[g0 + j] : half(0.0f);
                    b16[j] = in && BIAS ? rr.biases[g0 + j] : half(0.0f);
                }
            }
            int8_v bhi, blo;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                half hh[2], ll[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float sf = static_cast<float>(s16[2 * d + e]);
                    const float bc = QC == QuantCode::Q4      ? static_cast<float>(b16[2 * d + e]) - 1024.0f * sf
                                     : QC == QuantCode::Q4Sym ? -1032.0f * sf
                                                              : -1152.0f * sf;
                    split_half(bc, static_cast<uint16_t>(k >> 40), hh[e], ll[e]);
                }
                bhi[d] = static_cast<int>(sycl::bit_cast<uint16_t>(hh[0]) | (sycl::bit_cast<uint16_t>(hh[1]) << 16));
                blo[d] = static_cast<int>(sycl::bit_cast<uint16_t>(ll[0]) | (sycl::bit_cast<uint16_t>(ll[1]) << 16));
            }
            short8_v ahi[MT], alo[MT];
            sum_tiles<MT>(first, g0, ahi, alo);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], ahi[mt], bhi);
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], alo[mt], bhi);
                acc[mt] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[mt], ahi[mt], blo);
            }
        }
    }

    // acc[mt] (row 8 mt + r of the pass at element r) = the pass's rows of x times feature row `rr` over the whole K.
    template <int MT>
    void gemm(const RowRef& rr, int32_t first, float8_v (&acc)[MT]) const {
        float8_v dot[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[mt] = 0.0f;
            dot[mt] = 0.0f;
        }
        // Whole steps, the next one's weights loading while a step multiplies.
        const int64_t steps = k / kCols;
        if (steps > 0) {
            Weights<kCols> cur;
            load(rr, 0, cur);
            for (int64_t s = 0; s < steps; ++s) {
                Weights<kCols> nxt;
                if (s + 1 < steps) load(rr, (s + 1) * kCols, nxt);
                compute<MT>(cur, first, s * kCols, dot, acc);
                cur = nxt;
            }
        }
        for (int64_t kk = steps * kCols; kk < k; kk += kTail) {  // the columns past them (K a multiple of kTail)
            Weights<kTail> w;
            load(rr, kk, w);
            compute<MT>(w, first, kk, dot, acc);
        }
        bias<MT>(rr, first, acc);
    }

    template <int MT>
    void pass(const sycl::nd_item<1>& it, int64_t expert, int32_t first, int rows_in) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        if constexpr (GLU) {
            // sub-groups [0, kSgs / 2): gate features n0 + lane, the others the same features' up; every sub-group
            // runs to the barrier (N a multiple of kWgFeatures)
            const int half_id = sgid % (kSgs / 2);
            const bool is_up = sgid >= kSgs / 2;
            const int64_t n0 = block * kWgFeatures + half_id * kSg;
            const int64_t f = n0 + lane;
            float8_v acc[MT];
            gemm<MT>(row_ref(is_up ? up : rows, expert, f, k), first, acc);
            if (is_up) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int r = 0; r < kTm; ++r)
                        slm[((half_id * kMaxMt + mt) * kTm + r) * kSg + lane] = acc[mt][r];
                }
            }
            sycl::group_barrier(it.get_group());
            // h's column f at its place in a run of `perm` as the down codes lie in a dword (gather_x's order), and
            // the 16 columns' sums of its f16 values per row into local memory
            constexpr int kSums = kSgs / 2 * kMaxMt * kTm * kSg;  // where they start
            const auto zero = static_cast<uint16_t>(k >> 40);
            if (!is_up) {
                const int64_t j = f % perm, run = perm / 2;
                const int64_t at = f - j + 2 * (j % run) + j / run;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int r = 0; r < kTm; ++r) {
                        const int pr = mt * kTm + r;
                        if (pr >= rows_in) break;  // uniform across the work-group
                        const float g = acc[mt][r];
                        const float u = slm[((half_id * kMaxMt + mt) * kTm + r) * kSg + lane];
                        const half hv = static_cast<half>(g / (1.0f + sycl::exp(-g)) * u);
                        h[(first + pr) * n + at] = hv;
                        const float v = static_cast<float>(
                            sycl::bit_cast<half>(static_cast<uint16_t>(sycl::bit_cast<uint16_t>(hv) ^ zero)));
                        const float sum16 = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) slm[kSums + half_id * kPassRows + pr] = sum16;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            // sub-group gi: group gi of the work-group's features, its 16 columns' sums added in column order, as f16
            // hi + lo into h's sums surface (gather_x's form), a pass row a lane
            constexpr int kWgGroups = kWgFeatures / G;
            if (sgid < kWgGroups) {
                const int64_t padded = padded_groups(n / G);
                const int64_t g = block * kWgGroups + sgid;
                for (int pr = lane; pr < rows_in; pr += kSg) {
                    float total = 0.0f;
#pragma unroll
                    for (int j = 0; j < G / kSg; ++j)
                        total += slm[kSums + (sgid * (G / kSg) + j) * kPassRows + pr];
                    half* row_sums = hsums + (first + pr) * 2 * padded;
                    split_half(total, zero, row_sums[g], row_sums[padded + g]);
                }
            } else if (sgid == kWgGroups && block == 0) {  // the padding groups zero (bias() reads whole tiles)
                const int64_t groups = n / G, padded = padded_groups(groups);
                for (int pr = lane; pr < rows_in; pr += kSg) {
                    half* row_sums = hsums + (first + pr) * 2 * padded;
                    for (int64_t g = groups; g < padded; ++g)
                        row_sums[g] = row_sums[padded + g] = half(0.0f);
                }
            }
            return;
        } else {
            const int64_t n0 = block * kWgFeatures + sgid * kSg;
            if (n0 >= n) return;  // a sub-group of its own: no barrier waits for it
            // this lane's row (features past N read the last one's and are not stored)
            const int64_t f = n0 + lane;
            float8_v acc[MT];
            gemm<MT>(row_ref(rows, expert, std::min<int64_t>(f, n - 1), k), first, acc);
            // element r of acc[mt] at lane l: row 8 mt + r of the pass, feature n0 + l
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const int pr = mt * kTm + r;
                    if (pr >= rows_in) break;
                    const int64_t row = MODE == GemmMode::Ordered ? first + pr : order[first + pr];
                    if (f < n) out[row * n + f] = acc[mt][r];
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t p = static_cast<int64_t>(it.get_group(0)) / blocks;
        if (p >= passes[0]) return;  // uniform across the work-group
        const int32_t* entry = passes + 1 + p * kPassFields;
        const int rows_in = entry[2];
        if (rows_in <= kTm) {
            pass<1>(it, entry[0], entry[1], rows_in);
        } else if (rows_in <= 2 * kTm) {
            pass<2>(it, entry[0], entry[1], rows_in);
        } else {
            pass<kMaxMt>(it, entry[0], entry[1], rows_in);
        }
    }
};

template <QuantCode QC, int G, GemmMode MODE>
void expert_gemm_quant_t(sycl::queue& q, const half* xh, const half* sums, const ExpertRows& rows, const ExpertRows& up,
                         const int32_t* order, const int32_t* passes, float* out, half* h, half* hsums, int64_t pairs,
                         int64_t experts, int64_t n, int64_t k, int perm) {
    using K = ExpertGemmQuant<QC, G, MODE>;
    const int64_t blocks = ceil_div(n, K::kWgFeatures);
    const auto wgs = static_cast<size_t>(max_passes(pairs, experts) * blocks);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(
            sycl::range<1>(MODE == GemmMode::Glu ? static_cast<size_t>(kSgs / 2 * (kMaxMt * kTm * kSg + kPassRows))
                                                 : 1),
            cgh);
        syclex::nd_launch(
            cgh, sycl::nd_range<1>(wgs * kSgs * kSg, kSgs * kSg),
            K{xh, sums, rows, up, order, passes, out, h, hsums, slm, pairs, n, k, blocks, k % K::kCols == 0, perm});
    });
}

// Calls f.template operator()<QC, G>() for w's codes and group (32, 64 or 128).
template <typename F>
void gemm_dispatch(const QuantWeight& w, F&& f) {
    const auto by_group = [&]<QuantCode QC>() {
        switch (w.group) {
            case 32:
                return f.template operator()<QC, 32>();
            case 64:
                return f.template operator()<QC, 64>();
            default:
                return f.template operator()<QC, 128>();
        }
    };
    switch (quant_code(w)) {
        case QuantCode::Q8:
            return by_group.template operator()<QuantCode::Q8>();
        case QuantCode::Q4:
            return by_group.template operator()<QuantCode::Q4>();
        case QuantCode::Q4Sym:
            return by_group.template operator()<QuantCode::Q4Sym>();
    }
}

// moe_gemm's scratch: the grouping of expert_gemm_quant (x gathered in f16 with its sums), each pair's place in the
// grouped order, h [pairs, I] f16 with its 16 columns' sums [pairs, I / 16], y [pairs, H].
struct MoeScratch {
    Scratch group;
    size_t place, h, hsum, y, bytes;
    MoeScratch(const MoeBlockWeights& w, int64_t pairs) : group(pairs, w.experts + 1, w.hidden, w.gate_up.group) {
        const auto align = [](size_t v) { return (v + 63) / 64 * 64; };
        const auto p = static_cast<size_t>(pairs);
        place = group.bytes;
        h = place + align(p * sizeof(int32_t));
        hsum = h + align(p * static_cast<size_t>(w.inter) * sizeof(half));
        y = hsum + align(p * 2 * static_cast<size_t>(padded_groups(w.inter / w.gate_up.group)) * sizeof(half));
        bytes = y + align(p * static_cast<size_t>(w.hidden) * sizeof(float));
    }
};

// ---- Opt-in W4A8 prefill MoE (s8 x s4 DPAS over in-place q4 expert banks, fused int8 h epilogue) ----

bool moe_w4a8_fits(const MoeBlockWeights& w) {
    // Group 32 keeps the f16 expert GEMM (four times as many scale/bias folds per K column).
    return w.gate_up.q4 && w.down.q4 && w.gate_up.block == nullptr && w.down.block == nullptr &&
           w.hidden % 128 == 0 && w.inter % 128 == 0 && (w.gate_up.group == 64 || w.gate_up.group == 128);
}

int32_t moe_a8_pass_rows(int64_t pairs, int64_t experts) {
    return pairs > experts * 36 ? 128 : 64;
}

struct MoeScratchA8 {
    size_t order, passes, xq, x_scales, x_sums, place, hq, h_scales, h_sums, y, bytes;
    int32_t pass_rows;
    int64_t pairs_pad;
    MoeScratchA8(const MoeBlockWeights& w, int64_t pairs)
        : pass_rows(moe_a8_pass_rows(pairs, w.experts + 1)), pairs_pad(pairs + pass_rows) {
        const auto align = [](size_t v) { return (v + 63) / 64 * 64; };
        const auto p = static_cast<size_t>(pairs);
        const auto pp = static_cast<size_t>(pairs_pad);
        const auto g_h = static_cast<size_t>(w.hidden / w.gate_up.group);
        const auto g_i = static_cast<size_t>(w.inter / w.gate_up.group);
        order = 0;
        passes = align(p * sizeof(int32_t));
        xq = passes + align(static_cast<size_t>(1 + max_passes(pairs, w.experts + 1, pass_rows) * kPassFields) *
                            sizeof(int32_t));
        x_scales = xq + align(p * static_cast<size_t>(w.hidden));
        x_sums = x_scales + align(g_h * pp * sizeof(float));
        place = x_sums + align(g_h * pp * sizeof(float));
        hq = place + align(p * sizeof(int32_t));
        h_scales = hq + align(p * static_cast<size_t>(w.inter));
        h_sums = h_scales + align(g_i * pp * sizeof(float));
        y = h_sums + align(g_i * pp * sizeof(float));
        bytes = y + align(p * static_cast<size_t>(w.hidden) * sizeof(float));
    }
};

constexpr int kQuantA8Sgs = 8;

template <int G>
struct GatherXA8Kernel {
    const float* x;
    const int32_t* order;
    int8_t* xq;
    float* x_scales;  // [groups, pairs_pad]
    float* x_sums;    // [groups, pairs_pad]
    int64_t slots, pairs, pairs_pad, k;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t gid = static_cast<int64_t>(it.get_group(0)) * kQuantA8Sgs +
                            static_cast<int64_t>(sg.get_group_linear_id());
        const int64_t groups = k / G;
        if (gid >= pairs_pad * groups) return;
        const int64_t i = gid / groups;
        const int64_t g = gid % groups;
        if (i >= pairs) {
            if (lane == 0) {
                x_scales[g * pairs_pad + i] = 0.0f;
                x_sums[g * pairs_pad + i] = 0.0f;
            }
            return;
        }
        constexpr int kPerLane = G / kSg;
        const int64_t col = g * G + static_cast<int64_t>(lane) * kPerLane;
        const float* src = x + (order[i] / slots) * k + col;
        float v[kPerLane];
        float amax = 0.0f;
        float sum = 0.0f;
        if constexpr (kPerLane >= 4) {
#pragma unroll
            for (int c4 = 0; c4 < kPerLane / 4; ++c4) {
                const float4_u fv = *reinterpret_cast<const float4_u*>(src + 4 * c4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[4 * c4 + j] = fv[j];
                    amax = sycl::fmax(amax, sycl::fabs(fv[j]));
                    sum += fv[j];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                const float fv = src[j];
                v[j] = fv;
                amax = sycl::fmax(amax, sycl::fabs(fv));
                sum += fv;
            }
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        const float scale = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            x_scales[g * pairs_pad + i] = scale;
            x_sums[g * pairs_pad + i] = sum;
        }
        int8_t* dst = xq + i * k + col;
        if constexpr (kPerLane == 8) {
            uint64_t pack = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint64_t*>(dst) = pack;
        } else if constexpr (kPerLane == 4) {
            uint32_t pack = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint32_t*>(dst) = pack;
        } else {
            uint16_t pack = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint16_t*>(dst) = pack;
        }
    }
};

constexpr uint32_t kA8SignFlip = 0x88888888u;

inline float8_v load_f8_unaligned(const float* p) {
    const float4_unaligned lo = *reinterpret_cast<const float4_unaligned*>(p);
    const float4_unaligned hi = *reinterpret_cast<const float4_unaligned*>(p + 4);
    return float8_v{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

template <int MT>
inline void load_a64_rows(long base, int width_m1, int height_m1, int col16, int32_t first, short8_v (&a0)[MT],
                          short8_v (&a1)[MT]) {
    if constexpr (MT == 4) {
        const ushort64_v v = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(base, width_m1, height_m1, width_m1,
                                                                                int2_v{col16, first});
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            ushort8_v u0, u1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                u0[r] = v[mt * 8 + r];
                u1[r] = v[32 + mt * 8 + r];
            }
            a0[mt] = __builtin_bit_cast(short8_v, u0);
            a1[mt] = __builtin_bit_cast(short8_v, u1);
        }
    } else if constexpr (MT == 2) {
        const ushort16_v v0 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, width_m1, height_m1, width_m1,
                                                                                 int2_v{col16, first});
        const ushort16_v v1 = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, width_m1, height_m1, width_m1,
                                                                                 int2_v{col16 + 16, first});
        a0[0] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v0, v0, 0, 1, 2, 3, 4, 5, 6, 7));
        a0[1] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v0, v0, 8, 9, 10, 11, 12, 13, 14, 15));
        a1[0] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v1, v1, 0, 1, 2, 3, 4, 5, 6, 7));
        a1[1] = __builtin_bit_cast(short8_v, __builtin_shufflevector(v1, v1, 8, 9, 10, 11, 12, 13, 14, 15));
    } else {
        a0[0] = __builtin_bit_cast(short8_v, __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                                                 base, width_m1, height_m1, width_m1, int2_v{col16, first}));
        a1[0] = __builtin_bit_cast(short8_v, __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                                                 base, width_m1, height_m1, width_m1, int2_v{col16 + 16, first}));
    }
}

inline void load_b64_s4(long base, int width_m1, int height_m1, int col_dw, int row0, int4_v& b0, int4_v& b1) {
    const uint8_v raw = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(base, width_m1, height_m1, width_m1,
                                                                               int2_v{col_dw, row0});
    const uint4_v u0{raw[0] ^ kA8SignFlip, raw[1] ^ kA8SignFlip, raw[2] ^ kA8SignFlip, raw[3] ^ kA8SignFlip};
    const uint4_v u1{raw[4] ^ kA8SignFlip, raw[5] ^ kA8SignFlip, raw[6] ^ kA8SignFlip, raw[7] ^ kA8SignFlip};
    b0 = __builtin_bit_cast(int4_v, u0);
    b1 = __builtin_bit_cast(int4_v, u1);
}

// W4A8 Gate + Up with fused SiLU * up -> int8 h quantization.
// WM sub-groups along M (2 for 64-row passes, 4 for 128-row passes) x WN = 8 along N (128 features/WG). Each sub-group
// computes both gate and up for its 16 features so A and its scales/sums are loaded once for both, and silu(g)*u stays
// in registers across the single barrier that reduces per-group amax and sum.
template <QuantCode QC, int G, int WM>
struct ExpertGluW4A8 {
    static constexpr bool kAffine = QC == QuantCode::Q4;
    static constexpr int kWn = 8;
    static constexpr int kWgSgs = WM * kWn;
    static constexpr int kWgFeatures = kWn * kSg;  // 128
    static constexpr int kPassMax = WM * kPassRows;
    static constexpr int kSumOff = kPassMax * kWn;

    const int8_t* xq;
    const float* x_scales;  // [K / G, pairs_pad]
    const float* x_sums;    // [K / G, pairs_pad]
    ExpertRows gate;
    ExpertRows up;
    const int32_t* passes;
    int8_t* hq;       // [pairs, N]
    float* h_scales;  // [N / G, pairs_pad]
    float* h_sums;    // [N / G, pairs_pad]
    sycl::local_accessor<float, 1> slm;
    int64_t pairs, pairs_pad, n, k, blocks;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    template <int MT>
    void gemm_pair(int64_t expert, int64_t n0, int lane, int32_t first, float8_v (&acc_g)[MT],
                   float8_v (&acc_u)[MT]) const {
        const bool alt = expert >= gate.experts;
        const QuantWeight& wg = alt ? gate.alt : gate.bank;
        const QuantWeight& wu = alt ? up.alt : up.bank;
        const int64_t rb_g = alt ? 0 : expert * gate.per_expert + gate.offset;
        const int64_t rb_u = alt ? 0 : expert * up.per_expert + up.offset;
        const int64_t groups = k / G;
        const half* sg_ptr = wg.scales + (rb_g + n0 + lane) * groups;
        const half* bg_ptr = kAffine ? wg.biases + (rb_g + n0 + lane) * groups : sg_ptr;
        const half* su_ptr = wu.scales + (rb_u + n0 + lane) * groups;
        const half* bu_ptr = kAffine ? wu.biases + (rb_u + n0 + lane) * groups : su_ptr;

        const auto base_a = reinterpret_cast<long>(xq);
        const int a_w = static_cast<int>(k) - 1;
        const int a_h = static_cast<int>(pairs) - 1;
        const auto base_bg = reinterpret_cast<long>(wg.codes + rb_g * (k / 2));
        const auto base_bu = reinterpret_cast<long>(wu.codes + rb_u * (k / 2));
        const int b_w = static_cast<int>(k / 2) - 1;
        const int b_h = static_cast<int>(n) - 1;

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc_g[mt] = 0.0f;
            acc_u[mt] = 0.0f;
        }

        if constexpr (G == 128) {
            for (int64_t kk = 0; kk < k; kk += 128) {
                const int64_t g = kk >> 7;
                int8_v dg[MT], du[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    dg[mt] = 0;
                    du[mt] = 0;
                }
#pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int64_t kh = kk + half_idx * 64;
                    short8_v a0[MT], a1[MT];
                    load_a64_rows<MT>(base_a, a_w, a_h, static_cast<int>(kh / 2), first, a0, a1);
                    int4_v b0, b1;
                    load_b64_s4(base_bg, b_w, b_h, static_cast<int>(kh / 8), static_cast<int>(n0), b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        dg[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dg[mt], a0[mt], b0);
                        dg[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dg[mt], a1[mt], b1);
                    }
                    load_b64_s4(base_bu, b_w, b_h, static_cast<int>(kh / 8), static_cast<int>(n0), b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        du[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(du[mt], a0[mt], b0);
                        du[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(du[mt], a1[mt], b1);
                    }
                }
                const float wsg = static_cast<float>(sg_ptr[g]);
                const float wbg = kAffine ? static_cast<float>(bg_ptr[g]) + 8.0f * wsg : 0.0f;
                const float wsu = static_cast<float>(su_ptr[g]);
                const float wbu = kAffine ? static_cast<float>(bu_ptr[g]) + 8.0f * wsu : 0.0f;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float8_v as = load_f8_unaligned(x_scales + g * pairs_pad + first + mt * 8);
                    const float8_v fg = __builtin_convertvector(dg[mt], float8_v) * as;
                    const float8_v fu = __builtin_convertvector(du[mt], float8_v) * as;
                    if constexpr (kAffine) {
                        const float8_v asum = load_f8_unaligned(x_sums + g * pairs_pad + first + mt * 8);
                        acc_g[mt] = __builtin_elementwise_fma(
                            fg, float8_v(wsg), __builtin_elementwise_fma(asum, float8_v(wbg), acc_g[mt]));
                        acc_u[mt] = __builtin_elementwise_fma(
                            fu, float8_v(wsu), __builtin_elementwise_fma(asum, float8_v(wbu), acc_u[mt]));
                    } else {
                        acc_g[mt] = __builtin_elementwise_fma(fg, float8_v(wsg), acc_g[mt]);
                        acc_u[mt] = __builtin_elementwise_fma(fu, float8_v(wsu), acc_u[mt]);
                    }
                }
            }
        } else {  // G == 64
            for (int64_t kk = 0; kk < k; kk += 64) {
                const int64_t g = kk >> 6;
                short8_v a0[MT], a1[MT];
                load_a64_rows<MT>(base_a, a_w, a_h, static_cast<int>(kk / 2), first, a0, a1);
                int4_v b0, b1;
                load_b64_s4(base_bg, b_w, b_h, static_cast<int>(kk / 8), static_cast<int>(n0), b0, b1);
                int8_v dg[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int8_v z = 0;
                    dg[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(z, a0[mt], b0);
                    dg[mt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dg[mt], a1[mt], b1);
                }
                load_b64_s4(base_bu, b_w, b_h, static_cast<int>(kk / 8), static_cast<int>(n0), b0, b1);
                const float wsg = static_cast<float>(sg_ptr[g]);
                const float wbg = kAffine ? static_cast<float>(bg_ptr[g]) + 8.0f * wsg : 0.0f;
                const float wsu = static_cast<float>(su_ptr[g]);
                const float wbu = kAffine ? static_cast<float>(bu_ptr[g]) + 8.0f * wsu : 0.0f;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int8_v z = 0;
                    int8_v du = __builtin_IB_sub_group16_idpas_s8_s4_8_8(z, a0[mt], b0);
                    du = __builtin_IB_sub_group16_idpas_s8_s4_8_8(du, a1[mt], b1);
                    const float8_v as = load_f8_unaligned(x_scales + g * pairs_pad + first + mt * 8);
                    const float8_v fg = __builtin_convertvector(dg[mt], float8_v) * as;
                    const float8_v fu = __builtin_convertvector(du, float8_v) * as;
                    if constexpr (kAffine) {
                        const float8_v asum = load_f8_unaligned(x_sums + g * pairs_pad + first + mt * 8);
                        acc_g[mt] = __builtin_elementwise_fma(
                            fg, float8_v(wsg), __builtin_elementwise_fma(asum, float8_v(wbg), acc_g[mt]));
                        acc_u[mt] = __builtin_elementwise_fma(
                            fu, float8_v(wsu), __builtin_elementwise_fma(asum, float8_v(wbu), acc_u[mt]));
                    } else {
                        acc_g[mt] = __builtin_elementwise_fma(fg, float8_v(wsg), acc_g[mt]);
                        acc_u[mt] = __builtin_elementwise_fma(fu, float8_v(wsu), acc_u[mt]);
                    }
                }
            }
        }
    }

    template <int MT>
    void pass(const sycl::nd_item<1>& it, int64_t p_idx, int64_t expert, int32_t first, int rows_in) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sgm = sgid / kWn;
        const int sgn = sgid % kWn;
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        const int64_t n0 = block * kWgFeatures + sgn * kSg;
        const int64_t f = n0 + lane;
        const int m_off = sgm * (MT * kTm);
        const int my_rows = sycl::clamp(rows_in - m_off, 0, MT * kTm);

        float8_v hv[MT];
        if (my_rows > 0) {
            float8_v acc_u[MT];
            gemm_pair<MT>(expert, n0, lane, first + m_off, hv, acc_u);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int r = 0; r < kTm; ++r) {
                    const int pr = mt * kTm + r;
                    if (pr >= my_rows) break;
                    const float gv = hv[mt][r];
                    const float val = gv / (1.0f + sycl::exp(-gv)) * acc_u[mt][r];
                    hv[mt][r] = val;
                    const float amax16 = sycl::reduce_over_group(sg, sycl::fabs(val), sycl::maximum<float>());
                    const float sum16 = sycl::reduce_over_group(sg, val, sycl::plus<float>());
                    if (lane == 0) {
                        slm[(m_off + pr) * kWn + sgn] = amax16;
                        slm[kSumOff + (m_off + pr) * kWn + sgn] = sum16;
                    }
                }
            }
        }
        if (p_idx == 0 && block == 0 && sgid == 0) {
            const int64_t groups = n / G;
            for (int64_t g = 0; g < groups; ++g) {
                for (int pr = lane; pr < kPassMax; pr += kSg) {
                    h_scales[g * pairs_pad + pairs + pr] = 0.0f;
                    h_sums[g * pairs_pad + pairs + pr] = 0.0f;
                }
            }
        }
        sycl::group_barrier(it.get_group());
        if (my_rows <= 0) return;

        constexpr int kSubPerGroup = G / kSg;
        const int grp_local = sgn / kSubPerGroup;
        const int grp_first = grp_local * kSubPerGroup;
        const int64_t g = block * (kWgFeatures / G) + grp_local;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < kTm; ++r) {
                const int pr = mt * kTm + r;
                if (pr >= my_rows) break;
                float amax = 0.0f;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < kSubPerGroup; ++j) {
                    amax = sycl::fmax(amax, slm[(m_off + pr) * kWn + grp_first + j]);
                    sum += slm[kSumOff + (m_off + pr) * kWn + grp_first + j];
                }
                const float scale = amax * (1.0f / 127.0f);
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                if (sgn == grp_first && lane == 0) {
                    h_scales[g * pairs_pad + first + m_off + pr] = scale;
                    h_sums[g * pairs_pad + first + m_off + pr] = sum;
                }
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(hv[mt][r] * inv)), -127, 127);
                hq[(first + m_off + pr) * n + f] = static_cast<int8_t>(qi);
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t p = static_cast<int64_t>(it.get_group(0)) / blocks;
        if (p >= passes[0]) return;
        const int32_t* entry = passes + 1 + p * kPassFields;
        const int rows_in = entry[2];
        if (rows_in <= WM * kTm) {
            pass<1>(it, p, entry[0], entry[1], rows_in);
        } else if (rows_in <= WM * 2 * kTm) {
            pass<2>(it, p, entry[0], entry[1], rows_in);
        } else {
            pass<kMaxMt>(it, p, entry[0], entry[1], rows_in);
        }
    }
};

// W4A8 Down projection: WM sub-groups along M x WN = 8 along N, NT = 2 tiles (32 features) per sub-group -> 256
// features/WG, 2x A reuse and WM-way B reuse with zero SLM and zero barriers.
template <QuantCode QC, int G, int WM>
struct ExpertDownW4A8 {
    static constexpr bool kAffine = QC == QuantCode::Q4;
    static constexpr int kWn = 8;
    static constexpr int kNt = 2;
    static constexpr int kWgSgs = WM * kWn;
    static constexpr int kWgFeatures = kWn * kNt * kSg;  // 256

    const int8_t* xq;
    const float* x_scales;  // [K / G, pairs_pad]
    const float* x_sums;    // [K / G, pairs_pad]
    ExpertRows rows;
    const int32_t* passes;
    float* out;  // [pairs, N]
    int64_t pairs, pairs_pad, n, k, blocks;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    template <int MT>
    void pass(const sycl::nd_item<1>& it, int64_t expert, int32_t first, int rows_in) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sgm = sgid / kWn;
        const int sgn = sgid % kWn;
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        const int64_t n0 = block * kWgFeatures + sgn * (kNt * kSg);
        if (n0 >= n) return;
        const int m_off = sgm * (MT * kTm);
        const int my_rows = sycl::clamp(rows_in - m_off, 0, MT * kTm);
        if (my_rows <= 0) return;

        const bool alt = expert >= rows.experts;
        const QuantWeight& w = alt ? rows.alt : rows.bank;
        const int64_t row_base = alt ? 0 : expert * rows.per_expert + rows.offset;
        const int64_t groups = k / G;
        const half* ws0_p = w.scales + (row_base + n0 + lane) * groups;
        const half* wb0_p = kAffine ? w.biases + (row_base + n0 + lane) * groups : ws0_p;
        const half* ws1_p = w.scales + (row_base + n0 + kSg + lane) * groups;
        const half* wb1_p = kAffine ? w.biases + (row_base + n0 + kSg + lane) * groups : ws1_p;

        const auto base_a = reinterpret_cast<long>(xq);
        const int a_w = static_cast<int>(k) - 1;
        const int a_h = static_cast<int>(pairs) - 1;
        const auto base_b = reinterpret_cast<long>(w.codes + row_base * (k / 2));
        const int b_w = static_cast<int>(k / 2) - 1;
        const int b_h = static_cast<int>(n) - 1;
        const int32_t r_first = first + m_off;

        float8_v acc[MT][kNt];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) acc[mt][nt] = 0.0f;

        if constexpr (G == 128) {
            for (int64_t kk = 0; kk < k; kk += 128) {
                const int64_t g = kk >> 7;
                int8_v dot[MT][kNt];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) dot[mt][nt] = 0;
#pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int64_t kh = kk + half_idx * 64;
                    short8_v a0[MT], a1[MT];
                    load_a64_rows<MT>(base_a, a_w, a_h, static_cast<int>(kh / 2), r_first, a0, a1);
#pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) {
                        int4_v b0, b1;
                        load_b64_s4(base_b, b_w, b_h, static_cast<int>(kh / 8), static_cast<int>(n0 + nt * kSg), b0,
                                    b1);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a0[mt], b0);
                            dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a1[mt], b1);
                        }
                    }
                }
                const float ws0 = static_cast<float>(ws0_p[g]);
                const float wb0 = kAffine ? static_cast<float>(wb0_p[g]) + 8.0f * ws0 : 0.0f;
                const float ws1 = static_cast<float>(ws1_p[g]);
                const float wb1 = kAffine ? static_cast<float>(wb1_p[g]) + 8.0f * ws1 : 0.0f;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float8_v as = load_f8_unaligned(x_scales + g * pairs_pad + r_first + mt * 8);
                    const float8_v f0 = __builtin_convertvector(dot[mt][0], float8_v) * as;
                    const float8_v f1 = __builtin_convertvector(dot[mt][1], float8_v) * as;
                    if constexpr (kAffine) {
                        const float8_v asum = load_f8_unaligned(x_sums + g * pairs_pad + r_first + mt * 8);
                        acc[mt][0] = __builtin_elementwise_fma(
                            f0, float8_v(ws0), __builtin_elementwise_fma(asum, float8_v(wb0), acc[mt][0]));
                        acc[mt][1] = __builtin_elementwise_fma(
                            f1, float8_v(ws1), __builtin_elementwise_fma(asum, float8_v(wb1), acc[mt][1]));
                    } else {
                        acc[mt][0] = __builtin_elementwise_fma(f0, float8_v(ws0), acc[mt][0]);
                        acc[mt][1] = __builtin_elementwise_fma(f1, float8_v(ws1), acc[mt][1]);
                    }
                }
            }
        } else {  // G == 64
            for (int64_t kk = 0; kk < k; kk += 64) {
                const int64_t g = kk >> 6;
                short8_v a0[MT], a1[MT];
                load_a64_rows<MT>(base_a, a_w, a_h, static_cast<int>(kk / 2), r_first, a0, a1);
                int8_v dot[MT][kNt];
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    int4_v b0, b1;
                    load_b64_s4(base_b, b_w, b_h, static_cast<int>(kk / 8), static_cast<int>(n0 + nt * kSg), b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int8_v z = 0;
                        dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(z, a0[mt], b0);
                        dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a1[mt], b1);
                    }
                }
                const float ws0 = static_cast<float>(ws0_p[g]);
                const float wb0 = kAffine ? static_cast<float>(wb0_p[g]) + 8.0f * ws0 : 0.0f;
                const float ws1 = static_cast<float>(ws1_p[g]);
                const float wb1 = kAffine ? static_cast<float>(wb1_p[g]) + 8.0f * ws1 : 0.0f;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const float8_v as = load_f8_unaligned(x_scales + g * pairs_pad + r_first + mt * 8);
                    const float8_v f0 = __builtin_convertvector(dot[mt][0], float8_v) * as;
                    const float8_v f1 = __builtin_convertvector(dot[mt][1], float8_v) * as;
                    if constexpr (kAffine) {
                        const float8_v asum = load_f8_unaligned(x_sums + g * pairs_pad + r_first + mt * 8);
                        acc[mt][0] = __builtin_elementwise_fma(
                            f0, float8_v(ws0), __builtin_elementwise_fma(asum, float8_v(wb0), acc[mt][0]));
                        acc[mt][1] = __builtin_elementwise_fma(
                            f1, float8_v(ws1), __builtin_elementwise_fma(asum, float8_v(wb1), acc[mt][1]));
                    } else {
                        acc[mt][0] = __builtin_elementwise_fma(f0, float8_v(ws0), acc[mt][0]);
                        acc[mt][1] = __builtin_elementwise_fma(f1, float8_v(ws1), acc[mt][1]);
                    }
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < kTm; ++r) {
                const int pr = mt * kTm + r;
                if (pr >= my_rows) break;
                const int64_t row_off = (r_first + pr) * n + n0 + lane;
                out[row_off] = acc[mt][0][r];
                out[row_off + kSg] = acc[mt][1][r];
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t p = static_cast<int64_t>(it.get_group(0)) / blocks;
        if (p >= passes[0]) return;
        const int32_t* entry = passes + 1 + p * kPassFields;
        const int rows_in = entry[2];
        if (rows_in <= WM * kTm) {
            pass<1>(it, entry[0], entry[1], rows_in);
        } else if (rows_in <= WM * 2 * kTm) {
            pass<2>(it, entry[0], entry[1], rows_in);
        } else {
            pass<kMaxMt>(it, entry[0], entry[1], rows_in);
        }
    }
};

template <QuantCode QC, int G, int WM>
void moe_gemm_w4a8_t(sycl::queue& q, const float* x, const int32_t* order, const int32_t* passes,
                     const ExpertRows& gate, const ExpertRows& up, const ExpertRows& down, int8_t* xq, float* x_scales,
                     float* x_sums, int8_t* hq, float* h_scales, float* h_sums, float* y, int64_t pairs,
                     int64_t pairs_pad, int64_t slots, int64_t experts, int64_t inter, int64_t hidden) {
    constexpr int32_t kPassA8 = WM * kPassRows;
    // 1. Gather and quantize x into expert-ordered int8 + [groups, pairs_pad] scales and sums.
    const int64_t q_sgs = pairs_pad * (hidden / G);
    const size_t q_wgs = static_cast<size_t>((q_sgs + kQuantA8Sgs - 1) / kQuantA8Sgs);
    syclex::nd_launch(q, sycl::nd_range<1>(q_wgs * kQuantA8Sgs * kSg, kQuantA8Sgs * kSg),
                      GatherXA8Kernel<G>{x, order, xq, x_scales, x_sums, slots, pairs, pairs_pad, hidden});
    // 2. Gate + Up with fused SiLU * up -> int8 h quantization.
    using GluK = ExpertGluW4A8<QC, G, WM>;
    const int64_t gu_blocks = ceil_div(inter, GluK::kWgFeatures);
    const size_t gu_wgs = static_cast<size_t>(max_passes(pairs, experts, kPassA8) * gu_blocks);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(2 * GluK::kSumOff)), cgh);
        syclex::nd_launch(cgh, sycl::nd_range<1>(gu_wgs * GluK::kWgSgs * kSg, GluK::kWgSgs * kSg),
                          GluK{xq, x_scales, x_sums, gate, up, passes, hq, h_scales, h_sums, slm, pairs, pairs_pad,
                               inter, hidden, gu_blocks});
    });
    // 3. Down projection reading int8 h in expert order, writing f32 y in expert order.
    using DownK = ExpertDownW4A8<QC, G, WM>;
    const int64_t d_blocks = ceil_div(hidden, DownK::kWgFeatures);
    const size_t d_wgs = static_cast<size_t>(max_passes(pairs, experts, kPassA8) * d_blocks);
    syclex::nd_launch(q, sycl::nd_range<1>(d_wgs * DownK::kWgSgs * kSg, DownK::kWgSgs * kSg),
                      DownK{hq, h_scales, h_sums, down, passes, y, pairs, pairs_pad, hidden, inter, d_blocks});
}

// ---- Fast Q4 grouped GEMM path for expert_gemm_quant (SLM grouping + 64-row passes + direct FP16 nibble dequant +
// 3-stage weight / 2-stage 2D-A prefetch into XMX fdpas_f_f_hf_hf_8_8, zero sums/bias DPAS pass) ----

constexpr int kQ4PassRows = 64;
constexpr int kQ4SgPerWg = 8;
constexpr int kQ4WgN = kSg * kQ4SgPerWg;  // 128 cols per work-group
constexpr int kQ4Chunk = 32;
constexpr int kQ4NChunks = 4;
constexpr int kQ4Bk = kQ4Chunk * kQ4NChunks;  // 128
constexpr int kQ4ScanItems = 512;
constexpr int64_t kQ4MaxSlmExperts = 8192;

template <typename I>
void group_pairs_q4(sycl::queue& q, const I* __restrict__ idx, int pairs, int experts, int32_t* __restrict__ order,
                    int32_t* __restrict__ passes) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int32_t, 1> counts(sycl::range<1>(static_cast<size_t>(experts)), cgh);
        syclex::nd_launch(cgh, sycl::nd_range<1>(kQ4ScanItems, kQ4ScanItems), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const int lid = static_cast<int>(it.get_local_linear_id());
            using LocalAtomic = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>;
            for (int e = lid; e < experts; e += kQ4ScanItems) counts[e] = 0;
            sycl::group_barrier(g);

            for (int p = lid; p < pairs; p += kQ4ScanItems) {
                LocalAtomic(counts[expert_of(idx, p, experts)]).fetch_add(1);
            }
            sycl::group_barrier(g);

            int32_t row_base = 0;
            int32_t pass_base = 0;
            for (int e0 = 0; e0 < experts; e0 += kQ4ScanItems) {
                const int e = e0 + lid;
                const int32_t c = (e < experts) ? counts[e] : 0;
                const int32_t np = (c + kQ4PassRows - 1) / kQ4PassRows;
                const int32_t first = row_base + sycl::exclusive_scan_over_group(g, c, sycl::plus<int32_t>());
                const int32_t p0 = pass_base + sycl::exclusive_scan_over_group(g, np, sycl::plus<int32_t>());
                if (e < experts) {
                    for (int32_t j = 0; j < np; ++j) {
                        int32_t* entry = passes + 1 + (p0 + j) * kPassFields;
                        entry[0] = e;
                        entry[1] = first + j * kQ4PassRows;
                        entry[2] = sycl::min<int32_t>(kQ4PassRows, c - j * kQ4PassRows);
                    }
                }
                row_base += sycl::reduce_over_group(g, c, sycl::plus<int32_t>());
                pass_base += sycl::reduce_over_group(g, np, sycl::plus<int32_t>());
                sycl::group_barrier(g);
                if (e < experts) counts[e] = first;
            }
            if (lid == 0) passes[0] = pass_base;
            sycl::group_barrier(g);

            for (int p = lid; p < pairs; p += kQ4ScanItems) {
                const int32_t pos = LocalAtomic(counts[expert_of(idx, p, experts)]).fetch_add(1);
                order[pos] = p;
            }
        });
    });
}

// Gather x rows into FP16 with K permuted inside each 8-block: stored[2j+h] = orig[j+4h] (matches Q4 dword layout).
template <bool HasInScales, bool PerSlot>
void gather_x_q4_t(sycl::queue& q, const float* __restrict__ x, const float* __restrict__ in_scales, int slots,
                   const int32_t* __restrict__ order, half* __restrict__ xh, int pairs, int k) {
    using F4 = sycl::vec<float, 4>;
    using H8 = sycl::vec<half, 8>;
    const int k8 = k >> 3;
    constexpr int kWg = 256;
    const size_t total = static_cast<size_t>(pairs) * static_cast<size_t>(k8);
    const size_t wgs = (total + kWg - 1) / kWg;
    syclex::nd_launch(q, sycl::nd_range<1>(wgs * kWg, kWg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_linear_id();
        if (idx >= total) return;
        const int row = static_cast<int>(idx / static_cast<size_t>(k8));
        const int c8 = static_cast<int>(idx % static_cast<size_t>(k8));
        const int p = order[row];
        const int src_row = PerSlot ? p : (p / slots);
        const float* src = x + static_cast<size_t>(src_row) * static_cast<size_t>(k) + (c8 << 3);
        F4 a = *reinterpret_cast<const F4*>(src);
        F4 b = *reinterpret_cast<const F4*>(src + 4);
        if constexpr (HasInScales) {
            const float* is = in_scales + (c8 << 3);
            a *= *reinterpret_cast<const F4*>(is);
            b *= *reinterpret_cast<const F4*>(is + 4);
        }
        const H8 o(static_cast<half>(a[0]), static_cast<half>(b[0]), static_cast<half>(a[1]), static_cast<half>(b[1]),
                   static_cast<half>(a[2]), static_cast<half>(b[2]), static_cast<half>(a[3]), static_cast<half>(b[3]));
        *reinterpret_cast<H8*>(xh + static_cast<size_t>(row) * static_cast<size_t>(k) + (c8 << 3)) = o;
    });
}

void gather_x_q4(sycl::queue& q, const float* x, const float* in_scales, bool per_slot, int slots,
                 const int32_t* order, half* xh, int pairs, int k) {
    if (in_scales == nullptr) {
        if (!per_slot) {
            gather_x_q4_t<false, false>(q, x, nullptr, slots, order, xh, pairs, k);
        } else {
            gather_x_q4_t<false, true>(q, x, nullptr, slots, order, xh, pairs, k);
        }
    } else if (!per_slot) {
        gather_x_q4_t<true, false>(q, x, in_scales, slots, order, xh, pairs, k);
    } else {
        gather_x_q4_t<true, true>(q, x, in_scales, slots, order, xh, pairs, k);
    }
}

template <int J>
inline uint32_t q4_nib_to_h2(uint32_t w) {
    constexpr int sh = 6 - 4 * J;
    uint32_t t;
    if constexpr (sh >= 0) {
        t = w << sh;
    } else {
        t = w >> (-sh);
    }
    return (t & 0x03C003C0u) | 0x3C003C00u;
}

inline void q4_dequant_word(uint32_t w, h2_v s2, h2_v c2, uint32_t* o) {
    const h2_v v0 = __builtin_bit_cast(h2_v, q4_nib_to_h2<0>(w)) * s2 + c2;
    const h2_v v1 = __builtin_bit_cast(h2_v, q4_nib_to_h2<1>(w)) * s2 + c2;
    const h2_v v2 = __builtin_bit_cast(h2_v, q4_nib_to_h2<2>(w)) * s2 + c2;
    const h2_v v3 = __builtin_bit_cast(h2_v, q4_nib_to_h2<3>(w)) * s2 + c2;
    o[0] = __builtin_bit_cast(uint32_t, v0);
    o[1] = __builtin_bit_cast(uint32_t, v1);
    o[2] = __builtin_bit_cast(uint32_t, v2);
    o[3] = __builtin_bit_cast(uint32_t, v3);
}

inline int8_v q4_make_b(uint32_t wa, uint32_t wb, h2_v s2, h2_v c2) {
    uint32_t o[8];
    q4_dequant_word(wa, s2, c2, o);
    q4_dequant_word(wb, s2, c2, o + 4);
    int8_v r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = static_cast<int>(o[i]);
    return r;
}

inline ushort32_v q4_load_a32(const half* base, int k, int rows_total, int kx, int ry) {
#ifdef __SYCL_DEVICE_ONLY__
    const int2_v coord = {kx, ry};
    return __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(reinterpret_cast<long>(base), k * 2 - 1, rows_total - 1,
                                                             k * 2 - 1, coord);
#else
    (void)base;
    (void)k;
    (void)rows_total;
    (void)kx;
    (void)ry;
    return ushort32_v{};
#endif
}

inline short8_v q4_slice8(const ushort32_v& v, int mt) {
    short8_v r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = static_cast<short>(v[mt * 8 + i]);
    return r;
}

inline float8_v q4_dpas_8x16x16(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

template <int GPI>
struct Q4WBlk {
    uint4_v cv[kQ4NChunks];
    h2_v s2[GPI];
    h2_v c2[GPI];
};

template <bool Affine, int GS>
struct ExpertGemmQ4Fast {
    const half* __restrict__ xh;
    const int32_t* __restrict__ order;
    const int32_t* __restrict__ passes;
    const uint8_t* __restrict__ codes;
    const half* __restrict__ scales;
    const half* __restrict__ biases;
    float* __restrict__ out;
    int n, k, groups, row_bytes, pairs;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    static constexpr int kGPI = (kQ4Bk / GS) > 0 ? (kQ4Bk / GS) : 1;
    static constexpr int kCPG = GS / kQ4Chunk;

    inline void scale_pair(const half* sp, const half* bp, int gi, h2_v& s2, h2_v& c2) const {
        const float s = static_cast<float>(sp[gi]);
        const float b = Affine ? static_cast<float>(bp[gi]) : -8.0f * s;
        const _Float16 sv = static_cast<_Float16>(16.0f * s);
        const _Float16 cv = static_cast<_Float16>(b - 16.0f * s);
        s2 = h2_v{sv, sv};
        c2 = h2_v{cv, cv};
    }

    template <int MT>
    inline void run(int expert, int first_row, int rows, int lane, int n0) const {
        constexpr int AH = MT / 4;
        const int mtiles = (rows + 7) >> 3;
        const int gn = n0 + lane;
        const size_t wrow = static_cast<size_t>(expert) * static_cast<size_t>(n) + static_cast<size_t>(gn < n ? gn : 0);
        const uint8_t* wp = codes + wrow * static_cast<size_t>(row_bytes);
        const half* sp = scales + wrow * static_cast<size_t>(groups);
        const half* bp = Affine ? (biases + wrow * static_cast<size_t>(groups)) : scales;

        float8_v acc[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = float8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        auto load_w = [&](int k0, Q4WBlk<kGPI>& w) {
#pragma unroll
            for (int c = 0; c < kQ4NChunks; ++c) {
                w.cv[c] = *reinterpret_cast<const uint4_v*>(wp + ((k0 + c * kQ4Chunk) >> 1));
            }
#pragma unroll
            for (int g = 0; g < kGPI; ++g) scale_pair(sp, bp, k0 / GS + g, w.s2[g], w.c2[g]);
        };

        const int kfull = k & ~(kQ4Bk - 1);
        const int kmaxa = k - 16;

        Q4WBlk<kGPI> cur, nxt;
        if (kfull > 0) {
            load_w(0, cur);
            load_w(sycl::min(kQ4Bk, kfull - kQ4Bk), nxt);
        }

        ushort32_v a_cur[AH];
        if (kfull > 0) {
#pragma unroll
            for (int h = 0; h < AH; ++h) a_cur[h] = q4_load_a32(xh, k, pairs, 0, first_row + h * 32);
        }

        for (int k0 = 0; k0 < kfull; k0 += kQ4Bk) {
            Q4WBlk<kGPI> nn;
            load_w(sycl::min(k0 + 2 * kQ4Bk, kfull - kQ4Bk), nn);

#pragma unroll
            for (int s = 0; s < 2 * kQ4NChunks; ++s) {
                const int c = s >> 1;
                const int wi = (s & 1) * 2;
                const int g = c / kCPG;
                const int kx = sycl::min(k0 + (s + 1) * 16, kmaxa);
                ushort32_v a_nxt[AH];
#pragma unroll
                for (int h = 0; h < AH; ++h) a_nxt[h] = q4_load_a32(xh, k, pairs, kx, first_row + h * 32);

                const int8_v b = q4_make_b(cur.cv[c][wi], cur.cv[c][wi + 1], cur.s2[g], cur.c2[g]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mtiles) {
                        acc[mt] = q4_dpas_8x16x16(acc[mt], q4_slice8(a_cur[mt >> 2], mt & 3), b);
                    }
                }
#pragma unroll
                for (int h = 0; h < AH; ++h) a_cur[h] = a_nxt[h];
            }
            cur = nxt;
            nxt = nn;
        }

        for (int kc = kfull; kc < k; kc += kQ4Chunk) {
            const uint4_v w = *reinterpret_cast<const uint4_v*>(wp + (kc >> 1));
            h2_v ts2, tc2;
            scale_pair(sp, bp, kc / GS, ts2, tc2);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                ushort32_v av[AH];
#pragma unroll
                for (int h = 0; h < AH; ++h) av[h] = q4_load_a32(xh, k, pairs, kc + hh * 16, first_row + h * 32);
                const int8_v b = q4_make_b(w[hh * 2], w[hh * 2 + 1], ts2, tc2);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mtiles) {
                        acc[mt] = q4_dpas_8x16x16(acc[mt], q4_slice8(av[mt >> 2], mt & 3), b);
                    }
                }
            }
        }

        const bool col_ok = gn < n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mtiles) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = mt * 8 + i;
                    if (r < rows) {
                        const size_t orig = static_cast<size_t>(order[first_row + r]);
                        if (col_ok) out[orig * static_cast<size_t>(n) + static_cast<size_t>(gn)] = acc[mt][i];
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int pass_id = static_cast<int>(it.get_group(1));
        if (pass_id >= passes[0]) return;

        const int32_t* pinfo = passes + 1 + pass_id * kPassFields;
        const int expert = pinfo[0];
        const int first_row = pinfo[1];
        const int rows = pinfo[2];

        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(it.get_local_id(1)) / kSg;
        const int n0 = (static_cast<int>(it.get_group(0)) * kQ4SgPerWg + sg_id) * kSg;
        if (n0 >= n) return;

        if (rows > 32) {
            run<8>(expert, first_row, rows, lane, n0);
        } else {
            run<4>(expert, first_row, rows, lane, n0);
        }
    }
};

template <bool Affine, int GS>
void launch_expert_gemm_q4_fast(sycl::queue& q, const half* xh, const int32_t* order, const int32_t* passes,
                                const QuantWeight& w, float* out, int64_t pairs, int64_t experts, int64_t n,
                                int64_t k) {
    const int groups = static_cast<int>(k / GS);
    const int row_bytes = static_cast<int>(k / 2);
    const size_t n_blocks = static_cast<size_t>(ceil_div(n, kQ4WgN));
    const size_t mp = static_cast<size_t>(max_passes(pairs, experts, kQ4PassRows));
    using KType = ExpertGemmQ4Fast<Affine, GS>;
    syclex::nd_launch(
        q, sycl::nd_range<2>(sycl::range<2>(n_blocks, mp * (kQ4SgPerWg * kSg)), sycl::range<2>(1, kQ4SgPerWg * kSg)),
        KType{xh, order, passes, w.codes, w.scales, w.biases, out, static_cast<int>(n), static_cast<int>(k), groups,
              row_bytes, static_cast<int>(pairs)});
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
    auto* order = reinterpret_cast<int32_t*>(base + at.order);
    auto* passes = reinterpret_cast<int32_t*>(base + at.passes);
    auto* xh = reinterpret_cast<half*>(base + at.x);
    if (w.q4 && experts <= kQ4MaxSlmExperts && n <= INT32_MAX && k <= INT32_MAX) {
        group_pairs_q4(q, idx, static_cast<int>(pairs), static_cast<int>(experts), order, passes);
        gather_x_q4(q, x, w.input_scales, per_slot, static_cast<int>(slots), order, xh, static_cast<int>(pairs),
                    static_cast<int>(k));
        const auto dispatch_gs = [&](auto affine_tag) {
            constexpr bool kAffine = decltype(affine_tag)::value;
            if (w.group == 32) {
                launch_expert_gemm_q4_fast<kAffine, 32>(q, xh, order, passes, w, out, pairs, experts, n, k);
            } else if (w.group == 64) {
                launch_expert_gemm_q4_fast<kAffine, 64>(q, xh, order, passes, w, out, pairs, experts, n, k);
            } else {
                launch_expert_gemm_q4_fast<kAffine, 128>(q, xh, order, passes, w, out, pairs, experts, n, k);
            }
        };
        if (w.biases != nullptr) {
            dispatch_gs(std::true_type{});
        } else {
            dispatch_gs(std::false_type{});
        }
        return;
    }
    auto* counts = reinterpret_cast<int32_t*>(base);
    auto* offsets = reinterpret_cast<int32_t*>(base + at.offsets);
    auto* sums = reinterpret_cast<half*>(base + at.sums);
    count_experts(q, idx, pairs, experts, counts);
    scan_experts(q, counts, experts, offsets, passes);
    place_pairs(q, idx, pairs, experts, offsets, order);
    gather_x(q, x, w.input_scales, per_slot, slots, order, pairs, k, w.group, w.q4 ? 8 : 4, xh, sums);
    ExpertRows rows;
    rows.bank = w;
    rows.experts = experts;
    rows.per_expert = n;
    gemm_dispatch(w, [&]<QuantCode QC, int G>() {
        expert_gemm_quant_t<QC, G, GemmMode::Plain>(q, xh, sums, rows, rows, order, passes, out, nullptr, nullptr,
                                                    pairs, experts, n, k, 0);
    });
}

template void expert_gemm_quant<int32_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int32_t*, float*,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, void*);
template void expert_gemm_quant<int64_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int64_t*, float*,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, void*);

size_t moe_gemm_scratch(const MoeBlockWeights& w, int64_t pairs, bool w4a8) {
    if (w4a8 && moe_w4a8_fits(w)) return MoeScratchA8(w, pairs).bytes;
    return MoeScratch(w, pairs).bytes;
}

MoeGemmOut moe_gemm(sycl::queue& q, const float* x, const int32_t* idx, const MoeBlockWeights& w, int64_t rows,
                    int64_t slots, void* scratch, bool w4a8) {
    const int64_t pairs = rows * slots, experts = w.experts + 1;  // the shared expert's id: w.experts
    ExpertRows gate, up, down;
    gate.bank = up.bank = w.gate_up;
    gate.alt = w.shared_gate;
    up.alt = w.shared_up;
    gate.experts = up.experts = down.experts = w.experts;
    gate.per_expert = up.per_expert = 2 * w.inter;
    up.offset = w.inter;
    down.bank = w.down;
    down.alt = w.shared_down;
    down.per_expert = w.hidden;
    if (w4a8 && moe_w4a8_fits(w)) {
        const MoeScratchA8 at(w, pairs);
        char* base = static_cast<char*>(scratch);
        auto* order = reinterpret_cast<int32_t*>(base + at.order);
        auto* passes = reinterpret_cast<int32_t*>(base + at.passes);
        auto* xq = reinterpret_cast<int8_t*>(base + at.xq);
        auto* x_scales = reinterpret_cast<float*>(base + at.x_scales);
        auto* x_sums = reinterpret_cast<float*>(base + at.x_sums);
        auto* place = reinterpret_cast<int32_t*>(base + at.place);
        auto* hq = reinterpret_cast<int8_t*>(base + at.hq);
        auto* h_scales = reinterpret_cast<float*>(base + at.h_scales);
        auto* h_sums = reinterpret_cast<float*>(base + at.h_sums);
        auto* y = reinterpret_cast<float*>(base + at.y);
        group_pairs(q, idx, pairs, experts, order, place, passes, at.pass_rows);
        const auto run_wm = [&]<QuantCode QC, int G>() {
            if (at.pass_rows == 128) {
                return moe_gemm_w4a8_t<QC, G, 4>(q, x, order, passes, gate, up, down, xq, x_scales, x_sums, hq,
                                                 h_scales, h_sums, y, pairs, at.pairs_pad, slots, experts, w.inter,
                                                 w.hidden);
            }
            return moe_gemm_w4a8_t<QC, G, 2>(q, x, order, passes, gate, up, down, xq, x_scales, x_sums, hq, h_scales,
                                             h_sums, y, pairs, at.pairs_pad, slots, experts, w.inter, w.hidden);
        };
        const auto run_g = [&]<QuantCode QC>() {
            if (w.gate_up.group == 64) return run_wm.template operator()<QC, 64>();
            return run_wm.template operator()<QC, 128>();
        };
        if (w.gate_up.biases != nullptr) {
            run_g.template operator()<QuantCode::Q4>();
        } else {
            run_g.template operator()<QuantCode::Q4Sym>();
        }
        return {y, place};
    }
    const MoeScratch at(w, pairs);
    char* base = static_cast<char*>(scratch);
    auto* order = reinterpret_cast<int32_t*>(base + at.group.order);
    auto* passes = reinterpret_cast<int32_t*>(base + at.group.passes);
    auto* xh = reinterpret_cast<half*>(base + at.group.x);
    auto* sums = reinterpret_cast<half*>(base + at.group.sums);
    auto* place = reinterpret_cast<int32_t*>(base + at.place);
    auto* h = reinterpret_cast<half*>(base + at.h);
    auto* hsums = reinterpret_cast<half*>(base + at.hsum);
    auto* y = reinterpret_cast<float*>(base + at.y);
    group_pairs(q, idx, pairs, experts, order, place, passes);
    const int perm = w.gate_up.q4 ? 8 : 4;
    gather_x(q, x, nullptr, false, slots, order, pairs, w.hidden, w.gate_up.group, perm, xh, sums);
    gemm_dispatch(w.gate_up, [&]<QuantCode QC, int G>() {
        expert_gemm_quant_t<QC, G, GemmMode::Glu>(q, xh, sums, gate, up, order, passes, nullptr, h, hsums, pairs,
                                                  experts, w.inter, w.hidden, perm);
        expert_gemm_quant_t<QC, G, GemmMode::Ordered>(q, h, hsums, down, down, order, passes, y, nullptr, nullptr,
                                                      pairs, experts, w.hidden, w.inter, 0);
    });
    return {y, place};
}

}  // namespace xs::sycl_be

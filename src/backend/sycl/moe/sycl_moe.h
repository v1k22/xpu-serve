#pragma once

// The mixture-of-experts family of the SYCL backend's kernels: ExpertMatMul's GEMVs over a float or quantized bank,
// the grouping of (token, slot) pairs by expert that the grouped paths share, the grouped GEMM over a pack's bank on
// the matrix engines (expert_gemm_quant), and a whole MoE block of a softmax router and a shared expert run as a few
// launches (moe_block, sycl_moe_block.cpp). moe/sycl_expert_matmul.h picks among the ExpertMatMul paths.

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"

namespace xs::sycl_be {

// out [T, S, N] = x[t] (per_slot: x[t, s]) @ w[idx[t, s]]^T, w [E, N, K]; expert ids outside [0, E) read expert 0.
template <typename W, typename I>
void expert_matmul(sycl::queue& q, const float* x, bool per_slot, const W* w, const I* idx, float* out, int64_t tokens,
                   int64_t slots, int64_t experts, int64_t n, int64_t k);

// ExpertMatMul over a quantized expert bank (rows = E * N of K columns; a pack's q8 / q4, or a GGUF block format
// through expert_matmul_block): out [T, S, N], x [T, K] or (per_slot) [T, S, K], expert ids outside [0, E) read
// expert 0. Up to kExpertPairsDirect (token, slot) pairs run in one launch with no grouping pass before it: a GEMV
// each, or for a block format on the matrix engines (`xmx_units`: the device's compute units, 0 without them or in
// f32 precision) a GEMV per expert over its pairs, up to four at a time, x read in f16. More pairs are grouped by
// expert on the device in `grouping` (expert_grouping_bytes) so an expert's rows are read once per kGemvMaxRows of
// its pairs. The direct path covers a decode step of several requests and a speculative verify (up to kGemvMaxRows
// tokens with eight experts each): the grouped path's 8-row GEMV streams a weight at well under half the one-row
// GEMV's rate.
inline constexpr int64_t kExpertPairsDirect = 64;
size_t expert_grouping_bytes(int64_t pairs, int64_t experts);
// The expert pair `pair` reads: its id, or 0 when that is outside [0, E).
template <typename I>
inline int64_t expert_of(const I* idx, int64_t pair, int64_t experts) {
    const int64_t e = static_cast<int64_t>(idx[pair]);
    return e < 0 || e >= experts ? 0 : e;
}
// Groups the (token, slot) pairs by expert in `grouping` (expert_grouping_bytes): offsets [E + 1] at grouping + E,
// the experts that have pairs at grouping + 3 E + 1 and their number after them, the pairs in expert order at
// grouping + 4 E + 2 (the order inside an expert is not deterministic).
template <typename I>
void expert_group(sycl::queue& q, const I* idx, int64_t pairs, int64_t experts, int32_t* grouping);
inline const int32_t* expert_offsets(const int32_t* grouping, int64_t experts) { return grouping + experts; }
inline const int32_t* expert_active(const int32_t* grouping, int64_t experts) { return grouping + 3 * experts + 1; }
inline const int32_t* expert_active_count(const int32_t* grouping, int64_t experts) {
    return grouping + 4 * experts + 1;
}
inline const int32_t* expert_order(const int32_t* grouping, int64_t experts) { return grouping + 4 * experts + 2; }
// rows [pairs, K] in CT: row i is x's row for pair order[i] (x [T, K], or per_slot [T, S, K]).
template <typename CT>
void expert_gather_rows(sycl::queue& q, const float* x, bool per_slot, int64_t slots, const int32_t* order,
                        int64_t pairs, int64_t k, CT* rows);
// out row order[i] (of [pairs, N]) = rows row i.
void expert_scatter_rows(sycl::queue& q, const float* rows, const int32_t* order, int64_t pairs, int64_t n, float* out);
template <typename I>
void expert_matmul_quant(sycl::queue& q, const float* x, bool per_slot, const QuantWeight& w, const I* idx, float* out,
                         int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k, int32_t* grouping,
                         int64_t xmx_units);

// The same for many pairs over a pack's q8 / q4 bank on the matrix engines (sycl_expert_gemm.cpp; needs xmx_device):
// the pairs grouped by expert into passes of up to 32 of an expert's pairs, their rows of x gathered in f16, and each
// work-group's lanes turning their features' codes straight into DPAS operands, so the bank is read once per pass and
// never written out. x is read in f16; the codes, scales and biases exactly (a group's scale and bias apply to its
// sums in f32). Groups 32, 64 and 128, K a multiple of 32, any E and N; x 16-byte aligned. `scratch`
// (expert_gemm_quant_scratch bytes, 64-byte aligned) holds the grouping, the passes, x in f16 and its sums per group
// while it runs: pairs * (2 K + 4 max(32, K / group) + 4) bytes and about 12 more a pass.
// The same bits run to run, whatever the order the pairs are grouped in.
bool expert_gemm_quant_fits(const QuantWeight& w, int64_t pairs, int64_t experts, int64_t n, int64_t k);
size_t expert_gemm_quant_scratch(int64_t pairs, int64_t experts, int64_t k, int64_t group);
template <typename I>
void expert_gemm_quant(sycl::queue& q, const float* x, bool per_slot, const QuantWeight& w, const I* idx, float* out,
                       int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k, void* scratch);

// ---- A whole MoE block (sycl_moe_block.cpp; the session's plan_moe finds blocks::moe's ops in a program) ----
//
// out [T, H] = sum over the k experts a row picks of w_j y_j, plus sigmoid(x . w_s) y_shared when there is a shared
// expert, where the picks are TopK(Softmax(logits), k) (ties to the lower index), w_j their probabilities divided by
// their sum, and y_e = down_e(silu(gate_e(x)) * up_e(x)) with gate_e and up_e the rows of the fused bank [E, 2 I, H]
// (gate rows first). The shared expert (gate and up [I, H], down [H, I]) runs as one more expert, E, beside the routed
// ones in the same launches. Reads x [T, H] and the router's logits [T, E] (f32); the weights a pack's q8 / q4 (affine
// or symmetric) of one format and group (32, 64 or 128), without AWQ input scales.
//   - Up to kMoeBlockRows rows (a decode step, a speculative verify): one route launch (each row's picks and weights,
//     the step's experts each listed once with the rows that picked it, the shared one last; the shared gate logit's
//     parts), gate_up over the listed experts (every row that picked one in each pass over its codes, silu(gate) * up
//     in the epilogue), down likewise times each row's weight, and a combine per row in its picks' order, the shared
//     expert last. An expert two rows share is read once; x and h in f32, the GEMV's arithmetic.
//   - Past them: the route by rows, the (row, pick) pairs and each row's shared pair grouped by expert, gate_up and
//     down as expert_gemm_quant's grouped GEMMs in the pairs' grouped order (h in f16, no gather or scatter between
//     them; x and h enter the matrix engines in f16), and the combine reading each row's pairs where the grouping put
//     them.
// No float atomics: every output element is one lane's sum in a fixed order, the same bits run to run.
inline constexpr int64_t kMoeBlockRows = 8;
inline constexpr int64_t kMoeBlockMaxTopK = 16;
inline constexpr int64_t kMoeBlockMaxExperts = 512;
struct MoeBlockWeights {
    QuantWeight gate_up;  // [E, 2 I, H]
    QuantWeight down;     // [E, H, I]
    QuantWeight shared_gate, shared_up, shared_down;  // [I, H], [I, H], [H, I]; shared_gate.codes null: none
    const void* shared_logit = nullptr;  // [H]: the shared expert's weight is sigmoid(x . shared_logit); null: 1
    bool shared_logit_f16 = false;       // f16, else f32
    int64_t experts = 0, inter = 0, hidden = 0, top_k = 0;
    bool shared() const { return shared_gate.codes != nullptr; }
};
// Whether moe_block takes these weights (and, `rows` > kMoeBlockRows, that many rows): the formats above, H and I
// multiples of 256, E up to kMoeBlockMaxExperts, k up to kMoeBlockMaxTopK, the codes 64-byte aligned.
bool moe_block_fits(const MoeBlockWeights& w, int64_t rows);
size_t moe_block_scratch(const MoeBlockWeights& w, int64_t rows, bool w4a8 = false);
// `scratch`: moe_block_scratch(w, rows, w4a8) bytes, 64-byte aligned; x 16-byte aligned.
void moe_block(sycl::queue& q, const float* x, const float* logits, const MoeBlockWeights& w, float* out, int64_t rows,
               void* scratch, bool w4a8 = false);

// The grouped GEMMs of moe_block past kMoeBlockRows rows (sycl_expert_gemm.cpp) over its (row, slot) pairs, whose
// expert ids idx [rows, slots] (E: the shared expert) the route wrote: the pairs grouped by expert into passes, x
// gathered in that order, gate_up writing h [pairs, I] in f16 in that order with silu(gate) * up in its epilogue (and
// its sums per group), down reading it there and writing y [pairs, H] in f32 in that order; place [pairs]: where each
// pair's row of y is. `scratch`: moe_gemm_scratch bytes, 64-byte aligned; y and place point into it.
struct MoeGemmOut {
    const float* y = nullptr;
    const int32_t* place = nullptr;
};
size_t moe_gemm_scratch(const MoeBlockWeights& w, int64_t pairs, bool w4a8 = false);
MoeGemmOut moe_gemm(sycl::queue& q, const float* x, const int32_t* idx, const MoeBlockWeights& w, int64_t rows,
                    int64_t slots, void* scratch, bool w4a8 = false);

}  // namespace xs::sycl_be

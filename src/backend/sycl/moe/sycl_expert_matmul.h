#pragma once

// ExpertMatMul of the SYCL backend over a whole bank: the expert GEMVs for few (token, expert) pairs, the
// matrix-engine GEMMs over a bank's codes for many, oneMKL's grouped GEMM where neither takes the bank.

#include <cstddef>
#include <cstdint>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"
#include "backend/sycl/gemm/sycl_matmul.h"
#include "backend/sycl/moe/sycl_moe.h"

namespace xs::sycl_be {

// ExpertMatMul over a quantized bank (expert_matmul_quant's contract) along the path its pairs take. Up to
// kExpertPairsDirect: expert_matmul_quant's launch with no grouping before it. Beyond, on the matrix engines, a GGUF
// block format is read in passes of an expert's pairs (expert_gemm_block_xmx), and so is a pack's q8 / q4
// (expert_gemm_quant), whatever their number. Any other bank (f32 precision, a shape those do not take): the
// grouped GEMV of expert_matmul_quant, or from kExpertPairsGemm pairs up oneMKL, each expert's input rows gathered,
// the bank dequantized (to f16, or f32 in f32 precision) in runs of at most kExpertDequantBytes, and every expert's
// GEMM in one grouped gemm_batch.
inline constexpr int64_t kExpertPairsGemm = 256;
inline constexpr size_t kExpertDequantBytes = size_t{256} << 20;
template <typename I>
void expert_matmul_bank(sycl::queue& q, Scratch& scratch, const float* x, bool per_slot, const QuantWeight& w,
                        const I* idx, float* out, int64_t tokens, int64_t slots, int64_t experts, int64_t n,
                        int64_t k, const QuantMatmulPlan& plan);
// The bytes of scratch expert_matmul_bank takes for `pairs` (token, slot) pairs along that path (x 16-byte aligned, as
// the arena's values are), so a session can bill them before a step runs.
size_t expert_matmul_bank_scratch(const QuantWeight& w, int64_t pairs, int64_t experts, int64_t n, int64_t k,
                                  const QuantMatmulPlan& plan);
// The grouped GEMM over a float bank w [E, N, K] (expert_matmul's contract) whose type is the GEMM's (f16, or f32 in
// f32 precision): its rows are read where they are.
template <typename W, typename I>
void expert_matmul_gemm(sycl::queue& q, Scratch& scratch, const float* x, bool per_slot, const W* w, const I* idx,
                        float* out, int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k);

}  // namespace xs::sycl_be

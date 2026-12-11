#pragma once

// MatMul of the SYCL backend: hand-written kernels for few rows (decode), oneMKL GEMMs (XMX) beyond.

#include <cstddef>
#include <cstdint>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"
#include "backend/sycl/gemm/sycl_gemm.h"

namespace xs::sycl_be {

// y [M, N] = x [M, K] @ w [N, K]^T
template <typename W>
void matmul(sycl::queue& q, Scratch& scratch, const float* x, const W* w, float* y, int64_t m, int64_t n, int64_t k);
// The same through the GEMM path with x already in f16 (M > kGemvMaxRows).
void matmul_half_x(sycl::queue& q, const half* x, const half* w, float* y, int64_t m, int64_t n, int64_t k);
// y [M, N] += x [M, K] @ w [N, K]^T through the GEMM path (M > kGemvMaxRows); x in f16, or f32 (converted in scratch).
template <typename X>
void matmul_accumulate(sycl::queue& q, Scratch& scratch, const X* x, const half* w, float* y, int64_t m, int64_t n,
                       int64_t k);
// The GEMM path writing y in f16 (an attention operand); x in f32 (converted in scratch) or f16.
template <typename X>
void matmul_half_y(sycl::queue& q, Scratch& scratch, const X* x, const half* w, half* y, int64_t m, int64_t n,
                   int64_t k);

// How a quantized matmul runs: up to kGemvMaxRows rows the GEMV, or from xmx_gemv_rows rows (q8: xmx_q8_rows) up to
// xmx_max_rows its matrix-engine version (gemv_quant_xmx, whose cost hardly grows with the rows: a speculative verify,
// a decode step of several requests, a block drafter's block); beyond, a matrix-engine kernel that dequantizes the
// weight on the way (quant_gemm for a few rows, quant_gemm_tiled for many) or, past those, the weight dequantized once
// to f16 (f32 in f32 precision) and multiplied by oneMKL's GEMM. The paths past the GEMV read x in f16. A GGUF block
// format takes the GEMV, from xmx_block_rows rows its matrix-engine version (gemv_block_xmx), up to few_rows rows that
// kernel over tiles of 8 rows (gemm_block_xmx), or the dequantized weight.
enum class QuantPath : uint8_t { Gemv, GemvXmx, FewRows, Tiled, W4A8, Dequant };
constexpr int64_t kTiledLongK = 4096;  // QuantMatmulPlan::tiled_rows_long_k
struct QuantMatmulPlan {  // what the device favours, set once per session
    bool f32 = false;           // f32 precision: the GEMV, else dequantize to f32 and oneMKL
    int64_t xmx_gemv_rows = 0;  // gemv_quant_xmx on q4 from this many rows up to xmx_max_rows (0: never)
    int64_t xmx_q8_rows = 0;    // the same on q8
    int64_t xmx_max_rows = kGemvMaxRows;  // the most rows gemv_quant_xmx takes, at most kXmxMaxRows
    int64_t xmx_block_rows = 0;  // gemv_block_xmx likewise, for the GGUF block formats
    int64_t few_rows = 0;       // quant_gemm, gemm_block_xmx up to this many rows, at most kQuantGemmMaxRows (0: no)
    int64_t tiled_rows = 0;     // quant_gemm_tiled up to this many rows (0: never)
    int64_t tiled_rows_long_k = 0;  // and up to this many for K of kTiledLongK or more (0: tiled_rows)
    int64_t compute_units = 0;  // the matrix-engine kernels' split of K
    int64_t xmx_wide_from = 0;  // gemv_quant_xmx up to 8 rows: 256 registers from this many weight elements (0: all)
    XmxDevice xmx() const { return XmxDevice{compute_units, xmx_wide_from}; }
    bool block_float = false;   // GGUF block-format weights are decoded to floats as they are uploaded
    bool moe_block = false;     // a MoE block whose weights moe_block takes runs as its launches (plan_moe)
    bool w4a8 = false;          // opt-in W4A8 prefill GEMMs (s8 x s4 DPAS) on dense matmuls and MoE prefill
};
// The path for these shapes and this weight (x assumed 64-byte aligned; matmul_quant falls back to Dequant if not).
QuantPath quant_path(int64_t m, int64_t n, int64_t k, const QuantWeight& w, const QuantMatmulPlan& plan);
// Whether `count` quantized matmuls of one x at m rows run on gemv_quant_xmx (QuantPath::GemvXmx).
template <typename Y>
bool xmx_gemv(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan);
// Whether a gated MLP's gate and up (act(x @ wg^T) * (x @ wu^T)) at m rows run as one launch: on gemv_quant_xmx_glu
// where both would take gemv_quant_xmx, else up to kGemvMaxRows on gemv_quant_glu (`vector`).
enum class GluPath : uint8_t { None, Vector, Xmx };
GluPath glu_path(int64_t m, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, int64_t n, int64_t k,
                 const QuantMatmulPlan& plan);
// y [M, N] = x [M, K] @ dequant(w)^T along quant_path, or with `add` y += x @ dequant(w)^T (a residual folded in).
// x in f32 (converted in scratch where a path reads f16), or in f16 for M > kGemvMaxRows; y in f32, or in f16 for
// M > kGemvMaxRows (plan_half_values keeps such values in f16, saving the conversions). `add` needs an f32 y and
// M > kGemvMaxRows.
template <typename X, typename Y>
void matmul_quant(sycl::queue& q, Scratch& scratch, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n,
                  int64_t k, const QuantMatmulPlan& plan, bool add = false);
// The most scratch a matmul of x [m, k] in f16 (`half_x`) or f32 by w [n, k] takes (matmul, matmul_accumulate,
// matmul_half_y, matmul_quant and its parts): `w` a device-quantized weight, or null for a float one, f16 or not
// (`half_w`); x 64-byte aligned. For the device memory a step is billed (SyclSession::reserve).
size_t matmul_scratch_bytes(int64_t m, int64_t n, int64_t k, const QuantWeight* w, bool half_w, bool half_x,
                            const QuantMatmulPlan& plan);

// Whether `count` quantized matmuls of one x at m rows all take quant_gemm (QuantPath::FewRows) and so can share a
// launch (quant_gemm_parts); x assumed 64-byte aligned. (Those that take gemv_quant_xmx share its launch: xmx_gemv.)
template <typename Y>
bool quant_parts_few_rows(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan);
// y_p [M, N_p] = x @ dequant(w_p)^T for such parts in one launch; x in f32 (converted once in scratch) or f16. An f16
// x that is not 64-byte aligned runs each part by matmul_quant instead.
template <typename X, typename Y>
void matmul_quant_parts(sycl::queue& q, Scratch& scratch, const X* x, const QuantPart<Y>* parts, int count, int64_t m,
                        int64_t k, const QuantMatmulPlan& plan);

}  // namespace xs::sycl_be

#pragma once

// MatMul and Attention of the SYCL backend: hand-written kernels for few rows (decode), oneMKL GEMMs (XMX) beyond.

#include <cstddef>
#include <cstdint>

#include "backend/sycl/sycl_kernels.h"

namespace xs::sycl_be {

// Device scratch memory owned by the session. The pointer stays valid until the next get(); every op on the
// in-order queue may reuse it because ops run one after another.
class Scratch {
public:
    virtual ~Scratch() = default;
    virtual void* get(size_t bytes) = 0;
    // Like get(), in USM host memory (pinned, readable by the device), for small arrays the host writes and kernels
    // read (oneMKL's grouped GEMM parameters).
    virtual void* get_host(size_t bytes) = 0;
};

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
void matmul_half_y(sycl::queue& q, Scratch& scratch, const X* x, const half* w, half* y, int64_t m, int64_t n, int64_t k);

// How a quantized matmul runs: up to kGemvMaxRows rows the GEMV, or from xmx_gemv_rows rows (q8: xmx_q8_rows) its
// matrix-engine version (gemv_quant_xmx, whose cost hardly grows with the rows: a speculative verify, a decode step
// of several requests); beyond, a matrix-engine kernel that dequantizes the weight on the way (quant_gemm for a few
// rows, quant_gemm_tiled for many) or, past those, the weight dequantized once to f16 (f32 in f32 precision) and
// multiplied by oneMKL's GEMM. The paths past the GEMVs read x in f16. A GGUF block format takes the GEMV, from
// xmx_block_rows rows its matrix-engine version (gemv_block_xmx), up to few_rows rows that kernel over tiles of 8
// rows (gemm_block_xmx), or the dequantized weight.
enum class QuantPath : uint8_t { Gemv, GemvXmx, FewRows, Tiled, Dequant };
struct QuantMatmulPlan {  // what the device favours, set once per session
    bool f32 = false;           // f32 precision: the GEMV, else dequantize to f32 and oneMKL
    int64_t xmx_gemv_rows = 0;  // gemv_quant_xmx on q4 from this many rows up to kGemvMaxRows (0: never)
    int64_t xmx_q8_rows = 0;    // the same on q8
    int64_t xmx_block_rows = 0;  // gemv_block_xmx likewise, for the GGUF block formats
    int64_t few_rows = 0;       // quant_gemm, gemm_block_xmx up to this many rows, at most kQuantGemmMaxRows (0: no)
    int64_t tiled_rows = 0;     // quant_gemm_tiled up to this many rows (0: never)
    int64_t compute_units = 0;  // the matrix-engine kernels' split of K
    bool block_float = false;   // GGUF block-format weights are decoded to floats as they are uploaded
};
// The path for these shapes and this weight (x assumed 64-byte aligned; matmul_quant falls back to Dequant if not).
QuantPath quant_path(int64_t m, int64_t n, int64_t k, const QuantWeight& w, const QuantMatmulPlan& plan);
// Whether `count` quantized matmuls of one x (QuantGemvPart) at m <= kGemvMaxRows rows run on gemv_quant_xmx.
bool xmx_gemv(int64_t m, const QuantGemvPart* parts, int count, int64_t k, const QuantMatmulPlan& plan);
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
// launch (quant_gemm_parts); x assumed 64-byte aligned.
template <typename Y>
bool quant_parts_few_rows(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan);
// y_p [M, N_p] = x @ dequant(w_p)^T for such parts in one launch; x in f32 (converted once in scratch) or f16. An f16
// x that is not 64-byte aligned runs each part by matmul_quant instead.
template <typename X, typename Y>
void matmul_quant_parts(sycl::queue& q, Scratch& scratch, const X* x, const QuantPart<Y>* parts, int count, int64_t m,
                        int64_t k, const QuantMatmulPlan& plan);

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

// Auto: attention_rows up to kAttentionRowsMax queries; beyond, flash_attention or, one KV head at head_dim 256,
// mqa_attention where the device and shape allow them, GEMMs otherwise. Rows, Gemm and Flash force one (tests);
// Flash takes GEMMs where it does not fit.
enum class AttentionPath : uint8_t { Auto, Rows, Gemm, Flash };
inline constexpr int64_t kAttentionRowsMax = 8;
inline constexpr int64_t kKvChunkKeys = 65536;

struct AttentionPlan {
    AttentionPath path = AttentionPath::Auto;
    bool xmx = false;  // xmx_device(): the matrix-engine kernels run
    int64_t compute_units = 0;
    int64_t local_bytes = 0;  // of local memory an Xe core (mqa_attention_split)
    // GEMM path: bytes of scores and probabilities that stay in the device's cache between the GEMMs and the softmax
    // of a chunk of queries; 0 where streaming them through memory costs less than the smaller GEMMs (set per device).
    int64_t score_cache = 0;
    // A quantized cache of more visible keys than this goes to the fused kernel a chunk of them at a time
    // (attention_quantized); 0: always whole.
    int64_t kv_chunk = kKvChunkKeys;
};

// Keys and values in two parts, k / v holding the first `first_len` (an Attention over Concat(k1, k2) with the
// concats fused away). Only the GEMM path and mqa_attention take them: head_dim past the fused kernel's, more queries
// than the rows'.
struct KvSecond {
    const void* k = nullptr;
    const void* v = nullptr;
    int64_t first_len = 0;
};

// out [T, Hq, D] from q [T, Hq, D] and k, v [N, Hkv, D] (graph.h Attention). An f16 q takes a matrix path.
template <typename KV, typename QT = float>
void attention(sycl::queue& q, Scratch& scratch, const QT* qp, const KV* k, const KV* v, float* out,
               const AttentionShape& s, const AttentionPlan& plan, const KvSecond& second = {});
// True when attention() runs on the matrix engines (flash or GEMMs) for this shape: f16 operands welcome.
bool attention_matrix_path(const AttentionShape& s, AttentionPath path);
// attention() with q, k, v and out in f16, which the fused kernels take (flash_attention, mqa_attention): saves its
// consumer converting it (an output projection's GEMM). attention_half_out_shape: the shape alone takes them (the
// operands' addresses are checked as it runs); `two_parts`: the keys in two parts (KvSecond).
bool attention_half_out_shape(const AttentionShape& s, const AttentionPlan& plan, bool two_parts);
// The scratch attention() takes for shape `s` with k and v in f16 (`half_kv`) or f32 and q likewise, or
// attention_half_out (`half_out`), keys in two parts or not; its operands aligned as the arena places them. Not the
// quantized cache's kv_scratch. For the device memory a step is billed (SyclSession::reserve).
size_t attention_scratch_bytes(const AttentionShape& s, const AttentionPlan& plan, bool half_kv, bool half_q,
                               bool half_out, bool two_parts);
void attention_half_out(sycl::queue& q, Scratch& scratch, const half* qp, const half* k, const half* v, half* out,
                        const AttentionShape& s, const AttentionPlan& plan, const KvSecond& second = {});

// attention() over a quantized KV cache. The rows path reads the codes; the matrix paths first decode the keys and
// values the queries can see to CT in `kv_scratch` (a second scratch: they use `scratch` for their own buffers), on
// the fused kernel a chunk of plan.kv_chunk keys at a time past that many, each chunk's partial softmax merged into
// the rows' (the scratch stays a chunk's whatever the context). A TurboQuant format's rows decode rotated: the queries
// are rotated to meet the keys, the output rotated back.
template <typename CT>
void attention_quantized(sycl::queue& q, Scratch& scratch, Scratch& kv_scratch, const float* qp, const KvQuantized& kv,
                         float* out, const AttentionShape& s, const AttentionPlan& plan);
// What attention_quantized<CT> (CT f16: `half_ct`) takes of `scratch` and of `kv_scratch` for shape `s` over keys and
// values in `formats`. For the device memory a step is billed (SyclSession::reserve).
struct AttentionScratch {
    size_t scratch = 0;
    size_t kv_scratch = 0;
};
AttentionScratch attention_quantized_scratch_bytes(const AttentionShape& s, const AttentionPlan& plan,
                                                   const quant::KvFormats& formats, bool half_ct);

// Attention of `count` segments of a step over several sequences in one launch of the per-row kernel (decode): `segs`
// in device memory, `s` the shape of a segment of the most rows and keys any has, `rows` the step's tokens. A float
// cache of KV, or with KV = void a quantized one of `formats`. attention_segments_fit: the shape takes that path.
bool attention_segments_fit(const AttentionShape& s, const AttentionPlan& plan);
template <typename KV>
void attention_segments(sycl::queue& q, Scratch& scratch, const float* qp, const AttentionSegment* segs, int64_t count,
                        int64_t rows, float* out, const AttentionShape& s, const quant::KvFormats& formats = {});

}  // namespace xs::sycl_be

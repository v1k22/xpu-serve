#pragma once

// Attention of the SYCL backend: the per-row kernel for few queries, the fused kernels on the matrix engines, or
// GEMMs through oneMKL beyond; over a float or a quantized KV cache.

#include <cstddef>
#include <cstdint>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"
#include "quant/kv_format.h"
#include "tensor/dtype.h"

namespace xs::sycl_be {

// Auto: at head_dim 256 over an f16 or int8 cache, where the plan and the shape allow them, paged_attention up to
// kPagedAttentionRowsMax queries (over an f16 cache, more than kAttentionRowsMax queries from 8,192 keys) and
// flash256_attention beyond; at head_dim <= 128 on the matrix engines where flash_attention fits, flash_attention from
// 2 queries over an f16 cache and from 8 over a quantized cache; else attention_rows up to kAttentionRowsMax queries;
// beyond, flash_attention or, one KV head at head_dim 256, mqa_attention where the device and shape allow them, GEMMs
// otherwise. Rows, Gemm, Flash and Paged force one (tests): Flash the fused kernels (flash256_attention at head_dim 256
// for any number of queries), GEMMs where they do not fit; Paged paged_attention where it fits, else what Auto takes.
enum class AttentionPath : uint8_t { Auto, Rows, Gemm, Flash, Paged };
inline constexpr int64_t kAttentionRowsMax = 8;
inline constexpr int64_t kKvChunkKeys = 65536;

struct AttentionPlan {
    AttentionPath path = AttentionPath::Auto;
    bool xmx = false;  // xmx_device(): the matrix-engine kernels run
    // q may enter the matrix engines in f16, so paged_attention and flash256_attention run: the matrix engines, and a
    // session at f16 precision (q in f16 is the precision of the cache it reads)
    bool f16_queries = false;
    int64_t compute_units = 0;
    int64_t local_bytes = 0;  // of local memory an Xe core (mqa_attention_split)
    // GEMM path: bytes of scores and probabilities that stay in the device's cache between the GEMMs and the softmax
    // of a chunk of queries; 0 where streaming them through memory costs less than the smaller GEMMs (set per device).
    int64_t score_cache = 0;
    // A quantized cache of more visible keys than this goes to the fused kernel a chunk of them at a time
    // (attention_quantized); 0: always whole.
    int64_t kv_chunk = kKvChunkKeys;
    // Qwen4's sparse attention: queries a call attends to on its decode kernel (sycl_qsa.h qsa_attention, at most
    // kQsaDecodeRows); 0 on an integrated GPU (Arc B390), where the per-unit kernel is as fast at one query and faster
    // at more.
    int64_t qsa_decode_rows = 3;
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
bool attention_matrix_path(const AttentionShape& s, const AttentionPlan& plan, bool half_kv = true);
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

// Attention of `count` segments of a step over several sequences in one launch of the per-row kernel or of the paged
// one (decode): `segs` in device memory, `s` the shape of a segment of the most rows and keys any has, `rows` the
// step's tokens. A float cache of KV, or with KV = void a quantized one of `formats`. attention_segments_fit: the
// shape takes one of them over a cache of `kv_dtype` (F16, F32, or U8: codes in `formats`).
bool attention_segments_fit(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                            const quant::KvFormats& formats);
// attention() and attention_quantized() run the shape on paged_attention over a cache of `kv_dtype` (as above);
// attention_esimd_runs: on paged_attention or flash256_attention.
bool attention_paged_runs(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                          const quant::KvFormats& formats);
bool attention_esimd_runs(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                          const quant::KvFormats& formats);
template <typename KV>
void attention_segments(sycl::queue& q, Scratch& scratch, const float* qp, const AttentionSegment* segs, int64_t count,
                        int64_t rows, float* out, const AttentionShape& s, const AttentionPlan& plan,
                        const quant::KvFormats& formats = {});

}  // namespace xs::sycl_be

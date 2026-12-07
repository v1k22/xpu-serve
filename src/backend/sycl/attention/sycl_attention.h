#pragma once

// The attention family of the SYCL backend's kernels: the attention shape; the per-row kernel for few queries over
// a float or quantized cache and the merge of its splits; the fused kernels on the matrix engines (flash, long, mqa,
// block); the GEMM path's steps; a KV cache's appends and quantized formats; RoPE. attention/sycl_attention_paths.h
// picks among them; Qwen4's sparse attention is sycl_qsa.h.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"
#include "quant/kv_format.h"

namespace xs::sycl_be {

// A segment's rows of k and v, and where they go in its sequence's cache: f16 values, or a quantized format's codes
// and their scales (quantize_kv_segments).
struct KvSegment {
    void* k = nullptr;
    void* v = nullptr;
    void* k_scales = nullptr;
    void* v_scales = nullptr;
    int64_t first = 0;
    int64_t tokens = 0;
};
// The KV appends of `count` segments in one launch: k and v [T, row] as f16 at each segment's place.
void append_kv_segments(sycl::queue& q, const float* k, const float* v, const KvSegment* segs, int64_t count,
                        int64_t max_tokens, int64_t row);

struct AttentionShape {
    int64_t tokens = 0;    // T, queries
    int64_t q_heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    int64_t kv_len = 0;    // N, keys
    float scale = 1.0f;
    float softcap = 0.0f;
    int64_t window = 0;  // > 0: keys within window - 1 of the query, before it (and after it when not causal)
    bool causal = true;
    const float* key_bias = nullptr;  // [N], added to key j's scores (non-causal only); null: none
    int64_t block = 0;                // > 0: queries see the keys of their own run of `block` tokens (T == N)
    // [T] (T == N, not causal): token i sees token j iff either is in group 0 or both share a group; null: none
    const int32_t* groups = nullptr;
    // Causal with a relative bias and a sink (graph.h, AttentionAttrs::rel_extent): rel [T, Hq, rel_extent] by how
    // far back a key sits, and sink [T, Hq], one more logit of the softmax without a value; null: none
    const float* rel = nullptr;
    int64_t rel_extent = 0;
    const float* sink = nullptr;
    // Not causal with a window: every query sees the step's keys and the `window` before the step (graph.h,
    // AttentionAttrs::anchored)
    bool anchored = false;
    // [T, 2] (causal): (back, ahead) a query: query i also sees the step's keys up to ahead past its position, which
    // the window does not bound, and the keys back behind it past the window (graph.h, AttentionAttrs::reaching);
    // null: none
    const int32_t* reach = nullptr;
};
// Whether query i sees key j under the tokens' groups (graph.h, AttentionAttrs::grouped).
inline bool group_sees(const int32_t* groups, int64_t i, int64_t j) {
    const int32_t gi = groups[i], gj = groups[j];
    return gi == 0 || gj == 0 || gi == gj;
}
// The most keys one query sees.
inline int64_t attention_visible_keys(const AttentionShape& s) {
    if (s.block > 0) return s.block;
    if (s.window <= 0) return s.kv_len;
    if (s.anchored) return std::min(s.window + s.tokens, s.kv_len);
    return std::min(s.causal ? s.window : 2 * s.window - 1, s.kv_len);
}
// The per-row kernels cover these head dims; others take the GEMM path.
inline bool attention_rows_head_dim(int64_t d) {
    return d == 16 || d == 32 || d == 64 || d == 128 || d == 192 || d == 256 || d == 512;
}

// The keys or the values of a KV cache in a quantized format (quant/kv_format.h): rows [N * Hkv], each
// quant::kv_row_bytes of codes and of scales (I8: int8 codes and an f32 scale; TurboQuant: its codes and an f16 norm
// per 128 values).
struct KvStream {
    quant::KvFormat format = quant::KvFormat::I8;
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
};
struct KvQuantized {
    KvStream k, v;
};
// The pairs of formats the kernels read: both float, both the same quantized format, or int8 keys with TurboQuant
// values (the keys decide which keys a query attends to, so they are the side worth more bits).
bool kv_formats_supported(const quant::KvFormats& f);
// The codes and scales of x [rows, width] in `format`: the bits quant::round_trip_kv decodes its values from.
void quantize_kv(sycl::queue& q, quant::KvFormat format, const float* x, uint8_t* codes, uint8_t* scales, int64_t rows,
                 int64_t width);
// quantize_kv of `count` segments in one launch: x [T, heads * width], each segment's rows to its place for the keys,
// or with `values` for the values.
void quantize_kv_segments(sycl::queue& q, quant::KvFormat format, const float* x, const KvSegment* segs, bool values,
                          int64_t count, int64_t max_tokens, int64_t heads, int64_t width);
// out [rows, width] = the values the rows store. A TurboQuant format's stay rotated (kv_rotate): a query rotated the
// same way has the dot products of the originals, and a weighted sum of such rows is rotated back.
template <typename CT>
void dequantize_kv(sycl::queue& q, const KvStream& s, CT* out, int64_t rows, int64_t width);
// y [rows, width] = x with each group of 128 values rotated as the TurboQuant formats rotate a row, or rotated back
// (`inverse`); y may be x.
void kv_rotate(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, bool inverse);

// A segment of a step over several sequences for attention_rows: its rows of the queries and the output, its
// sequence's cache (the keys and the values as the cache's format stores them, with their scales where it has any)
// and the keys that cache holds.
struct AttentionSegment {
    const void* k = nullptr;
    const void* k_scales = nullptr;
    const void* v = nullptr;
    const void* v_scales = nullptr;
    int64_t first = 0;
    int64_t tokens = 0;
    int64_t kv_len = 0;
};

// How attention_rows lays a shape out: `rows` (token, query head) rows a work-group, `heads` query heads of each of
// rows / heads tokens, all sharing a KV head, so each key and value is read once for all of them; and its sub-groups.
struct RowsLayout {
    int rows = 1;
    int heads = 1;
    int sub_groups = 16;
};
RowsLayout attention_rows_layout(const AttentionShape& s);
// The fewest keys worth a split of their own (attention_rows' split shares a query's keys between work-groups).
inline constexpr int64_t kAttentionMinSplitKeys = 512;
// The work-groups of one split: the tokens' groups times the query heads' chunks.
int64_t attention_rows_units(const AttentionShape& s, const RowsLayout& layout);
// One work-group per (RowsLayout rows, split), an online softmax per row over its share of the keys its rows see.
// For few queries. split == 1 writes `out`; otherwise each work-group writes [D partial sums, max, denominator] per
// row to `part` ([T * Hq * split, D + 2]) and attention_combine merges them into `out` (flash-decoding for long
// contexts).
// With `segs` (in device memory), `count` segments of a step over several sequences in one launch: `s` then is the
// shape of a segment of the most rows and keys any has (its tokens, its kv_len), and each segment's queries, outputs,
// cache and keys its own (k and v only give the reader's type); `part` holds the step's rows.
template <typename KV>
void attention_rows(sycl::queue& q, const float* qp, const KV* k, const KV* v, float* out, const AttentionShape& s,
                    int64_t split, float* part, const AttentionSegment* segs = nullptr, int64_t count = 1);
// attention_rows reading a quantized cache: the codes of each key and value, decoded in registers.
void attention_rows_quantized(sycl::queue& q, const float* qp, const KvQuantized& kv, float* out,
                              const AttentionShape& s, int64_t split, float* part,
                              const AttentionSegment* segs = nullptr, int64_t count = 1);
template <typename OT>
void attention_combine(sycl::queue& q, const float* part, OT* out, int64_t rows, int64_t split, int64_t head_dim);
// acc [rows, D + 2]: partial rows as attention_combine reads them, merged with the `split` partial rows each row has in
// `part`; `first`: acc starts as their merge. attention_combine(acc, split 1) then gives the output.
void attention_merge(sycl::queue& q, const float* part, float* acc, int64_t rows, int64_t split, int64_t head_dim,
                     bool first);

// Decode attention on the matrix engines at head_dim 256 (sycl_paged_attention.cpp, adapted from Xenithium's grouped
// GQA decode): up to kPagedAttentionRowsMax queries of a sequence, causal, over its cache [N, Hkv, 256] in f16, or in
// int8 codes [N * Hkv, 256] with an f32 scale per row (KvFormat::I8, keys and values alike), read as consecutive
// 64-token tiles. A work-group per (group of rows, KV head, split of the context) reads each tile once for every
// query head of its rows (4, 6 or 8 a KV head): q.k and P.V on DPAS (q in f16; P as two f16 parts), an online
// softmax per head; the splits' partial rows (paged_attention_scratch_bytes of `part`) are merged in split order.
// Deterministic; a row's bits do not depend on the step's other rows. Nothing else of AttentionShape (no window,
// softcap, bias, groups, reach, sink, blocks). The caches 64-byte aligned (2D block loads).
inline constexpr int64_t kPagedAttentionRowsMax = 16;
bool paged_attention_shape_fits(const AttentionShape& s);
// The partial rows of `rows` query rows (the step's) over keys as many as s.kv_len.
size_t paged_attention_scratch_bytes(const AttentionShape& s, int64_t rows);
// out [rows, Hq, 256] f32 from q [rows, Hq, 256] f32. One sequence: `one` (its k, v and, int8, their scales; first 0,
// tokens and kv_len as s's), segs null. A step of several: `segs` (device memory), `count` of them, s the shape of a
// segment of the most tokens and keys any has, `rows` the step's. `compute_units`: the device's (the split of the
// context).
void paged_attention(sycl::queue& q, const float* qp, bool i8, const AttentionSegment& one,
                     const AttentionSegment* segs, int64_t count, int64_t rows, float* out, const AttentionShape& s,
                     float* part, int64_t compute_units);

// Causal attention of a chunk of queries over a sequence's cache on the matrix engines at head_dim 256
// (sycl_flash256_attention.cpp, adapted from Xenithium's prefill flash body): the cache [N, Hkv, 256] in f16, or in
// int8 codes [N * Hkv, 256] with an f32 scale per row (KvFormat::I8, keys and values alike), read as consecutive
// 64-token tiles staged once into local memory for every query head of a block of rows (4, 6 or 8 a KV head: 64, 40 or
// 32 rows); q.k and P.V on DPAS (q and P in f16), an online softmax per row; the last partial wave split over the
// blocks' tiles and merged in order (`scratch`: flash256_attention_scratch_bytes, or null for no split). Any number of
// queries T (the last T of kv_len keys). Deterministic. Nothing else of AttentionShape; the caches 64-byte aligned.
bool flash256_attention_shape_fits(const AttentionShape& s);
size_t flash256_attention_scratch_bytes(const AttentionShape& s);
// out [T, Hq, 256] f32 from q [T, Hq, 256] (f32 or f16) over `kv`'s k, v and, int8 (`i8`), their scales.
// `compute_units`: the device's (the tail split).
template <typename QT>
void flash256_attention(sycl::queue& q, const QT* qp, bool i8, const AttentionSegment& kv, float* out,
                        const AttentionShape& s, float* scratch, int64_t compute_units);

// Fused attention on the matrix engines (sycl_flash_attention.cpp): an online softmax over blocks of keys, the
// scores never leaving registers. head_dim up to 128, k and v f16, q f32 or f16. split > 1 shares each
// row's keys between work-groups, which write [D partial sums, max, denominator] rows to `part` (attention_combine's
// layout) instead of `out`.
// The device runs the matrix-engine kernels (this one and quant_gemm): f16 8x16x16 tiles accumulating f32 on 16-lane
// sub-groups (Xe2 and later).
bool xmx_device(const sycl::device& d);
// The shape and the operands' addresses suit it (head_dim, the 2D block loads' alignment and extents); the shape alone.
bool flash_attention_fits(const AttentionShape& s, const void* k, const void* v);
bool flash_attention_shape_fits(const AttentionShape& s);
// Work-groups per row's keys: enough to fill `compute_units`, at least two key blocks each.
int64_t flash_attention_split(const AttentionShape& s, int64_t compute_units);
// The keys of a launch over part of the cache: k and v hold keys [begin, end) of its kv_len (positions, masks and the
// relative bias stay the whole cache's), and with `partial` the launch writes partial rows to `part` even at split 1.
struct FlashKeys {
    int64_t begin = 0;
    int64_t end = -1;  // -1: kv_len
    bool partial = false;
};
// out in f32 or, with q in f16, in f16.
template <typename QT, typename OT>
void flash_attention(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, const AttentionShape& s,
                     int64_t split, float* part, const FlashKeys& keys = {});

// Fused attention over long sequences where every query sees every key, at head_dim 128 (sycl_long_attention.cpp: a
// DiT's image tokens): 128 query rows of a head a work-group, keys by blocks of 64, five times FlashKernel's rate at
// 4096 tokens. Not causal, no window, block, groups, reach, relative bias, sink or softcap; a key bias, GQA and any T
// and N (at least kLongAttentionMinTokens queries). q, k and v 64-byte aligned (2D block loads); q and out f32 or f16.
inline constexpr int64_t kLongAttentionMinTokens = 128;  // a work-group's rows: fewer leave the GPU idle
bool long_attention_shape_fits(const AttentionShape& s);
bool long_attention_fits(const AttentionShape& s, const void* q, const void* k, const void* v);
template <typename QT, typename OT>
void long_attention(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, const AttentionShape& s);

// Attention within blocks of 256 tokens at head_dim 72 with 16 heads of their own K / V, not causal, nothing else of
// AttentionShape (sycl_block_attention.cpp: SigLIP So400m's images, several in one launch). q, k, v f16, out f32 or
// f16; the operands 64-byte aligned.
bool block_attention_d72_fits(const AttentionShape& s, const void* q, const void* k, const void* v, const void* out);
template <typename OT>
void block_attention_d72(sycl::queue& q, const half* qp, const half* k, const half* v, OT* out,
                         const AttentionShape& s);

// Attention of one key / value head at head_dim 256, not causal (sycl_mqa_attention.cpp): all T * Hq query rows over
// the same keys on the matrix engines, the keys in two parts (k1 / v1 the first n1, k2 / v2 the rest of kv_len; null
// when none), an optional key bias and nothing else of AttentionShape. q f16, k and v f16, out f32.
bool mqa_attention_fits(const AttentionShape& s, const void* q, const void* k, const void* v, const void* k2,
                        const void* v2);
bool mqa_attention_shape_fits(const AttentionShape& s);
// Work-groups a row block's keys are split between: one wave of them over `compute_units` with `local_bytes` of local
// memory an Xe core. Past 1 the launch needs mqa_attention_scratch_bytes of scratch.
int64_t mqa_attention_split(const AttentionShape& s, int64_t first_len, int64_t compute_units, int64_t local_bytes);
size_t mqa_attention_scratch_bytes(const AttentionShape& s, int64_t split);
// out in f32 or f16.
template <typename OT>
void mqa_attention(sycl::queue& q, const half* qp, const half* k1, const half* v1, int64_t n1, const half* k2,
                   const half* v2, OT* out, const AttentionShape& s, int64_t split, float* scratch);

// Prefill attention for queries [t0, t0 + tc) through GEMMs, steps of attention_gemm (sycl_attention_paths.cpp):
// q -> [Hkv, tc, G, D] packed in CT
template <typename CT, typename QT>
void attention_pack_q(sycl::queue& q, const QT* qp, CT* packed, const AttentionShape& s, int64_t t0, int64_t tc);
// scores [Hkv, tc, G, keys] (keys [k_lo, k_lo + keys)) -> probabilities in CT, masked keys 0.
template <typename CT>
void attention_softmax(sycl::queue& q, const float* scores, CT* probs, const AttentionShape& s, int64_t t0, int64_t tc,
                       int64_t k_lo, int64_t keys);
// [Hkv, tc, G, D] -> out rows t0.. of [T, Hq, D]
void attention_unpack(sycl::queue& q, const float* packed, float* out, const AttentionShape& s, int64_t t0, int64_t tc);

// x [T, H, D] (f32 or f16); positions [T] or [T, sections]; inv_freq [rotary / (2 sections)]. With pair_axes
// [rotary / 2] (i32, device): one section, pair i rotated by positions[:, pair_axes[i]] and inv_freq [rotary / 2].
template <typename X, typename I, typename Y>
void rope(sycl::queue& q, const X* x, const I* positions, const float* inv_freq, Y* y, int64_t tokens,
          int64_t heads, int64_t dim, int64_t rotary, int64_t sections, const int32_t* pair_axes = nullptr,
          bool interleaved = false);

}  // namespace xs::sycl_be

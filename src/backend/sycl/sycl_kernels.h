#pragma once

// Device kernels of the SYCL backend. Every launcher enqueues on an in-order queue and returns without waiting.
// Activations are f32; weights and the KV cache are f16 or f32 (the W / KV template parameters). Shapes follow the
// step-graph op spec (graph/graph.h); callers have checked them.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include <sycl/sycl.hpp>

#include "quant/kv_format.h"
#include "util/error.h"

namespace xs::sycl_be {

using half = sycl::half;

inline constexpr int kMaxRank = 6;

enum class UnaryOp : uint8_t { Scale, Tanh, GeluTanh, Softcap, Sigmoid, Silu, Softplus, Clamp, Gelu, SignedSqrt };
// y = op(x); `a` is the scale factor, softcap or lower bound, `b` the upper bound.
// Elementwise and norm kernels write f32 or f16 (Y = float or half): an f16 output feeds a GEMM directly.
template <typename Y>
void unary(sycl::queue& q, UnaryOp op, const float* x, Y* y, int64_t n, float a, float b);

// y = act(x) * b, same shapes; act is Silu, GeluTanh or Sigmoid (a fused activation-times-gate).
template <typename X, typename Y>
void act_mul(sycl::queue& q, UnaryOp act, const X* x, const X* b, Y* y, int64_t n);

enum class BinaryOp : uint8_t { Add, Mul, Div };
// numpy broadcasting over at most kMaxRank dims: out shape and the element strides of a and b per out dim (0 where
// the operand is broadcast).
struct Broadcast {
    int rank = 0;
    int64_t out[kMaxRank] = {};
    int64_t stride_a[kMaxRank] = {};
    int64_t stride_b[kMaxRank] = {};
};
template <typename Y>
void binary(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, const Broadcast& shape);
// Fast paths: same shape, b repeating every `period` elements of a (a row vector over the leading dims), and each
// element of b held across a block of `block` elements of a (b of a's shape with trailing dims of 1).
template <typename Y>
void binary_same(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n);
template <typename Y>
void binary_period(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t period);
template <typename Y>
void binary_block(sycl::queue& q, BinaryOp op, const float* a, const float* b, Y* y, int64_t n, int64_t block);

// Rows of `width`.
void softmax(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width);
// The k largest per row of x [rows, width]: values and indices [rows, k], largest first, ties to the lower index.
// `scratch`: topk_scratch bytes (0 for most shapes: then it may be null).
size_t topk_scratch(int64_t rows, int64_t width);
void topk(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width, int64_t k,
          void* scratch);
// Sample (graph.h): a token of each row of logits [rows, width] for its draw (u, temperature, top_k, top_p), one
// work-group a row; width at most kSampleMaxWidth (the row sorted in local memory).
constexpr int64_t kSampleMaxWidth = 4096;
void sample(sycl::queue& q, const float* logits, const float* draws, int32_t* tokens, int64_t rows, int64_t width);
// SignMatMul (graph.h): y [M, N] = x [M, K] @ w^T for the one-bit weight of signs [N, K / 32] and scales [N], meant
// for a row or two of x. x is rounded to 12 bits of each row's largest magnitude. `scratch` (sign_matmul_scratch
// bytes, 64-byte aligned) holds a row's bit planes while it runs.
size_t sign_matmul_scratch(int64_t k);
void sign_matmul(sycl::queue& q, const float* x, const uint32_t* signs, const float* scales, float* y, int64_t m,
                 int64_t n, int64_t k, void* scratch);
// y's row t is x's row t - 1, its row 0 zeros; rows of `width` values.
void prev_row(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width);
// MhcRoute (graph.h) of `rows` router outputs z [rows, 2 s + s^2] (+ bias [2 s + s^2] when not null): pre and post
// [rows, s], mix [rows, s, s]. s is 2 or 4.
void mhc_route(sycl::queue& q, const float* z, const float* bias, float* pre, float* post, float* mix, int64_t rows,
               int64_t s, int iterations);
// out [lead, p, d] = m [lead, p, s] @ x [lead, s, d] per leading index, plus a [lead, p] (outer) y [lead, d] when a is
// not null.
void stream_mix(sycl::queue& q, const float* m, const float* x, const float* a, const float* y, float* out,
                int64_t lead, int64_t p, int64_t s, int64_t d);
// GatedStreamRead (graph.h): out [lead, d] = scale * sum_s sigmoid(u) x over u, x [lead, s, d].
void gated_stream_read(sycl::queue& q, const float* u, const float* x, float* out, int64_t lead, int64_t s,
                       int64_t d, float scale);
// GatedStreamWrite (graph.h): out [lead, s, d] = r + gain * sigmoid(scale * v [lead, s]) * y [lead, d].
void gated_stream_write(sycl::queue& q, const float* r, const float* v, const float* y, float* out, int64_t lead,
                        int64_t s, int64_t d, float scale, float gain);
// y [outer, inner] = the sum over the middle axis of x [outer, dim, inner].
void reduce_sum(sycl::queue& q, const float* x, float* y, int64_t outer, int64_t dim, int64_t inner);
// out [T, S, N] = x[t] (per_slot: x[t, s]) @ w[idx[t, s]]^T, w [E, N, K]; expert ids outside [0, E) read expert 0.
template <typename W, typename I>
void expert_matmul(sycl::queue& q, const float* x, bool per_slot, const W* w, const I* idx, float* out, int64_t tokens,
                   int64_t slots, int64_t experts, int64_t n, int64_t k);

// Rows of `width`: x / rms(x) [* w] [+ bias]; w and bias may be null. w holds w_rows rows of `width`: row r of x
// reads row r % w_rows.
template <typename Y>
void rms_norm(sycl::queue& q, const float* x, const float* w, const float* bias, Y* y, int64_t rows, int64_t width,
              float eps, int64_t w_rows = 1);
// graph.h's buffers: rows along an axis between a buffer [outer, dim, inner] (B float or half) and a value
// [outer, n, inner] f32, the rows from device i32s. read: out = the buffer's n rows from at[0]; write: x's rows
// [place[0], place[0] + place[1]) to the buffer's rows from place[2]. Rows past either end are left alone (read: 0).
template <typename B>
void buffer_read_rows(sycl::queue& q, const B* buf, float* out, int64_t outer, int64_t dim, int64_t n, int64_t inner,
                      const int32_t* at);
template <typename B>
void buffer_write_rows(sycl::queue& q, const float* x, B* buf, int64_t outer, int64_t n, int64_t dim, int64_t inner,
                       const int32_t* place);
// x [outer, width, inner]: each vector along `width` (at stride inner) / rms [* w] (a map's channels at each pixel).
template <typename Y>
void rms_norm_strided(sycl::queue& q, const float* x, const float* w, Y* y, int64_t outer, int64_t width,
                      int64_t inner, float eps);
// Rows of `width`: (x - mean) / sqrt(var + eps) * w + b; with `shift` (a row, or null), of x + shift.
template <typename Y>
void layer_norm(sycl::queue& q, const float* x, const float* shift, const float* w, const float* b, Y* y, int64_t rows,
                int64_t width, float eps);

// Concat as one copy kernel: `outer` rows, each the parts' rows (part k: bytes[k] from src[k] + o * bytes[k]) laid end
// to end in `out`. Up to kConcatParts parts.
inline constexpr int kConcatParts = 8;
struct ConcatParts {
    int count = 0;
    const void* src[kConcatParts] = {};
    size_t bytes[kConcatParts] = {};  // per outer row
};
void concat(sycl::queue& q, const ConcatParts& parts, void* out, int64_t outer);

template <typename T, typename I>
void gather(sycl::queue& q, const T* table, const I* ids, float* out, int64_t n, int64_t width);
// Rows of a table of 32-bit integers, copied as they are.
template <typename I>
void gather_bits(sycl::queue& q, const uint32_t* table, const I* ids, uint32_t* out, int64_t n, int64_t width);

// x [T, H, D] (f32 or f16); positions [T] or [T, sections]; inv_freq [rotary / (2 sections)]. With pair_axes
// [rotary / 2] (i32, device): one section, pair i rotated by positions[:, pair_axes[i]] and inv_freq [rotary / 2].
template <typename X, typename I, typename Y>
void rope(sycl::queue& q, const X* x, const I* positions, const float* inv_freq, Y* y, int64_t tokens,
          int64_t heads, int64_t dim, int64_t rotary, int64_t sections, const int32_t* pair_axes = nullptr,
          bool interleaved = false);

// For each of `outer` blocks: rows [begin, begin + len) of `dim` rows of `inner` elements of `elem` bytes.
void slice(sycl::queue& q, const void* x, void* y, size_t elem, int64_t outer, int64_t dim, int64_t begin, int64_t len,
           int64_t inner);

// out[i] = x[sum_d index_d(i) * stride[d]] with index_d over the out shape.
struct Permute {
    int rank = 0;
    int64_t out[kMaxRank] = {};
    int64_t stride[kMaxRank] = {};
};
void transpose(sycl::queue& q, const void* x, void* y, size_t elem, int64_t n, const Permute& p);

void to_half(sycl::queue& q, const float* x, half* y, int64_t n);
// Up to kCopyParts copies in one launch: dst[p][0, count[p]) = src[p][0, count[p]) (a queue memcpy each costs a
// launch of the driver's, several times a kernel's on an integrated GPU).
inline constexpr int kCopyParts = 4;
struct CopyPart {
    const float* src = nullptr;
    float* dst = nullptr;
    int64_t count = 0;
};
void copy_parts(sycl::queue& q, const CopyPart* parts, int count);

// y = x * min(1, threshold / (|x| + eps)), |x| the L2 norm of each row of `width` values (graph.h L2Clip).
void l2_clip(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, float threshold, float eps);
// y = x + beta[c] sin(alpha[c] x)^2 over n values, c = (i / inner) % channels (graph.h Snake).
void snake(sycl::queue& q, const float* x, const float* alpha, const float* beta, float* y, int64_t n,
           int64_t channels, int64_t inner);

// graph.h DynamicConv: x [T, C], w [K, C], taps [T, G, K]; the state as causal_conv's.
void dynamic_conv(sycl::queue& q, const float* x, const float* w, const float* taps, const float* state_in,
                  float* state_out, float* y, int64_t tokens, int64_t channels, int64_t kernel, int64_t groups);

// x [T, C], w [C, K]; reads the previous K-1 inputs from state_in [K-1, C] and writes the new ones to state_out.
// `silu` applies SiLU to the output (a fused Silu op).
void causal_conv(sycl::queue& q, const float* x, const float* w, const float* state_in, float* state_out, float* y,
                 int64_t tokens, int64_t channels, int64_t kernel, bool silu);

// Gated delta rule (graph.h GatedDelta). state_in / state_out [Hv, Dk, Dv]; Dk a multiple of 32 up to 512.
void gated_delta(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g, const float* beta,
                 const float* state_in, float* state_out, float* out, int64_t tokens, int64_t k_heads,
                 int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps);

// A segment of a step over several sequences (Session::run_segments) for an op with state: its rows of the op's
// inputs and outputs, and its sequence's state, read from `in` and written to `out`.
struct StateSegment {
    const float* in = nullptr;
    float* out = nullptr;
    int64_t first = 0;
    int64_t tokens = 0;
    // A step a truncate may cut back inside: where each per-token input of the op goes in the sequence's slot (its
    // replay, keep_segment_inputs); null otherwise.
    float* keep[4] = {};
};
// The per-token inputs of a stateful op over `count` segments, copied in one launch to each segment's keep[t]: input t
// is src[t] [T, row[t]].
struct SegmentInputs {
    const float* src[4] = {};
    int64_t row[4] = {};
    int count = 0;
};
void keep_segment_inputs(sycl::queue& q, const SegmentInputs& in, const StateSegment* segs, int64_t count,
                         int64_t max_tokens);
// causal_conv, dynamic_conv and gated_delta over `count` segments in one launch: `segs` in device memory, `max_tokens`
// the most rows a segment has. gated_delta_segments returns false, launching nothing, for a shape it does not take
// (Dk other than 64 or 128, Dv not a multiple of 16).
void causal_conv_segments(sycl::queue& q, const float* x, const float* w, const StateSegment* segs, int64_t count,
                          int64_t max_tokens, float* y, int64_t channels, int64_t kernel, bool silu);
void dynamic_conv_segments(sycl::queue& q, const float* x, const float* w, const float* taps, const StateSegment* segs,
                           int64_t count, int64_t max_tokens, float* y, int64_t channels, int64_t kernel,
                           int64_t groups);
bool gated_delta_segments(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                          const float* beta, const StateSegment* segs, int64_t count, int64_t max_tokens, float* out,
                          int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps);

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

// y [M, N] = x @ W^T for f16 weights packed once (sycl_packed_gemm.cpp), up to 4 weights that read one x ("parts",
// each its own y, N, row pitch and optional f32 bias) in one launch, the epilogue fused: y f16 or f32 = acc + bias,
// y f32 += acc + bias, or y f16 = gelu_tanh(acc + bias). x f16 [M, K], 64-byte aligned. packed_gemm_fits: the shape
// runs without splitting K (bit-identical results run to run) where it measured faster than oneMKL.
enum class PackedEpi : int { F16 = 0, F32 = 1, AccF32 = 2, GeluF16 = 3 };
inline constexpr int kPackedParts = 4;
struct PackedPart {
    void* y = nullptr;
    const float* bias = nullptr;
    int64_t n = 0;
    int64_t ldy = 0;
};
size_t packed_gemm_bytes(std::span<const int64_t> ns, int64_t k);
void packed_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                      void* packed);
bool packed_gemm_fits(int64_t m, std::span<const int64_t> ns, int64_t k, PackedEpi epi);
void packed_gemm(sycl::queue& q, const half* x, const void* packed, std::span<const PackedPart> parts, int64_t m,
                 int64_t k, PackedEpi epi);

// Few-row GEMMs (kGemvMaxRows < M <= kQuantGemmMaxRows) for f16 weights packed once in their streaming order
// (sycl_few_gemm.cpp): x f16 [M, K] (64-byte aligned) times several weights of one x, each its own output and dtype
// (few_gemm_parts); out_f32 = r + g[n] * (x @ W^T) (few_gemm_residual, r and out distinct); f16 gelu_tanh(x @ Wg^T)
// * (x @ Wu^T) (few_gemm_geglu). A layout is for NQ feature tiles a work-group: 1 for parts and the residual, 2 for
// the GeGLU pair (its N_packed twice N). The partial sums of a K split add in a fixed order.
struct FewLayout {
    int nq = 2;
    int split = 1;
    int steps = 0;
    int L = 0;  // K steps a sub-group
    int U = 0;  // units (feature groups x split)
    int64_t rows = 0;  // of 16 dwords
};
struct FewOut {
    void* y = nullptr;
    int64_t n = 0;
    bool f16 = false;
};
FewLayout few_gemm_layout(int64_t n_packed, int64_t k, int nq);
size_t few_gemm_bytes(const FewLayout& l);
bool few_gemm_fits(int64_t m, int64_t n_packed, int64_t k, int nq);
void few_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                   const FewLayout& l, void* packed);
void few_gemm_pack_geglu(sycl::queue& q, const half* wg, const half* wu, int64_t n, int64_t k, const FewLayout& l,
                         void* packed);
void few_gemm_parts(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    std::span<const FewOut> outs);
void few_gemm_residual(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                       int64_t n, const float* r, const float* g, float* out);
void few_gemm_geglu(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    int64_t n, half* out);

// y [M, N] = gelu_tanh(x @ Wg^T) * (x @ Wu^T) on the matrix engines, neither product written (sycl_geglu_gemm.cpp):
// x f16 [M, K], the pair packed by geglu_pack from Wg, Wu f16 [N, K] into geglu_packed_bytes(N, K) of device memory.
bool geglu_gemm_fits(int64_t m, int64_t n, int64_t k);
size_t geglu_packed_bytes(int64_t n, int64_t k);
void geglu_pack(sycl::queue& q, const half* wg, const half* wu, void* packed, int64_t n, int64_t k);
template <typename Y>
void geglu_gemm(sycl::queue& q, const half* x, const void* packed, Y* y, int64_t m, int64_t n, int64_t k);

// Prefill attention for queries [t0, t0 + tc) through GEMMs, steps of attention_gemm (sycl_matmul.cpp):
// q -> [Hkv, tc, G, D] packed in CT
template <typename CT, typename QT>
void attention_pack_q(sycl::queue& q, const QT* qp, CT* packed, const AttentionShape& s, int64_t t0, int64_t tc);
// scores [Hkv, tc, G, keys] (keys [k_lo, k_lo + keys)) -> probabilities in CT, masked keys 0.
template <typename CT>
void attention_softmax(sycl::queue& q, const float* scores, CT* probs, const AttentionShape& s, int64_t t0, int64_t tc,
                       int64_t k_lo, int64_t keys);
// [Hkv, tc, G, D] -> out rows t0.. of [T, Hq, D]
void attention_unpack(sycl::queue& q, const float* packed, float* out, const AttentionShape& s, int64_t t0, int64_t tc);

// y [M, N] = x [M, K] @ w [N, K]^T for M <= kGemvMaxRows, reading each weight once.
inline constexpr int64_t kGemvMaxRows = 8;
template <typename W>
void gemv(sycl::queue& q, const float* x, const W* w, float* y, int64_t m, int64_t n, int64_t k);

// A quantized weight [N, K] on the device (pack formats, tensor.h QuantParams): Q8 codes int8 [N, K]; Q4 codes
// [N, K / 2] with the even column in the low nibble; f16 scales and (Q4) biases [N, K / group]; group >= 32.
// A Q4 weight without biases is symmetric: its codes are read around 8, value = scale * (code - 8) (QuantCode).
// Or, with `block` set, a weight in a GGUF block format (sycl_block_kernels.h) and none of the other fields: the
// GEMV, dequantize and gather below read it through the block kernels, and no other kernel takes it.
struct BlockWeight;
struct QuantWeight {
    bool q4 = true;
    const uint8_t* codes = nullptr;
    const half* scales = nullptr;
    const half* biases = nullptr;
    const float* input_scales = nullptr;  // AWQ: [K], multiplies column k of the dequantized weight; or null
    int64_t group = 0;
    const BlockWeight* block = nullptr;  // on the host; kernels never follow it
};
// y [M, N] = x [M, K] @ dequant(w)^T for M <= kGemvMaxRows; K a multiple of 32.
void gemv_quant(sycl::queue& q, const float* x, const QuantWeight& w, float* y, int64_t m, int64_t n, int64_t k);
// Up to kQuantGemvParts weights that read the same x, in one launch: y_p [M, N_p] = x @ dequant(w_p)^T. The parts
// match in how their codes read and in carrying AWQ input scales (quant_gemv_parts_match); groups and N may differ.
inline constexpr int kQuantGemvParts = 4;
template <typename Y>
struct QuantPart {
    QuantWeight w;
    Y* y = nullptr;
    int64_t n = 0;
};
using QuantGemvPart = QuantPart<float>;
// How a weight's codes become values: what the kernels' compile-time variants differ by.
enum class QuantCode {
    Q8,     // scale * code
    Q4,     // scale * code + bias
    Q4Sym,  // scale * (code - 8): no biases to read
};
constexpr bool quant_nibbles(QuantCode c) { return c != QuantCode::Q8; }
inline QuantCode quant_code(const QuantWeight& w) {
    return !w.q4 ? QuantCode::Q8 : w.biases != nullptr ? QuantCode::Q4 : QuantCode::Q4Sym;
}
// Calls f.template operator()<QC, AWQ>() for w's codes and whether it carries AWQ input scales (the kernels'
// compile-time variants). No symmetric weight carries them, so that variant is not compiled.
template <typename F>
void quant_dispatch(const QuantWeight& w, F&& f) {
    const bool awq = w.input_scales != nullptr;
    switch (quant_code(w)) {
        case QuantCode::Q8:
            return awq ? f.template operator()<QuantCode::Q8, true>() : f.template operator()<QuantCode::Q8, false>();
        case QuantCode::Q4:
            return awq ? f.template operator()<QuantCode::Q4, true>() : f.template operator()<QuantCode::Q4, false>();
        case QuantCode::Q4Sym:
            XS_CHECK(!awq, "sycl: a symmetric q4 weight with AWQ input scales");
            return f.template operator()<QuantCode::Q4Sym, false>();
    }
}
bool quant_gemv_parts_match(const QuantWeight& a, const QuantWeight& b);
// Under this many output rows in all (and a K of at least two lane strides a sub-group) the sub-groups of a
// work-group split K instead of taking rows of their own, which would leave most of the device idle.
inline constexpr int64_t kQuantSplitRows = 512;
void gemv_quant_parts(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k);
// The same on the matrix engines (sycl_quant_gemm.cpp; needs xmx_device): streaming the weight costs about the same
// at any M up to kGemvMaxRows, where the GEMV's arithmetic grows with M (it stays ahead at one or two rows). Parts
// all q4 or all q8, of one group size (32, 64 or 128) and AWQ-ness, N a multiple of 16 and K of 256
// (gemv_quant_xmx_fits). `scratch` (gemv_quant_xmx_scratch bytes, 64-byte aligned) holds x in f16 and its group sums
// while the launch runs.
bool gemv_quant_xmx_fits(const QuantGemvPart* parts, int count, int64_t k);
size_t gemv_quant_xmx_scratch(const QuantGemvPart* parts, int count, int64_t m, int64_t k);
void gemv_quant_xmx(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k,
                    int64_t compute_units, void* scratch);
// The same for kGemvMaxRows < M <= kQuantGemmMaxRows on the matrix engines (sycl_quant_gemm.cpp; needs xmx_device),
// x in f16: the weight is read once and dequantized on the way. `slices` sub-groups of a work-group divide K and add
// their partial sums in local memory (quant_gemm_slices picks enough to keep the memory busy).
inline constexpr int64_t kQuantGemmMaxRows = 64;
inline constexpr int64_t kQuantGemmMaxSlices = 8;
// The matrix-engine kernels read x by 2D block loads: its base 64-byte aligned (the *_fits checks cover the shapes and
// the weight).
bool block_load_aligned(const void* x);
bool quant_gemm_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w);
int64_t quant_gemm_slices(int64_t m, int64_t n, int64_t k, int64_t compute_units);
// With `add` the kernels add their product into y (a residual folded in) instead of storing it.
template <typename Y>
void quant_gemm(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                int64_t slices, bool add = false);
// Up to kQuantGemvParts weights that read the same x, in one launch (a launch costs about what streaming a megabyte
// does, so attention's q, k and v or an MLP's gate and up share one): parts that match as for the GEMV
// (quant_gemv_parts_match), each fitting quant_gemm; `slices` from quant_gemm_slices of their N together.
template <typename Y>
void quant_gemm_parts(sycl::queue& q, const half* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                      int64_t slices);
// The same for any number of rows (needs xmx_device): a work-group dequantizes each weight tile once into local
// memory for 512 rows, so the weight is read once per 512 rows and never written out in f16.
bool quant_gemm_tiled_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w);
template <typename Y>
void quant_gemm_tiled(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                      bool add = false);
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
inline const int32_t* expert_active_count(const int32_t* grouping, int64_t experts) { return grouping + 4 * experts + 1; }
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
// out [N, K] = dequant(w) as f16 or f32, for the GEMM path.
template <typename T>
void dequantize(sycl::queue& q, const QuantWeight& w, T* out, int64_t n, int64_t k);
// Rows of a quantized table [rows, width] by id, as f32.
template <typename I>
void gather_quant(sycl::queue& q, const QuantWeight& table, const I* ids, float* out, int64_t count, int64_t width);

}  // namespace xs::sycl_be

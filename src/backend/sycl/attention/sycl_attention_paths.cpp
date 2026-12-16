// Attention along its paths (AttentionPath): the per-row kernel, split between work-groups over a long cache; the
// fused kernels on the matrix engines; or GEMMs through oneMKL over chunks of queries. A quantized cache's codes are
// read by the per-row kernel, or decoded for the others (past AttentionPlan::kv_chunk keys a chunk at a time).

#include "backend/sycl/attention/sycl_attention_paths.h"

#include <algorithm>
#include <type_traits>
#include <vector>

#include <oneapi/mkl/blas.hpp>

#include "backend/sycl/core/sycl_onemkl.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace blas = oneapi::mkl::blas::row_major;
using oneapi::mkl::transpose;

constexpr int64_t kScoreBudget = int64_t{512} << 20;  // bytes of scores + probabilities per attention chunk
constexpr int64_t kCacheChunkQueries = 64;            // fewest queries worth a chunk that fits the cache
constexpr int64_t kTargetSubGroups = 2560;            // decode attention: sub-groups to keep the GPU busy
constexpr int64_t kMinSplitKeys = kAttentionMinSplitKeys;

// c_h [M, N] = alpha * a_h [M, K] @ op(b_h) + beta * c_h for each of `heads` matrices a `stride` apart (op(b) is b^T,
// b [N, K], with `tb` trans; b [K, N] otherwise). One head is a plain GEMM, which launches faster than a batch of one.
template <typename A, typename C>
void gemm_heads(sycl::queue& q, transpose tb, int64_t m, int64_t n, int64_t k, float alpha, const A* a, int64_t lda,
                int64_t stride_a, const A* b, int64_t ldb, int64_t stride_b, float beta, C* c, int64_t ldc,
                int64_t stride_c, int64_t heads) {
    if (heads == 1) {
        blas::gemm(q, transpose::nontrans, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        blas::gemm_batch(q, transpose::nontrans, tb, m, n, k, alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                         stride_c, heads);
    }
}

// At head_dim <= 128 on the matrix engines, flash_attention's 8-row tiles beat the per-row kernel from 2 queries over
// an f16 cache (2-10x on the B60, 1.1-6.2x on the B390) and from 8 queries over a quantized cache (1.4-3.0x even after
// decoding the visible keys), while 1 query stays on the per-row kernel (docs/decisions/0047).
constexpr int64_t kFlashMinRowsF16 = 2;
constexpr int64_t kFlashMinRowsQuant = 8;

bool flash_replaces_rows(const AttentionShape& s, const AttentionPlan& plan, bool half_kv, bool quantized) {
    if (plan.path != AttentionPath::Auto || !plan.xmx || !half_kv) return false;
    if (!flash_attention_shape_fits(s)) return false;
    return s.tokens >= (quantized ? kFlashMinRowsQuant : kFlashMinRowsF16);
}

bool rows_path(const AttentionShape& s, const AttentionPlan& plan, bool half_kv, bool quantized) {
    if (!attention_rows_head_dim(s.head_dim)) return false;
    if (plan.path == AttentionPath::Rows) return true;
    const bool automatic = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Paged;
    if (!automatic || s.tokens > kAttentionRowsMax) return false;
    return !flash_replaces_rows(s, plan, half_kv, quantized);
}

// Over an f16 cache, steps of more rows than the per-row kernel takes over fewer keys than this run as fast or faster
// on the GEMM path, which keeps them; over an int8 cache, which the GEMM path decodes first, the paged kernel wins
// (docs/decisions/0047).
constexpr int64_t kPagedManyRowsKeys = 8192;

// The paged kernel takes the shape over an f16 cache (`f16_cache`) or int8 keys and values (the callers' part).
bool paged_path(const AttentionShape& s, const AttentionPlan& plan, bool f16_cache) {
    const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Paged;
    if (!want || !plan.f16_queries || !paged_attention_shape_fits(s)) return false;
    return !(f16_cache && plan.path == AttentionPath::Auto && s.tokens > kAttentionRowsMax &&
             s.kv_len < kPagedManyRowsKeys);
}

bool paged_formats(const quant::KvFormats& f) {
    return f.k == quant::KvFormat::I8 && f.v == quant::KvFormat::I8;
}

// flash256_attention takes the shape (over an f16 cache, or int8 keys and values: the callers' part): past the paged
// kernel's rows, which it runs faster or the GEMM path does (docs/decisions/0047); Flash forces it for any rows.
bool flash256_path(const AttentionShape& s, const AttentionPlan& plan) {
    const bool automatic = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Paged;
    const bool want = plan.path == AttentionPath::Flash || (automatic && s.tokens > kPagedAttentionRowsMax);
    return want && plan.f16_queries && flash256_attention_shape_fits(s);
}

// flash256_attention over one sequence's cache: k and v its f16 values or int8 codes, ks and vs the codes' scales.
template <typename QT>
void attention_flash256(sycl::queue& q, Scratch& scratch, const QT* qp, const void* k, const void* v, const void* ks,
                        const void* vs, float* out, const AttentionShape& s, const AttentionPlan& plan) {
    auto* part = static_cast<float*>(scratch.get(flash256_attention_scratch_bytes(s)));
    const AttentionSegment kv{k, ks, v, vs, 0, s.tokens, s.kv_len};
    flash256_attention(q, qp, ks != nullptr, kv, out, s, part, plan.compute_units);
}

// paged_attention over one sequence's cache: k and v its f16 values or int8 codes, ks and vs the codes' scales.
void attention_paged(sycl::queue& q, Scratch& scratch, const float* qp, const void* k, const void* v, const void* ks,
                     const void* vs, float* out, const AttentionShape& s, const AttentionPlan& plan) {
    auto* part = static_cast<float*>(scratch.get(paged_attention_scratch_bytes(s, s.tokens)));
    const AttentionSegment one{k, ks, v, vs, 0, s.tokens, s.kv_len};
    paged_attention(q, qp, ks != nullptr, one, nullptr, 1, s.tokens, out, s, part, plan.compute_units);
}

// The rows path's split of the keys: enough work-groups to fill the GPU, each with at least kMinSplitKeys keys.
int64_t rows_split(const AttentionShape& s) {
    const int64_t keys = attention_visible_keys(s);
    const RowsLayout layout = attention_rows_layout(s);
    const int64_t sub_groups = attention_rows_units(s, layout) * layout.sub_groups;
    return std::clamp<int64_t>(std::min(kTargetSubGroups / sub_groups, keys / kMinSplitKeys), 1, 64);
}

// The rows path (rows_split). `run(split, part)` launches the per-row kernel.
template <typename Run>
void attention_by_rows(sycl::queue& q, Scratch& scratch, float* out, const AttentionShape& s, const Run& run) {
    const int64_t rows = s.tokens * s.q_heads;
    const int64_t split = rows_split(s);
    if (split == 1) {
        run(int64_t{1}, static_cast<float*>(nullptr));
        return;
    }
    auto* part = static_cast<float*>(scratch.get(static_cast<size_t>(rows * split * (s.head_dim + 2)) * sizeof(float)));
    run(split, part);
    attention_combine(q, part, out, rows, split, s.head_dim);
}

}  // namespace

bool attention_matrix_path(const AttentionShape& s, const AttentionPlan& plan, bool half_kv) {
    const bool can_flash = half_kv && plan.f16_queries && flash_attention_shape_fits(s);
    if (rows_path(s, plan, can_flash, false)) return false;
    const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
    const bool fused = want && plan.xmx && can_flash;
    if (s.block > 0 && !fused) {
        AttentionShape one = s;
        one.block = 0;
        one.tokens = one.kv_len = s.block;
        return attention_matrix_path(one, plan, half_kv);
    }
    return true;
}

bool attention_paged_runs(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                          const quant::KvFormats& formats) {
    const bool paged_kv = kv_dtype == DType::F16 || (kv_dtype == DType::U8 && paged_formats(formats));
    return paged_kv && paged_path(s, plan, kv_dtype == DType::F16);
}

bool attention_esimd_runs(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                          const quant::KvFormats& formats) {
    const bool kv_fits = kv_dtype == DType::F16 || (kv_dtype == DType::U8 && paged_formats(formats));
    return kv_fits && (paged_path(s, plan, kv_dtype == DType::F16) || flash256_path(s, plan));
}

bool attention_segments_fit(const AttentionShape& s, const AttentionPlan& plan, DType kv_dtype,
                            const quant::KvFormats& formats) {
    const bool quantized = kv_dtype == DType::U8;
    const bool half_kv = kv_dtype == DType::F16 || (quantized && plan.f16_queries);
    return rows_path(s, plan, half_kv, quantized) || attention_paged_runs(s, plan, kv_dtype, formats);
}

template <typename KV>
void attention_segments(sycl::queue& q, Scratch& scratch, const float* qp, const AttentionSegment* segs, int64_t count,
                        int64_t rows, float* out, const AttentionShape& s, const AttentionPlan& plan,
                        const quant::KvFormats& formats) {
    if constexpr (std::is_same_v<KV, half> || std::is_void_v<KV>) {
        if (paged_path(s, plan, std::is_same_v<KV, half>) && (std::is_same_v<KV, half> || paged_formats(formats))) {
            auto* part = static_cast<float*>(scratch.get(paged_attention_scratch_bytes(s, rows)));
            paged_attention(q, qp, std::is_void_v<KV>, AttentionSegment{}, segs, count, rows, out, s, part,
                            plan.compute_units);
            return;
        }
    }
    // attention_by_rows' split over every segment's work-groups; the partial rows are the step's
    const RowsLayout layout = attention_rows_layout(s);
    const int64_t sub_groups = count * attention_rows_units(s, layout) * layout.sub_groups;
    const int64_t keys = attention_visible_keys(s);
    const int64_t split = std::clamp<int64_t>(std::min(kTargetSubGroups / sub_groups, keys / kMinSplitKeys), 1, 64);
    float* part = split == 1 ? nullptr
                             : static_cast<float*>(scratch.get(
                                   static_cast<size_t>(rows * s.q_heads * split * (s.head_dim + 2)) * sizeof(float)));
    if constexpr (std::is_void_v<KV>) {
        attention_rows_quantized(q, qp, KvQuantized{{formats.k}, {formats.v}}, out, s, split, part, segs, count);
    } else {
        attention_rows<KV>(q, qp, nullptr, nullptr, out, s, split, part, segs, count);
    }
    if (split > 1) attention_combine(q, part, out, rows * s.q_heads, split, s.head_dim);
}

template <typename KV, typename QT>
void attention(sycl::queue& q, Scratch& scratch, const QT* qp, const KV* k, const KV* v, float* out,
               const AttentionShape& s, const AttentionPlan& plan, const KvSecond& second) {
    const bool can_flash = std::is_same_v<KV, half> && second.k == nullptr && flash_attention_fits(s, k, v);
    const bool use_rows = rows_path(s, plan, can_flash, false);
    XS_CHECK(second.k == nullptr || (!use_rows && s.head_dim > 128),
             "sycl attention: keys in two parts take the GEMM path only");
    bool fused = false;  // the fused matrix-engine kernel runs this shape
    if constexpr (std::is_same_v<KV, half>) {
        const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
        fused = want && plan.xmx && can_flash && !use_rows;
    }
    if constexpr (std::is_same_v<KV, half> && std::is_same_v<QT, float>) {
        if (second.k == nullptr && paged_path(s, plan, true)) {
            attention_paged(q, scratch, qp, k, v, nullptr, nullptr, out, s, plan);
            return;
        }
    }
    if constexpr (std::is_same_v<KV, half>) {
        if (second.k == nullptr && flash256_path(s, plan)) {
            attention_flash256(q, scratch, qp, k, v, nullptr, nullptr, out, s, plan);
            return;
        }
    }
    if (s.block > 0 && !fused) {  // the fused kernel takes every block in one launch; the other paths one at a time
        XS_CHECK(second.k == nullptr && s.tokens == s.kv_len, "sycl attention: blocks need as many keys as queries");
        AttentionShape one = s;
        one.block = 0;
        one.tokens = one.kv_len = s.block;
        for (int64_t b0 = 0; b0 < s.tokens; b0 += s.block) {
            one.key_bias = s.key_bias != nullptr ? s.key_bias + b0 : nullptr;
            attention(q, scratch, qp + b0 * s.q_heads * s.head_dim, k + b0 * s.kv_heads * s.head_dim,
                      v + b0 * s.kv_heads * s.head_dim, out + b0 * s.q_heads * s.head_dim, one, plan);
        }
        return;
    }
    if (use_rows) {
        if constexpr (std::is_same_v<QT, float>) {
            attention_by_rows(q, scratch, out, s,
                              [&](int64_t split, float* part) { attention_rows(q, qp, k, v, out, s, split, part); });
            return;
        } else {
            fail("sycl attention: an f16 query takes a matrix path only");
        }
    }
    if constexpr (std::is_same_v<KV, half> && std::is_same_v<QT, half>) {
        // One key / value head at head_dim 256 (π0.5's prefix and expert): every query row on the matrix engines in
        // one launch, the keys of both parts read where they are.
        const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
        if (want && plan.xmx && second.k == nullptr && block_attention_d72_fits(s, qp, k, v, out)) {
            block_attention_d72(q, qp, k, v, out, s);  // SigLIP's images: each image's keys staged once
            return;
        }
        if (want && plan.xmx && mqa_attention_fits(s, qp, k, v, second.k, second.v)) {
            const int64_t first = second.k != nullptr ? second.first_len : s.kv_len;
            const int64_t split = mqa_attention_split(s, first, plan.compute_units, plan.local_bytes);
            const size_t bytes = mqa_attention_scratch_bytes(s, split);
            float* part = bytes > 0 ? static_cast<float*>(scratch.get(bytes)) : nullptr;
            mqa_attention(q, qp, k, v, first, static_cast<const half*>(second.k), static_cast<const half*>(second.v),
                          out, s, split, part);
            return;
        }
    }
    if constexpr (std::is_same_v<KV, half>) {
        // every query over every key of a long step at head_dim 128 (a DiT's): 128 rows a work-group
        const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
        if (want && plan.xmx && second.k == nullptr && long_attention_fits(s, qp, k, v)) {
            long_attention(q, qp, k, v, out, s);
            return;
        }
        if (fused) {
            const int64_t split = flash_attention_split(s, plan.compute_units);
            float* part = nullptr;
            if (split > 1) {
                part = static_cast<float*>(
                    scratch.get(static_cast<size_t>(s.tokens * s.q_heads * split * (s.head_dim + 2)) * sizeof(float)));
            }
            flash_attention(q, qp, k, v, out, s, split, part);
            if (split > 1) attention_combine(q, part, out, s.tokens * s.q_heads, split, s.head_dim);
            return;
        }
    }
    const int64_t group = s.q_heads / s.kv_heads;
    const int64_t d = s.head_dim;
    const int64_t hkv = s.kv_heads;
    const int64_t past = s.kv_len - s.tokens;
    const int64_t per_query =
        std::max<int64_t>(s.q_heads * s.kv_len * static_cast<int64_t>(sizeof(float) + sizeof(KV)), 1);
    // Queries a chunk: as many as the scratch budget holds, or, where the device's memory is the bound, as fit its
    // cache (AttentionPlan::score_cache) when that is a chunk worth its three launches.
    const int64_t budget = plan.score_cache / per_query >= kCacheChunkQueries ? plan.score_cache : kScoreBudget;
    const int64_t tc = std::clamp<int64_t>(budget / per_query, std::min<int64_t>(16, s.tokens), s.tokens);

    const size_t q_bytes = align_up(static_cast<size_t>(hkv * tc * group * d) * sizeof(KV));
    const size_t s_bytes = align_up(static_cast<size_t>(hkv * tc * group * s.kv_len) * sizeof(float));
    const size_t p_bytes = align_up(static_cast<size_t>(hkv * tc * group * s.kv_len) * sizeof(KV));
    const size_t o_bytes = align_up(static_cast<size_t>(hkv * tc * group * d) * sizeof(float));
    auto* base = static_cast<char*>(scratch.get(q_bytes + s_bytes + p_bytes + o_bytes));
    auto* packed_q = reinterpret_cast<KV*>(base);
    auto* scores = reinterpret_cast<float*>(base + q_bytes);
    auto* probs = reinterpret_cast<KV*>(base + q_bytes + s_bytes);
    auto* packed_o = reinterpret_cast<float*>(base + q_bytes + s_bytes + p_bytes);

    for (int64_t t0 = 0; t0 < s.tokens; t0 += tc) {
        const int64_t cur = std::min(tc, s.tokens - t0);
        int64_t k_lo = 0;
        int64_t k_hi = s.kv_len;
        if (s.causal) k_hi = s.reach != nullptr ? s.kv_len : past + t0 + cur;  // reaching: up to the step's last key
        if (s.anchored) {
            k_lo = std::max<int64_t>(0, past - s.window);
        } else if (s.window > 0) {
            k_lo = s.reach != nullptr ? 0 : std::max<int64_t>(0, past + t0 - s.window + 1);  // reaching: from the start
            if (!s.causal) k_hi = std::min<int64_t>(k_hi, past + t0 + cur - 1 + s.window);
        }
        const int64_t keys = k_hi - k_lo;
        const int64_t rows = cur * group;
        // The keys [k_lo, k_hi) in at most two parts: [k_lo, a_hi) of k / v, then [b_lo, k_hi) of the second.
        const int64_t first = second.k != nullptr ? second.first_len : s.kv_len;
        const int64_t n1 = std::max<int64_t>(0, std::min(k_hi, first) - k_lo);
        const int64_t b_lo = std::max(k_lo, first);
        const int64_t n2 = std::max<int64_t>(0, k_hi - b_lo);
        const KV* k2 = static_cast<const KV*>(second.k) + (b_lo - first) * hkv * d;
        const KV* v2 = static_cast<const KV*>(second.v) + (b_lo - first) * hkv * d;
        // One KV head and q already in KV's type: q's rows t0.. are the packed layout [1, cur, G, D].
        const KV* qa = packed_q;
        if constexpr (std::is_same_v<QT, KV>) {
            if (hkv == 1) qa = qp + t0 * s.q_heads * d;
        }
        if (qa == packed_q) attention_pack_q(q, qp, packed_q, s, t0, cur);
        if (n1 > 0) {
            gemm_heads(q, transpose::trans, rows, n1, d, s.scale, qa, d, rows * d, k + k_lo * hkv * d, hkv * d, d, 0.0f,
                       scores, keys, rows * keys, hkv);
        }
        if (n2 > 0) {  // the second part's scores: the columns after the first's
            gemm_heads(q, transpose::trans, rows, n2, d, s.scale, qa, d, rows * d, k2, hkv * d, d, 0.0f, scores + n1,
                       keys, rows * keys, hkv);
        }
        attention_softmax(q, scores, probs, s, t0, cur, k_lo, keys);
        // One KV head: the packed layout [1, cur, G, D] is the output's rows t0.. already, so the GEMM writes there.
        float* o = hkv == 1 ? out + t0 * s.q_heads * d : packed_o;
        if (n1 > 0) {
            gemm_heads(q, transpose::nontrans, rows, d, n1, 1.0f, probs, keys, rows * keys, v + k_lo * hkv * d, hkv * d,
                       d, 0.0f, o, d, rows * d, hkv);
        }
        if (n2 > 0) {  // adds the second part's P V
            gemm_heads(q, transpose::nontrans, rows, d, n2, 1.0f, probs + n1, keys, rows * keys, v2, hkv * d, d,
                       n1 > 0 ? 1.0f : 0.0f, o, d, rows * d, hkv);
        }
        if (hkv != 1) attention_unpack(q, packed_o, out, s, t0, cur);
    }
}

bool attention_half_out_shape(const AttentionShape& s, const AttentionPlan& plan, bool two_parts) {
    const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
    if (!want || !plan.xmx || rows_path(s, plan, !two_parts, false)) return false;
    return mqa_attention_shape_fits(s) ||
           (!two_parts && (flash_attention_shape_fits(s) || long_attention_shape_fits(s)));
}

void attention_half_out(sycl::queue& q, Scratch& scratch, const half* qp, const half* k, const half* v, half* out,
                        const AttentionShape& s, const AttentionPlan& plan, const KvSecond& second) {
    if (second.k == nullptr && block_attention_d72_fits(s, qp, k, v, out)) {
        block_attention_d72(q, qp, k, v, out, s);
        return;
    }
    if (mqa_attention_fits(s, qp, k, v, second.k, second.v)) {
        const int64_t first = second.k != nullptr ? second.first_len : s.kv_len;
        const int64_t split = mqa_attention_split(s, first, plan.compute_units, plan.local_bytes);
        const size_t bytes = mqa_attention_scratch_bytes(s, split);
        float* part = bytes > 0 ? static_cast<float*>(scratch.get(bytes)) : nullptr;
        mqa_attention(q, qp, k, v, first, static_cast<const half*>(second.k), static_cast<const half*>(second.v), out,
                      s, split, part);
        return;
    }
    if (second.k == nullptr && long_attention_fits(s, qp, k, v)) {
        long_attention(q, qp, k, v, out, s);
        return;
    }
    XS_CHECK(second.k == nullptr && flash_attention_fits(s, k, v),
             "sycl attention: an f16 output needs a fused kernel, which does not take this shape");
    const int64_t split = flash_attention_split(s, plan.compute_units);
    float* part = nullptr;
    if (split > 1) {
        part = static_cast<float*>(
            scratch.get(static_cast<size_t>(s.tokens * s.q_heads * split * (s.head_dim + 2)) * sizeof(float)));
    }
    flash_attention(q, qp, k, v, out, s, split, part);
    if (split > 1) attention_combine(q, part, out, s.tokens * s.q_heads, split, s.head_dim);
}

size_t attention_scratch_bytes(const AttentionShape& s, const AttentionPlan& plan, bool half_kv, bool half_q,
                               bool half_out, bool two_parts) {
    alignas(64) static const char kAligned[64] = {};  // stands for operands as the arena aligns them
    const void* a = kAligned;
    const void* second = two_parts ? a : nullptr;
    const auto partials = [&](int64_t split) {
        return split > 1 ? static_cast<size_t>(s.tokens * s.q_heads * split * (s.head_dim + 2)) * sizeof(float) : 0;
    };
    const auto mqa = [&] {
        return mqa_attention_scratch_bytes(s, mqa_attention_split(s, s.kv_len, plan.compute_units, plan.local_bytes));
    };
    const bool want = plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash;
    if (half_out) {  // attention_half_out's kernels
        if (!two_parts && block_attention_d72_fits(s, a, a, a, a)) return 0;
        if (mqa_attention_fits(s, a, a, a, second, second)) return mqa();
        if (!two_parts && long_attention_fits(s, a, a, a)) return 0;
        return partials(flash_attention_split(s, plan.compute_units));
    }
    // attention()'s paths in its order
    const bool can_flash = half_kv && !two_parts && flash_attention_shape_fits(s);
    const bool use_rows = rows_path(s, plan, can_flash, false);
    const bool fused = want && plan.xmx && can_flash && !use_rows;
    if (s.block > 0 && !fused) {
        AttentionShape one = s;
        one.block = 0;
        one.tokens = one.kv_len = s.block;
        return attention_scratch_bytes(one, plan, half_kv, half_q, false, false);
    }
    if (half_kv && !half_q && !two_parts && paged_path(s, plan, true))
        return paged_attention_scratch_bytes(s, s.tokens);
    if (half_kv && !two_parts && flash256_path(s, plan)) return flash256_attention_scratch_bytes(s);
    if (use_rows) {
        const int64_t split = rows_split(s);
        return split > 1 ? static_cast<size_t>(s.tokens * s.q_heads * split * (s.head_dim + 2)) * sizeof(float) : 0;
    }
    if (half_kv && half_q && want && plan.xmx) {
        if (!two_parts && block_attention_d72_fits(s, a, a, a, a)) return 0;
        if (mqa_attention_fits(s, a, a, a, second, second)) return mqa();
    }
    if (half_kv && want && plan.xmx && !two_parts && long_attention_fits(s, a, a, a)) return 0;
    if (fused) return partials(flash_attention_split(s, plan.compute_units));
    // the GEMM path: a chunk of queries' packed q, scores, probabilities and output
    const size_t kv_size = half_kv ? sizeof(half) : sizeof(float);
    const int64_t group = s.q_heads / s.kv_heads;
    const auto per_query = std::max<int64_t>(s.q_heads * s.kv_len * static_cast<int64_t>(sizeof(float) + kv_size), 1);
    const int64_t budget = plan.score_cache / per_query >= kCacheChunkQueries ? plan.score_cache : kScoreBudget;
    const int64_t tc = std::clamp<int64_t>(budget / per_query, std::min<int64_t>(16, s.tokens), s.tokens);
    const auto rows = static_cast<size_t>(s.kv_heads * tc * group);
    return align_up(rows * static_cast<size_t>(s.head_dim) * kv_size) +
           align_up(rows * static_cast<size_t>(s.kv_len) * sizeof(float)) +
           align_up(rows * static_cast<size_t>(s.kv_len) * kv_size) +
           align_up(rows * static_cast<size_t>(s.head_dim) * sizeof(float));
}

namespace {

// A quantized stream from key `key` (every head's row) on.
KvStream stream_from(const KvStream& stream, int64_t key, const AttentionShape& s) {
    const quant::KvRowBytes bytes = quant::kv_row_bytes(stream.format, s.head_dim);
    const int64_t skip = key * s.kv_heads;
    return KvStream{stream.format, stream.codes + skip * bytes.codes, stream.scales + skip * bytes.scales};
}

// attention_quantized's chunks: keys [first, kv_len) a chunk at a time, decoded to f16 and read by the fused kernel,
// which writes partial rows that attention_merge folds into each row's; the sink goes with the first chunk alone.
// False, having run nothing, where the fused kernel does not take the shape.
bool attention_quantized_chunks(sycl::queue& q, Scratch& kv_scratch, const float* qp, const KvQuantized& kv,
                                float* out, const AttentionShape& s, const AttentionPlan& plan, int64_t first) {
    const int64_t chunk = plan.kv_chunk;
    const int64_t d = s.head_dim;
    const int64_t queries = s.tokens * s.q_heads;
    AttentionShape one_chunk = s;  // what a launch's keys number, for its split
    one_chunk.kv_len = chunk;
    one_chunk.window = 0;
    const int64_t split = flash_attention_split(one_chunk, plan.compute_units);
    const bool rotated_keys = quant::turbo_bits(kv.k.format) != 0;
    const size_t kv_bytes = align_up(static_cast<size_t>(chunk * s.kv_heads * d) * sizeof(half));
    const size_t q_bytes = rotated_keys ? align_up(static_cast<size_t>(queries * d) * sizeof(float)) : 0;
    const size_t acc_bytes = align_up(static_cast<size_t>(queries * (d + 2)) * sizeof(float));
    const size_t part_bytes = align_up(static_cast<size_t>(queries * split * (d + 2)) * sizeof(float));
    auto* base = static_cast<char*>(kv_scratch.get(2 * kv_bytes + q_bytes + acc_bytes + part_bytes));
    auto* k = reinterpret_cast<half*>(base);
    auto* v = reinterpret_cast<half*>(base + kv_bytes);
    if (!flash_attention_fits(s, k, v)) return false;
    auto* acc = reinterpret_cast<float*>(base + 2 * kv_bytes + q_bytes);
    auto* part = reinterpret_cast<float*>(base + 2 * kv_bytes + q_bytes + acc_bytes);
    if (rotated_keys) {
        auto* rotated = reinterpret_cast<float*>(base + 2 * kv_bytes);
        kv_rotate(q, qp, rotated, queries, d, false);
        qp = rotated;
    }
    for (int64_t c0 = first; c0 < s.kv_len; c0 += chunk) {
        const int64_t c1 = std::min(s.kv_len, c0 + chunk);
        dequantize_kv(q, stream_from(kv.k, c0, s), k, (c1 - c0) * s.kv_heads, d);
        dequantize_kv(q, stream_from(kv.v, c0, s), v, (c1 - c0) * s.kv_heads, d);
        AttentionShape keys = s;
        if (c0 > first) keys.sink = nullptr;
        flash_attention(q, qp, k, v, out, keys, split, part, FlashKeys{c0, c1, true});
        attention_merge(q, part, acc, queries, split, d, c0 == first);
    }
    attention_combine(q, acc, out, queries, 1, d);
    if (quant::turbo_bits(kv.v.format) != 0) kv_rotate(q, out, out, queries, d, true);
    return true;
}

}  // namespace

template <typename CT>
void attention_quantized(sycl::queue& q, Scratch& scratch, Scratch& kv_scratch, const float* qp, const KvQuantized& kv,
                         float* out, const AttentionShape& s, const AttentionPlan& plan) {
    if (paged_formats({kv.k.format, kv.v.format}) && paged_path(s, plan, false)) {
        attention_paged(q, scratch, qp, kv.k.codes, kv.v.codes, kv.k.scales, kv.v.scales, out, s, plan);
        return;
    }
    if (paged_formats({kv.k.format, kv.v.format}) && flash256_path(s, plan)) {
        attention_flash256(q, scratch, qp, kv.k.codes, kv.v.codes, kv.k.scales, kv.v.scales, out, s, plan);
        return;
    }
    if (rows_path(s, plan, std::is_same_v<CT, half>, true)) {
        attention_by_rows(q, scratch, out, s, [&](int64_t split, float* part) {
            attention_rows_quantized(q, qp, kv, out, s, split, part);
        });
        return;
    }
    // Keys before `first` are outside every query's window: drop them, which shifts all positions alike.
    const int64_t past = s.kv_len - s.tokens;
    const int64_t first = s.window > 0 ? std::max<int64_t>(0, past - s.window + (s.anchored ? 0 : 1)) : 0;
    if constexpr (std::is_same_v<CT, half>) {
        const bool fused = (plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash) && plan.xmx;
        if (fused && plan.kv_chunk > 0 && s.kv_len - first > plan.kv_chunk && s.block == 0 &&
            attention_quantized_chunks(q, kv_scratch, qp, kv, out, s, plan, first)) {
            return;
        }
    }
    const int64_t rows = (s.kv_len - first) * s.kv_heads;
    const int64_t queries = s.tokens * s.q_heads;
    const bool rotated_keys = quant::turbo_bits(kv.k.format) != 0;
    const size_t kv_bytes = align_up(static_cast<size_t>(rows * s.head_dim) * sizeof(CT));
    const size_t q_bytes = rotated_keys ? static_cast<size_t>(queries * s.head_dim) * sizeof(float) : 0;
    auto* base = static_cast<char*>(kv_scratch.get(2 * kv_bytes + q_bytes));
    auto* k = reinterpret_cast<CT*>(base);
    auto* v = reinterpret_cast<CT*>(base + kv_bytes);
    dequantize_kv(q, stream_from(kv.k, first, s), k, rows, s.head_dim);
    dequantize_kv(q, stream_from(kv.v, first, s), v, rows, s.head_dim);
    if (rotated_keys) {
        auto* rotated = reinterpret_cast<float*>(base + 2 * kv_bytes);
        kv_rotate(q, qp, rotated, queries, s.head_dim, false);
        qp = rotated;
    }
    AttentionShape visible = s;
    visible.kv_len = s.kv_len - first;
    attention(q, scratch, qp, k, v, out, visible, plan);
    if (quant::turbo_bits(kv.v.format) != 0) kv_rotate(q, out, out, queries, s.head_dim, true);
}

AttentionScratch attention_quantized_scratch_bytes(const AttentionShape& s, const AttentionPlan& plan,
                                                   const quant::KvFormats& formats, bool half_ct) {
    AttentionScratch r;
    const int64_t d = s.head_dim;
    const int64_t queries = s.tokens * s.q_heads;
    if (paged_formats(formats) && paged_path(s, plan, false)) {
        r.scratch = paged_attention_scratch_bytes(s, s.tokens);
        return r;
    }
    if (paged_formats(formats) && flash256_path(s, plan)) {
        r.scratch = flash256_attention_scratch_bytes(s);
        return r;
    }
    if (rows_path(s, plan, half_ct, true)) {
        const int64_t split = rows_split(s);
        r.scratch = split > 1 ? static_cast<size_t>(queries * split * (d + 2)) * sizeof(float) : 0;
        return r;
    }
    // attention_quantized's: the keys and values a query may see, decoded a chunk at a time on the fused kernel past
    // kv_chunk of them, else whole for attention()
    const int64_t past = s.kv_len - s.tokens;
    const int64_t first = s.window > 0 ? std::max<int64_t>(0, past - s.window + (s.anchored ? 0 : 1)) : 0;
    const bool rotated_keys = quant::turbo_bits(formats.k) != 0;
    const bool fused = (plan.path == AttentionPath::Auto || plan.path == AttentionPath::Flash) && plan.xmx;
    if (half_ct && fused && plan.kv_chunk > 0 && s.kv_len - first > plan.kv_chunk && s.block == 0 &&
        flash_attention_shape_fits(s)) {
        AttentionShape one_chunk = s;
        one_chunk.kv_len = plan.kv_chunk;
        one_chunk.window = 0;
        const int64_t split = flash_attention_split(one_chunk, plan.compute_units);
        r.kv_scratch = 2 * align_up(static_cast<size_t>(plan.kv_chunk * s.kv_heads * d) * sizeof(half)) +
                       (rotated_keys ? align_up(static_cast<size_t>(queries * d) * sizeof(float)) : 0) +
                       align_up(static_cast<size_t>(queries * (d + 2)) * sizeof(float)) +
                       align_up(static_cast<size_t>(queries * split * (d + 2)) * sizeof(float));
        return r;
    }
    const auto rows = static_cast<size_t>((s.kv_len - first) * s.kv_heads);
    r.kv_scratch = 2 * align_up(rows * static_cast<size_t>(d) * (half_ct ? sizeof(half) : sizeof(float))) +
                   (rotated_keys ? static_cast<size_t>(queries * d) * sizeof(float) : 0);
    AttentionShape visible = s;
    visible.kv_len = s.kv_len - first;
    r.scratch = attention_scratch_bytes(visible, plan, half_ct, false, false, false);
    return r;
}

template void attention<half, float>(sycl::queue&, Scratch&, const float*, const half*, const half*, float*,
                                     const AttentionShape&, const AttentionPlan&, const KvSecond&);
template void attention<float, float>(sycl::queue&, Scratch&, const float*, const float*, const float*, float*,
                                      const AttentionShape&, const AttentionPlan&, const KvSecond&);
template void attention<half, half>(sycl::queue&, Scratch&, const half*, const half*, const half*, float*,
                                    const AttentionShape&, const AttentionPlan&, const KvSecond&);
template void attention<float, half>(sycl::queue&, Scratch&, const half*, const float*, const float*, float*,
                                     const AttentionShape&, const AttentionPlan&, const KvSecond&);
template void attention_quantized<half>(sycl::queue&, Scratch&, Scratch&, const float*, const KvQuantized&, float*,
                                        const AttentionShape&, const AttentionPlan&);
template void attention_quantized<float>(sycl::queue&, Scratch&, Scratch&, const float*, const KvQuantized&, float*,
                                         const AttentionShape&, const AttentionPlan&);
#define XS_INSTANTIATE_SEGMENTS(KV)                                                                              \
    template void attention_segments<KV>(sycl::queue&, Scratch&, const float*, const AttentionSegment*, int64_t, \
                                         int64_t, float*, const AttentionShape&, const AttentionPlan&,           \
                                         const quant::KvFormats&);
XS_INSTANTIATE_SEGMENTS(half)
XS_INSTANTIATE_SEGMENTS(float)
XS_INSTANTIATE_SEGMENTS(void)
#undef XS_INSTANTIATE_SEGMENTS

}  // namespace xs::sycl_be

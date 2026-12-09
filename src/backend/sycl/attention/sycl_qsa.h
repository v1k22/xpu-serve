#pragma once

// Qwen sparse attention (QSA) kernels for Qwen4-35B-A3B's full-attention layers on Intel Xe2 GPUs (Arc Pro B60).
//
//   qsa_select     the indexer's choice: for each query, the min(512, visible) complete groups of 4 tokens with the
//                  highest score, sum_h relu(qi[h] . kg[g]) / sqrt(128) over the 4 index heads, ties to the lower
//                  group, returned in ascending group order and padded with -1.
//   qsa_attention  softmax attention of 16 query heads (2 KV heads, head_dim 256) over the selected groups' tokens
//                  plus the query's own unfinished group, keys summed in ascending position order.
//
// Both are exact against a double-precision reference: the selection is identical (the scores are computed on the
// matrix engines with q split into two f16 parts and a rigorous error bound; the few groups whose order the bound
// leaves open are rescored in fp64 in the reference's summation order), and the attention keeps f32 accuracy (q and
// the probabilities enter the matrix engines as two f16 parts each). Deterministic: no float atomics, fixed orders.
// A call of up to 8 queries (decode, a speculative verify) selects in a dense layout (every group's interval, then a
// work-group a row) and, up to kQsaDecodeRows of them, can attend on a decode kernel; more queries take the layouts
// prefill takes.
//

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "backend/sycl/attention/sycl_attention.h"

namespace xs::sycl_be {

// The shapes the kernels are built for (Qwen4-35B-A3B text_config).
struct QsaDims {
    static constexpr int kIndexHeads = 4;      // indexer_n_heads (one indexer key head)
    static constexpr int kIndexDim = 128;      // indexer_head_dim
    static constexpr int kGroupTokens = 4;     // indexer_compress_ratio
    static constexpr int kBudgetGroups = 512;  // indexer_budget / indexer_compress_ratio
    static constexpr int kQHeads = 16;         // num_attention_heads
    static constexpr int kKvHeads = 2;         // num_key_value_heads
    static constexpr int kHeadDim = 256;       // head_dim
};

// Selection. qi [T, 4, 128] f32 (row stride 512); kg [G, 128] f16 (64-byte aligned); pos [T] i32 on the device, the
// queries' absolute positions (each < the cache's length; rows are independent); sel [T, 512] i32 out. `scratch`:
// device memory of qsa_select_scratch_bytes(T, G) bytes (64-byte aligned), which covers every call with at most T
// queries and G groups. All pointers are device (USM) pointers; the launches are asynchronous on q, chained among
// themselves with events (an out-of-order queue works; order qsa_attention after qsa_select yourself there).
void qsa_select(sycl::queue& q, const float* qi, const sycl::half* kg, const int32_t* pos, int32_t* sel, int64_t T,
                int64_t G, void* scratch);
size_t qsa_select_scratch_bytes(int64_t T, int64_t G);

// Up to this many queries a call can attend on the decode kernel (work-groups of several blocks at once over a
// short run of each query's keys); more take the per-unit kernel that prefill takes (as fast at 3 queries on the Arc
// Pro B60, faster from 4).
constexpr int64_t kQsaDecodeRows = 3;

// Attention over the selected tokens. qp [T, 16, 256] f32; out [T, 16, 256] f32; sel and pos as above; the cache
// holds positions 0 .. N - 1 as [N, 2, 256] rows: KV = sycl::half (k, v; `kv` unused, may be null), or KV = void
// with `kv` (a host pointer) describing the int8 streams (KvFormat::I8: codes [N, 2, 256] int8 and one f32 scale
// per (token, head) row; k and v unused). `scale` multiplies q . k (1/16 for head_dim 256). Calls of at most
// `decode_rows` queries (and kQsaDecodeRows) run the decode kernel: a discrete card's choice (AttentionPlan).
template <typename KV>
void qsa_attention(sycl::queue& q, const float* qp, const KV* k, const KV* v, const KvQuantized* kv, const int32_t* sel,
                   const int32_t* pos, float* out, int64_t T, int64_t N, float scale, void* scratch,
                   int64_t decode_rows = kQsaDecodeRows);
size_t qsa_attention_scratch_bytes(int64_t T);  // covers every call with at most T queries (0 from T = 128 on)

// Testing knobs (not for production): cap the selection's candidate buffers and its in-local-memory band so that
// the exact fallbacks run on small inputs. 0 restores the defaults.
void qsa_debug_caps(int candidate_cap, int band_cap);
// Testing: device counters (8 x u32, zeroed by the caller) the selection adds to: rows resolved from the band,
// rows through the band fallback, rows through the overflow fallback, sum and max of band sizes, compactions,
// rows with ties at a key of 0. Null turns them off.
void qsa_debug_stats(uint32_t* device_counters);
// Testing: collect (kernel name, event) of every launch (profiling queues give per-kernel device times).
void qsa_debug_events(std::vector<std::pair<const char*, sycl::event>>* events);

}  // namespace xs::sycl_be

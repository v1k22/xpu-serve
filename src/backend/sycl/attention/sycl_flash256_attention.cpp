// Adapted from Xenithium src/kernels/attention/gqa_fa.cpp (https://github.com/Niluthon/Xenithium, commit ab8e45b),
// Copyright 2026 Niluthon, Apache License 2.0 (third_party/xenithium/LICENSE), and optimized via xpu-serve Kernel Lab
// (k19_flash256_attention champion).
//
// Causal grouped-query FlashAttention over a sequence's contiguous KV cache [N, Hkv, 256] (FP16 or INT8 with per-row
// FP32 scales) at head_dim = 256 (flash256_attention, sycl_attention.h).
//
// Xe2 / Battlemage ESIMD + XMX DPAS design:
//   - 16 work-items/group, 8 query rows/work-item (128 flattened (token, q_head) rows per work-group, no G-ratio
//     padding), 32-key tiles, 64 KiB double-buffered SLM (2 resident work-groups per 128 KiB Xe2 core).
//   - Hardware-transposed 2D block loads for FP16 keys and hardware VNNI 2D block loads for FP16 values, software-
//     pipelined across the 4 quarters of the current tile's P.V DPAS into the opposite SLM slot.
//   - Base-2 online softmax with an 8.0-unit reference rescale window + conservative vectorized peak test (skips full
//     accumulator rescales on tiles within the window) and 8 FP32 denominator stripes per row (horizontal sum hoisted
//     out of the K-tile loop into the epilogue).
//   - Reverse causal block scheduling, deterministic FP32 split-K tail merge, and alignment-independent fallback.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = 256;
constexpr int kRows = 8;
constexpr int kThreads = 16;
constexpr int kGroupRows = kRows * kThreads;  // 128 flattened (token, head) rows/WG

constexpr int kTile = 32;
constexpr int kSub = 16;
constexpr int kNSub = kTile / kSub;  // 2
constexpr int kDc = kD / 16;         // 16

constexpr int kAElems = kRows * 16;  // 128
constexpr int kBElems = 16 * 16;     // 256
constexpr int kBBytes = kBElems * static_cast<int>(sizeof(half));

constexpr int kOutElems = kDc * kAElems;       // 2048
constexpr int kScoreElems = kNSub * kAElems;   // 256
constexpr int kStripes = 8;
constexpr int kSumElems = kRows * kStripes;    // 64

constexpr int kVOffset = kNSub * kDc * kBBytes;  // 16 KiB
constexpr int kSlotBytes = 2 * kVOffset;         // 32 KiB
constexpr int kSlmBytes = 2 * kSlotBytes;        // 64 KiB

constexpr int kMaxSplit = 16;
constexpr int kMaxTailUnits = 128;              // supports up to 32 Xe cores x 4 units
constexpr int kPartFloats = kRows * kD + 16;    // 2064 floats (64-byte aligned)
constexpr int kUnitFloats = kThreads * kPartFloats;

constexpr float kNegMax = -3.40282346638528859812e38f;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kRescaleWindow = 8.0f;

static_assert(kSlmBytes == 65536);
static_assert((kPartFloats * sizeof(float)) % 64 == 0);

using OutputVec = esimd::simd<float, kOutElems>;
using QueryVec = esimd::simd<half, kOutElems>;
using ProbVec = esimd::simd<half, kScoreElems>;
using ScoreVec = esimd::simd<float, kScoreElems>;
using SumVec = esimd::simd<float, kSumElems>;

template <typename QT>
struct Arguments {
    const QT* q;
    const half* k16;
    const half* v16;
    const int8_t* k8;
    const int8_t* v8;
    const float* ks;
    const float* vs;

    float* out;
    float* scratch;

    int tokens;
    int keys;
    int hq;
    int hkv;
    int ratio;

    int blocks;
    int whole;
    int split;

    float scale2;
};

struct TailPlan {
    int tail = 0;
    int split = 1;
};

TailPlan make_tail_plan(int workgroups, int blocks, int hkv, int ratio, int tokens, int keys, int xe_cores,
                        float* scratch, size_t scratch_floats) {
    TailPlan result;
    const int cores = std::max(xe_cores, 1);
    const int resident_groups = 2 * cores;

    if (scratch == nullptr || workgroups <= 0 || scratch_floats < static_cast<size_t>(2) * kUnitFloats) {
        return result;
    }

    const int tail = workgroups < resident_groups ? workgroups : workgroups % resident_groups;
    if (tail == 0) return result;

    const int whole = workgroups - tail;
    const int first_tail_block = blocks - 1 - whole / hkv;
    const int64_t flat_end =
        std::min<int64_t>(static_cast<int64_t>(tokens) * ratio, static_cast<int64_t>(first_tail_block + 1) * kGroupRows);
    if (flat_end <= 0) return result;

    const int last_query = static_cast<int>((flat_end - 1) / ratio);
    const int tail_keys = keys - tokens + last_query + 1;
    if (tail_keys <= 0) return result;

    const int tiles = (tail_keys - 1) / kTile + 1;
    if (tiles < 8) return result;
    if (whole != 0 && tail > cores) return result;
    if (whole != 0 && keys - tokens < 256 && tiles < 40) return result;

    const size_t available_units = scratch_floats / static_cast<size_t>(kUnitFloats);
    int max_split = static_cast<int>(std::min<size_t>(kMaxSplit, available_units / static_cast<size_t>(tail)));
    max_split = std::min(max_split, tiles);
    if (max_split < 2) return result;

    float best_cost = static_cast<float>(tiles);
    int best_split = 1;
    for (int s = 2; s <= max_split; ++s) {
        const int units = tail * s;
        if (units > 2 * resident_groups) continue;
        const int waves = (units + resident_groups - 1) / resident_groups;
        const int length = (tiles + s - 1) / s;
        const float merge_cost = 1.4f + 0.115f * static_cast<float>(units);
        const float estimate = static_cast<float>(waves * length) + merge_cost;
        if (estimate + 0.75f < best_cost) {
            best_cost = estimate;
            best_split = s;
        }
    }

    if (best_split > 1) {
        result.tail = tail;
        result.split = best_split;
    }
    return result;
}

template <int N>
inline __attribute__((always_inline)) esimd::simd<float, N / 2> fold_max(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, N / 2> lo = x.template select<N / 2, 1>(0);
    esimd::simd<float, N / 2> hi = x.template select<N / 2, 1>(N / 2);
    lo.merge(hi, hi > lo);
    return lo;
}

template <bool I8, typename QT>
struct Flash256Kernel {
    Arguments<QT> a;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    template <int S, int DC0>
    static inline __attribute__((always_inline)) void pv_quarter(OutputVec& output, ProbVec& probabilities,
                                                                 uint32_t slot) SYCL_ESIMD_FUNCTION {
        static_assert(S == 0 || S == 1);
        static_assert(DC0 == 0 || DC0 == 8);
        esimd::simd<half, kAElems> ph = probabilities.template select<kAElems, 1>(S * kAElems);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dc = DC0 + d;
            esimd::simd<half, kBElems> bv = esimd::slm_block_load<half, kBElems>(
                slot + static_cast<uint32_t>(kVOffset + (S * kDc + dc) * kBBytes));
            esimd::simd<float, kAElems> acc = output.template select<kAElems, 1>(dc * kAElems);
            output.template select<kAElems, 1>(dc * kAElems) = xmx::dpas<8, 8, float, float, half, half>(acc, bv, ph);
        }
    }

    template <bool Pipeline>
    static inline __attribute__((always_inline)) void stage_fp16(const half* k, const half* v, int height,
                                                                 uint32_t pitch, int sub, int pair, uint32_t dst_slot,
                                                                 uint32_t src_slot, OutputVec& output,
                                                                 ProbVec& probabilities) SYCL_ESIMD_FUNCTION {
        const int y = sub * kSub;
        const int dc0 = pair * 2;
        const auto* kd = reinterpret_cast<const uint32_t*>(k);
        const auto* vw = reinterpret_cast<const uint16_t*>(v);
        const uint32_t key_dst = dst_slot + static_cast<uint32_t>((dc0 * kNSub + sub) * kBBytes);
        const uint32_t value_dst = dst_slot + static_cast<uint32_t>(kVOffset + (sub * kDc + dc0) * kBBytes);

        {
            esimd::simd<uint32_t, 128> k0 =
                esimd::load_2d<uint32_t, 8, 16, 1, true, false>(kd, kD * 2 - 1, height - 1, pitch - 1, dc0 * 8, y);
            if constexpr (Pipeline) pv_quarter<0, 0>(output, probabilities, src_slot);
            esimd::slm_block_store<uint32_t, 128>(key_dst, k0);
        }
        {
            esimd::simd<uint32_t, 128> k1 = esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                kd, kD * 2 - 1, height - 1, pitch - 1, (dc0 + 1) * 8, y);
            if constexpr (Pipeline) pv_quarter<0, 8>(output, probabilities, src_slot);
            esimd::slm_block_store<uint32_t, 128>(key_dst + kNSub * kBBytes, k1);
        }
        {
            esimd::simd<uint16_t, kBElems> v0 =
                esimd::load_2d<uint16_t, 16, 16, 1, false, true>(vw, kD * 2 - 1, height - 1, pitch - 1, dc0 * 16, y);
            if constexpr (Pipeline) pv_quarter<1, 0>(output, probabilities, src_slot);
            esimd::slm_block_store<uint16_t, kBElems>(value_dst, v0);
        }
        {
            esimd::simd<uint16_t, kBElems> v1 = esimd::load_2d<uint16_t, 16, 16, 1, false, true>(
                vw, kD * 2 - 1, height - 1, pitch - 1, (dc0 + 1) * 16, y);
            if constexpr (Pipeline) pv_quarter<1, 8>(output, probabilities, src_slot);
            esimd::slm_block_store<uint16_t, kBElems>(value_dst + kBBytes, v1);
        }
    }

    template <bool Pipeline>
    static inline __attribute__((always_inline)) void stage_int8(const int8_t* k, const int8_t* v, const float* vscale,
                                                                 int hkv, int height, uint32_t pitch, int sub, int pair,
                                                                 uint32_t dst_slot, uint32_t src_slot,
                                                                 OutputVec& output,
                                                                 ProbVec& probabilities) SYCL_ESIMD_FUNCTION {
        const int y = sub * kSub;
        const int dc0 = pair * 2;
        const auto* kd = reinterpret_cast<const uint32_t*>(k);
        const uint32_t key_dst = dst_slot + static_cast<uint32_t>((dc0 * kNSub + sub) * kBBytes);
        const uint32_t value_dst = dst_slot + static_cast<uint32_t>(kVOffset + (sub * kDc + dc0) * kBBytes);

        {
            esimd::simd<uint32_t, 128> raw_k =
                esimd::load_2d<uint32_t, 8, 16, 1, true, false>(kd, kD - 1, height - 1, pitch - 1, pair * 8, y);
            if constexpr (Pipeline) {
                pv_quarter<0, 0>(output, probabilities, src_slot);
                pv_quarter<0, 8>(output, probabilities, src_slot);
            }
            esimd::simd<uint16_t, 256> packed_k = raw_k.template bit_cast_view<uint16_t>();
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                esimd::simd<uint16_t, 128> pairs;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    pairs.template select<16, 1>(p * 32) = packed_k.template select<16, 2>(d * 128 + p * 32);
                    pairs.template select<16, 1>(p * 32 + 16) = packed_k.template select<16, 2>(d * 128 + p * 32 + 1);
                }
                esimd::simd<int8_t, 256> codes = pairs.template bit_cast_view<int8_t>();
                esimd::simd<float, 256> wide = codes;
                esimd::simd<half, 256> operand = wide;
                esimd::slm_block_store<half, kBElems>(key_dst + static_cast<uint32_t>(d * kNSub * kBBytes), operand);
            }
        }
        {
            const auto* vb = reinterpret_cast<const uint8_t*>(v);
            esimd::simd<uint8_t, 512> raw_v =
                esimd::load_2d<uint8_t, 32, 16>(vb, kD - 1, height - 1, pitch - 1, pair * 32, y);
            esimd::simd<int32_t, 16> token(y, 1);
            esimd::simd<uint32_t, 16> offsets =
                esimd::simd<uint32_t, 16>(token) * static_cast<uint32_t>(hkv * sizeof(float));
            offsets.merge(esimd::simd<uint32_t, 16>(0u), token >= height);
            esimd::simd<float, 16> scales = esimd::gather<float, 16>(vscale, offsets);
            if constexpr (Pipeline) {
                pv_quarter<1, 0>(output, probabilities, src_slot);
                pv_quarter<1, 8>(output, probabilities, src_slot);
            }
            esimd::simd<int8_t, 512> signed_v = raw_v.template bit_cast_view<int8_t>();
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                esimd::simd<half, kBElems> operand;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    esimd::simd<int8_t, 16> codes = signed_v.template select<16, 1>(r * 32 + d * 16);
                    esimd::simd<float, 16> wide = codes;
                    const float row_scale = scales[r];
                    esimd::simd<half, 16> values = wide * row_scale;
                    operand.template select<16, 2>((r / 2) * 32 + r % 2) = values;
                }
                esimd::slm_block_store<half, kBElems>(value_dst + static_cast<uint32_t>(d * kBBytes), operand);
            }
        }
    }

    template <bool Pipeline>
    static inline __attribute__((always_inline)) void stage_tile(const Arguments<QT>& p, size_t kv_row, int height,
                                                                 uint32_t pitch, int sub, int pair, uint32_t dst_slot,
                                                                 uint32_t src_slot, OutputVec& output,
                                                                 ProbVec& probabilities) SYCL_ESIMD_FUNCTION {
        if constexpr (I8) {
            stage_int8<Pipeline>(p.k8 + kv_row * kD, p.v8 + kv_row * kD, p.vs + kv_row, p.hkv, height, pitch, sub, pair,
                                 dst_slot, src_slot, output, probabilities);
        } else {
            stage_fp16<Pipeline>(p.k16 + kv_row * kD, p.v16 + kv_row * kD, height, pitch, sub, pair, dst_slot, src_slot,
                                 output, probabilities);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int wi = static_cast<int>(it.get_local_id(0));
        const int group = static_cast<int>(it.get_group(0));
        const bool partial = group >= a.whole;
        const int unit = partial ? group - a.whole : 0;
        const int tail_index = partial ? unit / a.split : 0;
        const int split_index = partial ? unit - tail_index * a.split : 0;
        const int logical_group = partial ? a.whole + tail_index : group;

        const int block = a.blocks - 1 - logical_group / a.hkv;
        const int kv_head = logical_group % a.hkv;

        const int64_t first = static_cast<int64_t>(block) * kGroupRows;
        const int64_t total = static_cast<int64_t>(a.tokens) * a.ratio;
        const int valid = total - first < kGroupRows ? static_cast<int>(total - first) : kGroupRows;

        const int past = a.keys - a.tokens;
        const int first_position = past + static_cast<int>(first / a.ratio);
        const int end_position = past + static_cast<int>((first + valid - 1) / a.ratio) + 1;
        const int all_tiles = end_position > 0 ? (end_position - 1) / kTile + 1 : 0;

        int tile_begin = 0;
        int tile_end = all_tiles;
        if (partial) {
            tile_begin = static_cast<int>(static_cast<int64_t>(all_tiles) * split_index / a.split);
            tile_end = static_cast<int>(static_cast<int64_t>(all_tiles) * (split_index + 1) / a.split);
        }

        constexpr int kElemBytes = I8 ? 1 : 2;
        const uint32_t pitch = static_cast<uint32_t>(a.hkv * kD * kElemBytes);
        const int stage_sub = wi / 8;
        const int stage_pair = wi % 8;

        const int local_first = wi * kRows;
        const bool active = local_first < valid;
        const int64_t flat_first = first + local_first;
        const int initial_token = static_cast<int>(flat_first / a.ratio);
        const int initial_head = static_cast<int>(flat_first % a.ratio);

        OutputVec output(0.0f);
        ProbVec probabilities;

        // Prologue: stage slot 0 without an immediate barrier so private Q loads overlap.
        if (tile_begin < tile_end) {
            const int t0 = tile_begin * kTile;
            const int remaining = end_position - t0;
            const int height = remaining < kTile ? remaining : kTile;
            const size_t kv_row = static_cast<size_t>(t0) * a.hkv + kv_head;
            stage_tile<false>(a, kv_row, height, pitch, stage_sub, stage_pair, 0u, 0u, output, probabilities);
        }

        QueryVec qa;
        esimd::simd<int32_t, kRows> positions;
        if (active) {
            int token = initial_token;
            int head = initial_head;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const int safe_token = token < a.tokens ? token : a.tokens - 1;
                positions[r] = past + safe_token;
                const size_t qrow = static_cast<size_t>(safe_token) * a.hq + kv_head * a.ratio + head;
                const QT* qp = a.q + qrow * kD;
                if constexpr (std::is_same_v<QT, float>) {
#pragma unroll
                    for (int c = 0; c < kD / 64; ++c) {
                        esimd::simd<half, 64> qv = esimd::block_load<float, 64>(qp + c * 64);
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            qa.template select<16, 1>((c * 4 + d) * kAElems + r * 16) =
                                qv.template select<16, 1>(d * 16);
                        }
                    }
                } else {
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        esimd::simd<half, 128> qv = esimd::block_load<half, 128>(qp + b * 128);
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            qa.template select<16, 1>((b * 8 + d) * kAElems + r * 16) =
                                qv.template select<16, 1>(d * 16);
                        }
                    }
                }
                ++head;
                const bool carry = head == a.ratio;
                head = carry ? 0 : head;
                token += static_cast<int>(carry);
            }
        }

        esimd::simd<float, kRows> running_ref(kNegMax);
        SumVec striped_sum(0.0f);
        float common_limit = kNegMax;

#pragma unroll 1
        for (int tile = tile_begin; tile < tile_end; ++tile) {
            const int t0 = tile * kTile;
            const int remaining = end_position - t0;
            const int height = remaining < kTile ? remaining : kTile;
            const uint32_t slot = static_cast<uint32_t>((tile - tile_begin) & 1) * kSlotBytes;
            const uint32_t next_slot = slot ^ static_cast<uint32_t>(kSlotBytes);
            const size_t kv_row = static_cast<size_t>(t0) * a.hkv + kv_head;
            const bool has_next = tile + 1 < tile_end;

            esimd::barrier();

            if (!active) {
                if (has_next) {
                    const int next_remaining = remaining - kTile;
                    const int next_height = next_remaining < kTile ? next_remaining : kTile;
                    const size_t next_row = kv_row + static_cast<size_t>(kTile) * a.hkv;
                    stage_tile<false>(a, next_row, next_height, pitch, stage_sub, stage_pair, next_slot, slot, output,
                                      probabilities);
                }
                continue;
            }

            // ---- Q.K ----
            ScoreVec scores(0.0f);
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc) {
                esimd::simd<half, kAElems> aq = qa.template select<kAElems, 1>(dc * kAElems);
                esimd::simd<half, kBElems> bk0 =
                    esimd::slm_block_load<half, kBElems>(slot + static_cast<uint32_t>((dc * kNSub) * kBBytes));
                esimd::simd<half, kBElems> bk1 =
                    esimd::slm_block_load<half, kBElems>(slot + static_cast<uint32_t>((dc * kNSub + 1) * kBBytes));
                esimd::simd<float, kAElems> acc0 = scores.template select<kAElems, 1>(0);
                esimd::simd<float, kAElems> acc1 = scores.template select<kAElems, 1>(kAElems);
                scores.template select<kAElems, 1>(0) = xmx::dpas<8, 8, float, float, half, half>(acc0, bk0, aq);
                scores.template select<kAElems, 1>(kAElems) = xmx::dpas<8, 8, float, float, half, half>(acc1, bk1, aq);
            }

            if constexpr (I8) {
                esimd::simd<int32_t, kTile> ids(0, 1);
                esimd::simd<uint32_t, kTile> offsets =
                    esimd::simd<uint32_t, kTile>(ids) * static_cast<uint32_t>(a.hkv * sizeof(float));
                offsets.merge(esimd::simd<uint32_t, kTile>(0u), ids >= height);
                esimd::simd<float, kTile> key_scale = esimd::gather<float, kTile>(a.ks + kv_row, offsets);
                key_scale *= a.scale2;
                esimd::simd<float, 16> ks0 = key_scale.template select<16, 1>(0);
                esimd::simd<float, 16> ks1 = key_scale.template select<16, 1>(16);
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    scores.template select<16, 1>(r * 16) *= ks0;
                    scores.template select<16, 1>(kAElems + r * 16) *= ks1;
                }
            } else {
                scores *= a.scale2;
            }

            if (t0 + kTile - 1 > first_position) {
                esimd::simd<int32_t, 16> ids0(t0, 1);
                esimd::simd<int32_t, 16> ids1(t0 + kSub, 1);
                esimd::simd<float, 16> masked(-INFINITY);
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const int position = positions[r];
                    esimd::simd<float, 16> s0 = scores.template select<16, 1>(r * 16);
                    esimd::simd<float, 16> s1 = scores.template select<16, 1>(kAElems + r * 16);
                    s0.merge(masked, ids0 > position);
                    s1.merge(masked, ids1 > position);
                    scores.template select<16, 1>(r * 16) = s0;
                    scores.template select<16, 1>(kAElems + r * 16) = s1;
                }
            }

            // ---- Conservative peak test + windowed online softmax ----
            {
                esimd::simd<float, 128> m128 = fold_max<256>(scores);
                esimd::simd<float, 64> m64 = fold_max<128>(m128);
                esimd::simd<float, 32> m32 = fold_max<64>(m64);
                if ((m32 > common_limit).any()) {
                    esimd::simd<float, kRows> updated_ref = running_ref;
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        esimd::simd<float, 16> s0 = scores.template select<16, 1>(r * 16);
                        esimd::simd<float, 16> s1 = scores.template select<16, 1>(kAElems + r * 16);
                        s0.merge(s1, s1 > s0);
                        const float peak = esimd::hmax<float>(s0);
                        const float previous = running_ref[r];
                        updated_ref[r] = peak > previous + kRescaleWindow ? peak : previous;
                    }
                    if (tile != tile_begin && (updated_ref > running_ref).any()) {
                        esimd::simd<float, kRows> alpha = esimd::exp2(running_ref - updated_ref);
                        esimd::simd<float, kAElems> factor;
#pragma unroll
                        for (int r = 0; r < kRows; ++r) {
                            const float ar = alpha[r];
                            factor.template select<16, 1>(r * 16) = ar;
                            striped_sum.template select<kStripes, 1>(r * kStripes) *= ar;
                        }
#pragma unroll
                        for (int dc = 0; dc < kDc; ++dc) {
                            output.template select<kAElems, 1>(dc * kAElems) *= factor;
                        }
                    }
                    running_ref = updated_ref;
                    esimd::simd<float, kRows> negative_ref = -running_ref;
                    common_limit = -esimd::hmax<float>(negative_ref) + kRescaleWindow;
                }
            }

#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float ref = running_ref[r];
                esimd::simd<float, 16> s0 = scores.template select<16, 1>(r * 16);
                esimd::simd<float, 16> s1 = scores.template select<16, 1>(kAElems + r * 16);
                esimd::simd<float, 16> p0 = esimd::exp2(s0 - ref);
                esimd::simd<float, 16> p1 = esimd::exp2(s1 - ref);
                esimd::simd<float, 16> pair_sum = p0 + p1;
                esimd::simd<float, kStripes> lo = pair_sum.template select<kStripes, 1>(0);
                esimd::simd<float, kStripes> hi = pair_sum.template select<kStripes, 1>(kStripes);
                striped_sum.template select<kStripes, 1>(r * kStripes) += lo + hi;
                esimd::simd<half, 16> hp0 = p0;
                esimd::simd<half, 16> hp1 = p1;
                probabilities.template select<16, 1>(r * 16) = hp0;
                probabilities.template select<16, 1>(kAElems + r * 16) = hp1;
            }

            // ---- P.V overlapped with next-tile K/V staging ----
            if (has_next) {
                const int next_remaining = remaining - kTile;
                const int next_height = next_remaining < kTile ? next_remaining : kTile;
                const size_t next_row = kv_row + static_cast<size_t>(kTile) * a.hkv;
                stage_tile<true>(a, next_row, next_height, pitch, stage_sub, stage_pair, next_slot, slot, output,
                                 probabilities);
            } else {
                pv_quarter<0, 0>(output, probabilities, slot);
                pv_quarter<0, 8>(output, probabilities, slot);
                pv_quarter<1, 0>(output, probabilities, slot);
                pv_quarter<1, 8>(output, probabilities, slot);
            }
        }

        if (!active) return;

        esimd::simd<float, kRows> running_sum;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            esimd::simd<float, kStripes> stripe = striped_sum.template select<kStripes, 1>(r * kStripes);
            running_sum[r] = esimd::reduce<float>(stripe, std::plus<>());
        }

        if (partial) {
            float* pb = a.scratch + (static_cast<size_t>(unit) * kThreads + wi) * kPartFloats;
            esimd::block_store<float, kRows>(pb, running_ref);
            esimd::block_store<float, kRows>(pb + kRows, running_sum);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (local_first + r >= valid) continue;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    esimd::simd<float, 128> row_block;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        row_block.template select<16, 1>(d * 16) =
                            output.template select<16, 1>((b * 8 + d) * kAElems + r * 16);
                    }
                    esimd::block_store<float, 128>(pb + 16 + r * kD + b * 128, row_block);
                }
            }
            return;
        }

        esimd::simd<float, kRows> safe_sum = running_sum;
        safe_sum.merge(esimd::simd<float, kRows>(1.0f), running_sum <= 0.0f);
        esimd::simd<float, kRows> inverse = 1.0f / safe_sum;
        inverse.merge(esimd::simd<float, kRows>(0.0f), running_sum <= 0.0f);

        int token = initial_token;
        int head = initial_head;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (local_first + r < valid) {
                const size_t out_row = static_cast<size_t>(token) * a.hq + kv_head * a.ratio + head;
                float* op = a.out + out_row * kD;
                const float inv = inverse[r];
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    esimd::simd<float, 128> row_block;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        row_block.template select<16, 1>(d * 16) =
                            output.template select<16, 1>((b * 8 + d) * kAElems + r * 16);
                    }
                    esimd::block_store<float, 128>(op + b * 128, row_block * inv);
                }
            }
            ++head;
            const bool carry = head == a.ratio;
            head = carry ? 0 : head;
            token += static_cast<int>(carry);
        }
    }
};

template <typename QT>
struct Flash256MergeKernel {
    Arguments<QT> a;
    int tail;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t id = it.get_global_id(0);
        if (id >= static_cast<size_t>(tail) * kGroupRows) return;

        const int tail_index = static_cast<int>(id / kGroupRows);
        const int within = static_cast<int>(id % kGroupRows);
        const int logical_group = a.whole + tail_index;
        const int block = a.blocks - 1 - logical_group / a.hkv;
        const int kv_head = logical_group % a.hkv;

        const int64_t flat = static_cast<int64_t>(block) * kGroupRows + within;
        if (flat >= static_cast<int64_t>(a.tokens) * a.ratio) return;

        const int token = static_cast<int>(flat / a.ratio);
        const int head = static_cast<int>(flat % a.ratio);
        const int wi = within / kRows;
        const int r = within % kRows;

        const float* base = a.scratch + (static_cast<size_t>(tail_index) * a.split * kThreads + wi) * kPartFloats;
        esimd::simd<int32_t, kMaxSplit> indices(0, 1);
        esimd::simd<uint32_t, kMaxSplit> offsets =
            esimd::simd<uint32_t, kMaxSplit>(indices) * static_cast<uint32_t>(kUnitFloats * sizeof(float));
        offsets.merge(esimd::simd<uint32_t, kMaxSplit>(0u), indices >= a.split);

        esimd::simd<float, kMaxSplit> references = esimd::gather<float, kMaxSplit>(base + r, offsets);
        esimd::simd<float, kMaxSplit> sums = esimd::gather<float, kMaxSplit>(base + kRows + r, offsets);
        sums.merge(esimd::simd<float, kMaxSplit>(0.0f), indices >= a.split);
        references.merge(esimd::simd<float, kMaxSplit>(kNegMax), sums <= 0.0f);

        const float global_ref = esimd::hmax<float>(references);
        esimd::simd<float, kMaxSplit> weight = esimd::exp2(references - global_ref);
        weight.merge(esimd::simd<float, kMaxSplit>(0.0f), sums <= 0.0f);
        esimd::simd<float, kMaxSplit> scaled_sum = weight * sums;
        const float denominator = esimd::reduce<float>(scaled_sum, std::plus<>());
        const float inv = denominator > 0.0f ? 1.0f / denominator : 0.0f;

        const size_t out_row = static_cast<size_t>(token) * a.hq + kv_head * a.ratio + head;
        float* op = a.out + out_row * kD;

        esimd::simd<float, 128> low(0.0f);
        esimd::simd<float, 128> high(0.0f);
#pragma unroll 1
        for (int s = 0; s < a.split; ++s) {
            const float* pp = base + static_cast<size_t>(s) * kUnitFloats + 16 + r * kD;
            const float w = weight[s];
            esimd::simd<float, 128> v0 = esimd::block_load<float, 128>(pp);
            esimd::simd<float, 128> v1 = esimd::block_load<float, 128>(pp + 128);
            low += v0 * w;
            high += v1 * w;
        }
        esimd::block_store<float, 128>(op, low * inv);
        esimd::block_store<float, 128>(op + 128, high * inv);
    }
};

// Alignment-independent fallback for suballocations that do not satisfy Xe2 block-2D surface alignment.
template <bool I8, typename QT>
void launch_unaligned(sycl::queue& q, const Arguments<QT>& a, float scale) {
    constexpr size_t kSg = 16;
    constexpr size_t kLocal = 128;
    const size_t rows = static_cast<size_t>(a.tokens) * a.hq;
    const size_t global = ((rows * kSg + kLocal - 1) / kLocal) * kLocal;
    syclex::nd_launch(q, sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kLocal)),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t row = it.get_group(0) * (kLocal / kSg) + sg.get_group_linear_id();
        if (row >= rows) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int token = static_cast<int>(row / a.hq);
        const int q_head = static_cast<int>(row % a.hq);
        const int kv_head = q_head / a.ratio;
        const int visible = a.keys - a.tokens + token + 1;

        float query[16];
        float accum[16];
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            query[d] = static_cast<float>(a.q[row * kD + d * 16 + lane]);
            accum[d] = 0.0f;
        }

        float m = kNegMax;
        float l = 0.0f;
        for (int k = 0; k < visible; ++k) {
            const size_t kv_row = static_cast<size_t>(k) * a.hkv + kv_head;
            const size_t off = kv_row * kD + lane;
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float key;
                if constexpr (I8) {
                    key = static_cast<float>(a.k8[off + d * 16]);
                } else {
                    key = static_cast<float>(a.k16[off + d * 16]);
                }
                dot = sycl::fma(query[d], key, dot);
            }
            float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            if constexpr (I8) score *= a.ks[kv_row];

            const float next = sycl::fmax(m, score);
            const float alpha = sycl::exp(m - next);
            const float prob = sycl::exp(score - next);
            l = l * alpha + prob;
            m = next;

            float value_scale = 1.0f;
            if constexpr (I8) value_scale = a.vs[kv_row];
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float value;
                if constexpr (I8) {
                    value = static_cast<float>(a.v8[off + d * 16]) * value_scale;
                } else {
                    value = static_cast<float>(a.v16[off + d * 16]);
                }
                accum[d] = sycl::fma(prob, value, accum[d] * alpha);
            }
        }

        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            a.out[row * kD + d * 16 + lane] = accum[d] * inv;
        }
    });
}

template <bool I8, typename QT>
void launch_flash256(sycl::queue& q, const QT* qp, const AttentionSegment& kv, float* out, const AttentionShape& s,
                     float* scratch, size_t scratch_floats, int64_t cores) {
    const int ratio = static_cast<int>(s.q_heads / s.kv_heads);
    const int blocks = static_cast<int>((s.tokens * ratio + kGroupRows - 1) / kGroupRows);
    Arguments<QT> args{qp,
                       I8 ? nullptr : static_cast<const half*>(kv.k),
                       I8 ? nullptr : static_cast<const half*>(kv.v),
                       I8 ? static_cast<const int8_t*>(kv.k) : nullptr,
                       I8 ? static_cast<const int8_t*>(kv.v) : nullptr,
                       static_cast<const float*>(kv.k_scales),
                       static_cast<const float*>(kv.v_scales),
                       out,
                       scratch,
                       static_cast<int>(s.tokens),
                       static_cast<int>(s.kv_len),
                       static_cast<int>(s.q_heads),
                       static_cast<int>(s.kv_heads),
                       ratio,
                       blocks,
                       0,
                       1,
                       s.scale * kLog2E};

    const uintptr_t k_addr = reinterpret_cast<uintptr_t>(kv.k);
    const uintptr_t v_addr = reinterpret_cast<uintptr_t>(kv.v);
    const uintptr_t q_addr = reinterpret_cast<uintptr_t>(qp);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out);
    const size_t pitch_bytes = static_cast<size_t>(s.kv_heads) * kD * (I8 ? sizeof(int8_t) : sizeof(half));

    if (((k_addr | v_addr) & uintptr_t{63}) != 0 || ((q_addr | out_addr) & uintptr_t{15}) != 0 ||
        pitch_bytes > (size_t{1} << 24)) {
        launch_unaligned<I8, QT>(q, args, s.scale);
        return;
    }

    if (args.scratch != nullptr && (reinterpret_cast<uintptr_t>(args.scratch) & uintptr_t{63}) != 0) {
        args.scratch = nullptr;
    }

    const int workgroups = args.blocks * args.hkv;
    const TailPlan plan = make_tail_plan(workgroups, args.blocks, args.hkv, args.ratio, args.tokens, args.keys,
                                         static_cast<int>(cores), args.scratch, scratch_floats);
    args.whole = workgroups - plan.tail;
    args.split = plan.split;

    const size_t launch_groups = static_cast<size_t>(args.whole) + static_cast<size_t>(plan.tail) * plan.split;
    const Flash256Kernel<I8, QT> kernel{args};
    syclex::submit(q, [&](sycl::handler& h) {
        syclex::nd_launch(h, sycl::nd_range<1>(launch_groups * kThreads, kThreads), kernel);
    });
    if (plan.tail == 0) return;

    const size_t merge_items = static_cast<size_t>(plan.tail) * kGroupRows;
    const Flash256MergeKernel<QT> merge{args, plan.tail};
    syclex::submit(q, [&](sycl::handler& h) { syclex::nd_launch(h, sycl::nd_range<1>(merge_items, 16), merge); });
}

}  // namespace

bool flash256_attention_shape_fits(const AttentionShape& s) {
    const int64_t g = s.kv_heads > 0 ? s.q_heads / s.kv_heads : 0;
    return s.head_dim == kD && s.causal && s.window == 0 && s.softcap == 0.0f && s.block == 0 && !s.anchored &&
           s.key_bias == nullptr && s.groups == nullptr && s.rel == nullptr && s.sink == nullptr &&
           s.reach == nullptr && s.q_heads == g * s.kv_heads && (g == 4 || g == 6 || g == 8) && s.tokens >= 1 &&
           s.kv_len >= s.tokens;
}

size_t flash256_attention_scratch_bytes(const AttentionShape& s) {
    (void)s;
    return static_cast<size_t>(kMaxTailUnits) * kThreads * kPartFloats * sizeof(float);
}

template <typename QT>
void flash256_attention(sycl::queue& q, const QT* qp, bool i8, const AttentionSegment& kv, float* out,
                        const AttentionShape& s, float* scratch, int64_t compute_units) {
    XS_CHECK(flash256_attention_shape_fits(s), "sycl flash256_attention: the shape does not take it");
    const int64_t cores = std::max<int64_t>(compute_units / 8, 1);
    const size_t scratch_floats = scratch != nullptr ? flash256_attention_scratch_bytes(s) / sizeof(float) : 0;
    if (i8) {
        launch_flash256<true, QT>(q, qp, kv, out, s, scratch, scratch_floats, cores);
    } else {
        launch_flash256<false, QT>(q, qp, kv, out, s, scratch, scratch_floats, cores);
    }
}

template void flash256_attention<float>(sycl::queue&, const float*, bool, const AttentionSegment&, float*,
                                        const AttentionShape&, float*, int64_t);
template void flash256_attention<half>(sycl::queue&, const half*, bool, const AttentionSegment&, float*,
                                       const AttentionShape&, float*, int64_t);

}  // namespace xs::sycl_be

#include "kernel_api.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>

// Adapted from the Xenithium GQA FlashAttention implementation,
// Copyright 2026 Niluthon, Apache License 2.0.
//
// Xe2 / Battlemage, D=256, causal grouped-query attention.
//
// Round 3 optimization:
//
// The preceding kernel achieved 35-40 TFLOPS on large problems, but
// only 26.4 TFLOPS on the 512-token triangle. The principal targets
// here are the exposed K/V staging latency, the softmax reduction
// dependency chains, and the register footprint of the inner loop.
//
// 1. Software-pipeline the next K/V tile into the current P.V product.
//    Global block-2D reads are issued before independent DPAS work.
//    The results are consumed by SLM stores after that work. This
//    replaces a separate prefetch pass and moves staging off the
//    beginning of the steady-state iteration.
//
// 2. Maintain eight FP32 denominator stripes per query row. Horizontal
//    denominator reductions are performed once, in the epilogue,
//    instead of once per row per key tile.
//
// 3. Use a conservative, vectorized score-peak test. Eight individual
//    row-max reductions are needed only when a tile could exceed the
//    current normalization window. The test cannot suppress a required
//    rescale.
//
// 4. Retain the 32-key, 128-query-row work-group tile and 64 KiB
//    double-buffered SLM layout. This permits two such groups per
//    128 KiB Xe2 core. Every ESIMD work-item owns an 8x256 FP32
//    accumulator and an 8x256 FP16 query.
//
// 5. Retain reverse causal scheduling, flattened GQA rows, deterministic
//    split-K tail merging, and an alignment-independent fallback.
//
// No global attention matrix or intermediate probability matrix is
// materialized.

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

using half = sycl::half;

constexpr int D = 256;
constexpr int ROWS = 8;
constexpr int THREADS = 16;
constexpr int GROUP_ROWS = ROWS * THREADS;

constexpr int TILE = 32;
constexpr int SUB = 16;
constexpr int NSUB = TILE / SUB;
constexpr int DC = D / 16;

constexpr int A_ELEMS = ROWS * 16;
constexpr int B_ELEMS = 16 * 16;
constexpr int B_BYTES = B_ELEMS * sizeof(half);

constexpr int OUT_ELEMS = DC * A_ELEMS;
constexpr int SCORE_ELEMS = NSUB * A_ELEMS;

constexpr int STRIPES = 8;
constexpr int SUM_ELEMS = ROWS * STRIPES;

constexpr int V_OFFSET = NSUB * DC * B_BYTES;
constexpr int SLOT_BYTES = 2 * V_OFFSET;
constexpr int SLM_BYTES = 2 * SLOT_BYTES;

constexpr int MAX_SPLIT = 16;
constexpr int PART_FLOATS = ROWS * D + 16;
constexpr int UNIT_FLOATS = THREADS * PART_FLOATS;

constexpr int XE_CORES = 20;
constexpr int RESIDENT_GROUPS = 2 * XE_CORES;

constexpr float NEG_MAX = -3.40282346638528859812e38f;
constexpr float LOG2_E = 1.44269504088896340736f;

// With this reference window, the maximum unnormalized probability
// supplied to the FP16 DPAS operand is at most 2^8.
constexpr float RESCALE_WINDOW = 8.0f;

static_assert(D == 256);
static_assert(ROWS == 8);
static_assert(TILE == 32);
static_assert(NSUB == 2);
static_assert(DC == 16);
static_assert(GROUP_ROWS == 128);
static_assert(SLOT_BYTES == 32768);
static_assert(SLM_BYTES == 65536);
static_assert(OUT_ELEMS == 2048);
static_assert((PART_FLOATS * sizeof(float)) % 64 == 0);

using OutputVec = esimd::simd<float, OUT_ELEMS>;
using QueryVec = esimd::simd<half, OUT_ELEMS>;
using ProbVec = esimd::simd<half, SCORE_ELEMS>;
using ScoreVec = esimd::simd<float, SCORE_ELEMS>;
using SumVec = esimd::simd<float, SUM_ELEMS>;

struct Arguments {
    const half* q;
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

// Split only an underfilled final residency wave. In particular,
// do not introduce a merge launch for short pure-prefill triangles:
// their shortest groups naturally fill the trailing portion of the
// execution, and their output/scratch traffic is relatively expensive.
static TailPlan make_tail_plan(
    int workgroups,
    int blocks,
    int hkv,
    int ratio,
    int tokens,
    int keys,
    float* scratch,
    size_t scratch_floats) {

    TailPlan result;

    if (scratch == nullptr ||
        workgroups <= 0 ||
        scratch_floats < static_cast<size_t>(2) * UNIT_FLOATS) {
        return result;
    }

    const int tail =
        workgroups < RESIDENT_GROUPS
            ? workgroups
            : workgroups % RESIDENT_GROUPS;

    if (tail == 0)
        return result;

    const int whole = workgroups - tail;

    const int first_tail_block =
        blocks - 1 - whole / hkv;

    const int64_t flat_end = std::min<int64_t>(
        static_cast<int64_t>(tokens) * ratio,
        static_cast<int64_t>(first_tail_block + 1) *
            GROUP_ROWS);

    if (flat_end <= 0)
        return result;

    const int last_query =
        static_cast<int>((flat_end - 1) / ratio);

    const int tail_keys =
        keys - tokens + last_query + 1;

    if (tail_keys <= 0)
        return result;

    const int tiles =
        (tail_keys - 1) / TILE + 1;

    if (tiles < 8)
        return result;

    if (whole != 0 && tail > XE_CORES)
        return result;

    if (whole != 0 && keys - tokens < 256 && tiles < 40)
        return result;

    const size_t available_units =
        scratch_floats / static_cast<size_t>(UNIT_FLOATS);

    int max_split = static_cast<int>(
        std::min<size_t>(
            MAX_SPLIT,
            available_units / static_cast<size_t>(tail)));

    max_split = std::min(max_split, tiles);

    if (max_split < 2)
        return result;

    float best_cost = static_cast<float>(tiles);
    int best_split = 1;

    for (int s = 2; s <= max_split; ++s) {
        const int units = tail * s;

        if (units > 2 * RESIDENT_GROUPS)
            continue;

        const int waves =
            (units + RESIDENT_GROUPS - 1) / RESIDENT_GROUPS;

        const int length =
            (tiles + s - 1) / s;

        const float merge_cost =
            1.4f + 0.115f * static_cast<float>(units);

        const float estimate =
            static_cast<float>(waves * length) + merge_cost;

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

// Fold two equally sized portions of a vector with an elementwise
// maximum. Explicit contiguous regions avoid strided reductions in
// the common-path normalization-window test.
template <int N>
static inline __attribute__((always_inline))
esimd::simd<float, N / 2> fold_max(
    esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {

    esimd::simd<float, N / 2> lo =
        x.template select<N / 2, 1>(0);

    esimd::simd<float, N / 2> hi =
        x.template select<N / 2, 1>(N / 2);

    lo.merge(hi, hi > lo);

    return lo;
}

template <bool I8>
struct Flash256Xe2 {
    Arguments a;

    auto get(syclex::properties_tag) const {
        return syclex::properties{
            intelex::grf_size<256>
        };
    }

    // One P.V quarter consists of eight independent 8x16 accumulator
    // updates. The probability fragment is shared by all eight DPAS
    // instructions. The caller interleaves these quarters with global
    // K/V reads and writes into the opposite SLM buffer.
    template <int S, int DC0>
    static inline __attribute__((always_inline))
    void pv_quarter(
        OutputVec& output,
        ProbVec& probabilities,
        uint32_t slot) SYCL_ESIMD_FUNCTION {

        static_assert(S == 0 || S == 1);
        static_assert(DC0 == 0 || DC0 == 8);

        esimd::simd<half, A_ELEMS> ph =
            probabilities.template select<A_ELEMS, 1>(
                S * A_ELEMS);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const int dc = DC0 + d;

            esimd::simd<half, B_ELEMS> bv =
                esimd::slm_block_load<half, B_ELEMS>(
                    slot + static_cast<uint32_t>(
                        V_OFFSET +
                        (S * DC + dc) * B_BYTES));

            esimd::simd<float, A_ELEMS> acc =
                output.template select<A_ELEMS, 1>(
                    dc * A_ELEMS);

            output.template select<A_ELEMS, 1>(
                dc * A_ELEMS) =
                xmx::dpas<8, 8, float, float, half, half>(
                    acc, bv, ph);
        }
    }

    // FP16 key fragments use a hardware transpose of packed FP16
    // pairs. One work-item stages two adjacent dimension fragments
    // for one 16-token subtile.
    //
    // Pipeline=false: initial prologue, no P.V work.
    // Pipeline=true:  next-tile staging overlaps the current P.V.
    template <bool Pipeline>
    static inline __attribute__((always_inline))
    void stage_fp16(
        const half* k,
        const half* v,
        int height,
        uint32_t pitch,
        int sub,
        int pair,
        uint32_t dst_slot,
        uint32_t src_slot,
        OutputVec& output,
        ProbVec& probabilities) SYCL_ESIMD_FUNCTION {

        const int y = sub * SUB;
        const int dc0 = pair * 2;

        const auto* kd =
            reinterpret_cast<const uint32_t*>(k);

        const auto* vw =
            reinterpret_cast<const uint16_t*>(v);

        const uint32_t key_dst =
            dst_slot + static_cast<uint32_t>(
                (dc0 * NSUB + sub) * B_BYTES);

        const uint32_t value_dst =
            dst_slot + static_cast<uint32_t>(
                V_OFFSET + (sub * DC + dc0) * B_BYTES);

        {
            esimd::simd<uint32_t, 128> k0 =
                esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                    kd,
                    D * 2 - 1,
                    height - 1,
                    pitch - 1,
                    dc0 * 8,
                    y);

            if constexpr (Pipeline) {
                pv_quarter<0, 0>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::slm_block_store<uint32_t, 128>(
                key_dst,
                k0);
        }

        {
            esimd::simd<uint32_t, 128> k1 =
                esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                    kd,
                    D * 2 - 1,
                    height - 1,
                    pitch - 1,
                    (dc0 + 1) * 8,
                    y);

            if constexpr (Pipeline) {
                pv_quarter<0, 8>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::slm_block_store<uint32_t, 128>(
                key_dst + NSUB * B_BYTES,
                k1);
        }

        {
            // Hardware VNNI transformation makes consecutive token
            // rows the two FP16 components of a DPAS B dword.
            esimd::simd<uint16_t, B_ELEMS> v0 =
                esimd::load_2d<uint16_t, 16, 16, 1, false, true>(
                    vw,
                    D * 2 - 1,
                    height - 1,
                    pitch - 1,
                    dc0 * 16,
                    y);

            if constexpr (Pipeline) {
                pv_quarter<1, 0>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::slm_block_store<uint16_t, B_ELEMS>(
                value_dst,
                v0);
        }

        {
            esimd::simd<uint16_t, B_ELEMS> v1 =
                esimd::load_2d<uint16_t, 16, 16, 1, false, true>(
                    vw,
                    D * 2 - 1,
                    height - 1,
                    pitch - 1,
                    (dc0 + 1) * 16,
                    y);

            if constexpr (Pipeline) {
                pv_quarter<1, 8>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::slm_block_store<uint16_t, B_ELEMS>(
                value_dst + B_BYTES,
                v1);
        }
    }

    // INT8 keys are widened exactly to FP16 code values. The FP32
    // scale is applied after Q.K, avoiding an additional rounding of
    // every key element. Values are dequantized once per work-group
    // and stored in the FP16 DPAS B layout.
    template <bool Pipeline>
    static inline __attribute__((always_inline))
    void stage_int8(
        const int8_t* k,
        const int8_t* v,
        const float* vscale,
        int hkv,
        int height,
        uint32_t pitch,
        int sub,
        int pair,
        uint32_t dst_slot,
        uint32_t src_slot,
        OutputVec& output,
        ProbVec& probabilities) SYCL_ESIMD_FUNCTION {

        const int y = sub * SUB;
        const int dc0 = pair * 2;

        const auto* kd =
            reinterpret_cast<const uint32_t*>(k);

        const uint32_t key_dst =
            dst_slot + static_cast<uint32_t>(
                (dc0 * NSUB + sub) * B_BYTES);

        const uint32_t value_dst =
            dst_slot + static_cast<uint32_t>(
                V_OFFSET + (sub * DC + dc0) * B_BYTES);

        {
            esimd::simd<uint32_t, 128> raw_k =
                esimd::load_2d<uint32_t, 8, 16, 1, true, false>(
                    kd,
                    D - 1,
                    height - 1,
                    pitch - 1,
                    pair * 8,
                    y);

            if constexpr (Pipeline) {
                pv_quarter<0, 0>(
                    output,
                    probabilities,
                    src_slot);

                pv_quarter<0, 8>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::simd<uint16_t, 256> packed_k =
                raw_k.template bit_cast_view<uint16_t>();

#pragma unroll
            for (int d = 0; d < 2; ++d) {
                esimd::simd<uint16_t, 128> pairs;

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    pairs.template select<16, 1>(p * 32) =
                        packed_k.template select<16, 2>(
                            d * 128 + p * 32);

                    pairs.template select<16, 1>(p * 32 + 16) =
                        packed_k.template select<16, 2>(
                            d * 128 + p * 32 + 1);
                }

                esimd::simd<int8_t, 256> codes =
                    pairs.template bit_cast_view<int8_t>();

                esimd::simd<float, 256> wide = codes;
                esimd::simd<half, 256> operand = wide;

                esimd::slm_block_store<half, B_ELEMS>(
                    key_dst +
                        static_cast<uint32_t>(
                            d * NSUB * B_BYTES),
                    operand);
            }
        }

        {
            const auto* vb =
                reinterpret_cast<const uint8_t*>(v);

            esimd::simd<uint8_t, 512> raw_v =
                esimd::load_2d<uint8_t, 32, 16>(
                    vb,
                    D - 1,
                    height - 1,
                    pitch - 1,
                    pair * 32,
                    y);

            esimd::simd<int32_t, 16> token(y, 1);

            esimd::simd<uint32_t, 16> offsets =
                esimd::simd<uint32_t, 16>(token) *
                static_cast<uint32_t>(
                    hkv * sizeof(float));

            offsets.merge(
                esimd::simd<uint32_t, 16>(0u),
                token >= height);

            esimd::simd<float, 16> scales =
                esimd::gather<float, 16>(
                    vscale,
                    offsets);

            if constexpr (Pipeline) {
                pv_quarter<1, 0>(
                    output,
                    probabilities,
                    src_slot);

                pv_quarter<1, 8>(
                    output,
                    probabilities,
                    src_slot);
            }

            esimd::simd<int8_t, 512> signed_v =
                raw_v.template bit_cast_view<int8_t>();

#pragma unroll
            for (int d = 0; d < 2; ++d) {
                esimd::simd<half, B_ELEMS> operand;

#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    esimd::simd<int8_t, 16> codes =
                        signed_v.template select<16, 1>(
                            r * 32 + d * 16);

                    esimd::simd<float, 16> wide = codes;

                    const float row_scale = scales[r];

                    esimd::simd<half, 16> values =
                        wide * row_scale;

                    operand.template select<16, 2>(
                        (r / 2) * 32 + r % 2) =
                        values;
                }

                esimd::slm_block_store<half, B_ELEMS>(
                    value_dst +
                        static_cast<uint32_t>(d * B_BYTES),
                    operand);
            }
        }
    }

    template <bool Pipeline>
    static inline __attribute__((always_inline))
    void stage_tile(
        const Arguments& p,
        size_t kv_row,
        int height,
        uint32_t pitch,
        int sub,
        int pair,
        uint32_t dst_slot,
        uint32_t src_slot,
        OutputVec& output,
        ProbVec& probabilities) SYCL_ESIMD_FUNCTION {

        if constexpr (I8) {
            stage_int8<Pipeline>(
                p.k8 + kv_row * D,
                p.v8 + kv_row * D,
                p.vs + kv_row,
                p.hkv,
                height,
                pitch,
                sub,
                pair,
                dst_slot,
                src_slot,
                output,
                probabilities);
        } else {
            stage_fp16<Pipeline>(
                p.k16 + kv_row * D,
                p.v16 + kv_row * D,
                height,
                pitch,
                sub,
                pair,
                dst_slot,
                src_slot,
                output,
                probabilities);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<SLM_BYTES>();

        const int wi =
            static_cast<int>(it.get_local_id(0));

        const int group =
            static_cast<int>(it.get_group(0));

        const bool partial = group >= a.whole;

        const int unit =
            partial ? group - a.whole : 0;

        const int tail_index =
            partial ? unit / a.split : 0;

        const int split_index =
            partial ? unit - tail_index * a.split : 0;

        const int logical_group =
            partial ? a.whole + tail_index : group;

        const int block =
            a.blocks - 1 - logical_group / a.hkv;

        const int kv_head =
            logical_group % a.hkv;

        // Flatten query-token and within-group head coordinates.
        // No head padding is required for G=6 or other ratios.
        const int64_t first =
            static_cast<int64_t>(block) * GROUP_ROWS;

        const int64_t total =
            static_cast<int64_t>(a.tokens) * a.ratio;

        const int valid =
            total - first < GROUP_ROWS
                ? static_cast<int>(total - first)
                : GROUP_ROWS;

        const int past = a.keys - a.tokens;

        const int first_position =
            past + static_cast<int>(first / a.ratio);

        const int end_position =
            past +
            static_cast<int>((first + valid - 1) / a.ratio) +
            1;

        const int all_tiles =
            end_position > 0
                ? (end_position - 1) / TILE + 1
                : 0;

        int tile_begin = 0;
        int tile_end = all_tiles;

        if (partial) {
            tile_begin = static_cast<int>(
                static_cast<int64_t>(all_tiles) *
                split_index / a.split);

            tile_end = static_cast<int>(
                static_cast<int64_t>(all_tiles) *
                (split_index + 1) / a.split);
        }

        constexpr int ELEM_BYTES = I8 ? 1 : 2;

        const uint32_t pitch =
            static_cast<uint32_t>(
                a.hkv * D * ELEM_BYTES);

        const int stage_sub = wi / 8;
        const int stage_pair = wi % 8;

        const int local_first = wi * ROWS;
        const bool active = local_first < valid;

        const int64_t flat_first =
            first + local_first;

        const int initial_token =
            static_cast<int>(flat_first / a.ratio);

        const int initial_head =
            static_cast<int>(flat_first % a.ratio);

        OutputVec output(0.0f);
        ProbVec probabilities;

        // Prologue: populate slot zero. All work-items participate,
        // including those without a valid query in a partial group.
        //
        // There is intentionally no barrier here: private Q loads and
        // layout preparation can proceed while other work-items finish
        // their initial K/V staging.
        if (tile_begin < tile_end) {
            const int t0 = tile_begin * TILE;

            const int remaining =
                end_position - t0;

            const int height =
                remaining < TILE ? remaining : TILE;

            const size_t kv_row =
                static_cast<size_t>(t0) * a.hkv +
                kv_head;

            stage_tile<false>(
                a,
                kv_row,
                height,
                pitch,
                stage_sub,
                stage_pair,
                0u,
                0u,
                output,
                probabilities);
        }

        QueryVec qa;
        esimd::simd<int32_t, ROWS> positions;

        if (active) {
            int token = initial_token;
            int head = initial_head;

#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int safe_token =
                    token < a.tokens
                        ? token
                        : a.tokens - 1;

                positions[r] = past + safe_token;

                const size_t qrow =
                    static_cast<size_t>(safe_token) * a.hq +
                    kv_head * a.ratio + head;

                const half* qp = a.q + qrow * D;

#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    esimd::simd<half, 128> qv =
                        esimd::block_load<half, 128>(
                            qp + b * 128);

#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        qa.template select<16, 1>(
                            (b * 8 + d) * A_ELEMS +
                            r * 16) =
                            qv.template select<16, 1>(
                                d * 16);
                    }
                }

                ++head;

                const bool carry =
                    head == a.ratio;

                head = carry ? 0 : head;
                token += static_cast<int>(carry);
            }
        }

        esimd::simd<float, ROWS> running_ref(NEG_MAX);

        // Each row has eight independent denominator chains.
        // This costs four GRFs in total and removes the repeated
        // horizontal sum reductions from the steady-state loop.
        SumVec striped_sum(0.0f);

        // Lower bound on every row's permitted peak. If no score
        // exceeds this value, all current references remain valid.
        float common_limit = NEG_MAX;

#pragma unroll 1
        for (int tile = tile_begin; tile < tile_end; ++tile) {
            const int t0 = tile * TILE;

            const int remaining =
                end_position - t0;

            const int height =
                remaining < TILE ? remaining : TILE;

            const uint32_t slot =
                static_cast<uint32_t>(
                    (tile - tile_begin) & 1) * SLOT_BYTES;

            const uint32_t next_slot =
                slot ^ static_cast<uint32_t>(SLOT_BYTES);

            const size_t kv_row =
                static_cast<size_t>(t0) * a.hkv +
                kv_head;

            const bool has_next =
                tile + 1 < tile_end;

            // The previous iteration populated this slot. The
            // opposite slot can be overwritten after this barrier:
            // all readers of that older slot have arrived here.
            esimd::barrier();

            if (!active) {
                // Inactive work-items still own K/V staging
                // responsibilities and must reach every barrier.
                if (has_next) {
                    const int next_remaining =
                        remaining - TILE;

                    const int next_height =
                        next_remaining < TILE
                            ? next_remaining
                            : TILE;

                    const size_t next_row =
                        kv_row +
                        static_cast<size_t>(TILE) * a.hkv;

                    stage_tile<false>(
                        a,
                        next_row,
                        next_height,
                        pitch,
                        stage_sub,
                        stage_pair,
                        next_slot,
                        slot,
                        output,
                        probabilities);
                }

                continue;
            }

            // Two independent 8x16 accumulator chains. The same
            // query fragment is reused by both DPAS operations.
            ScoreVec scores(0.0f);

#pragma unroll
            for (int dc = 0; dc < DC; ++dc) {
                esimd::simd<half, A_ELEMS> aq =
                    qa.template select<A_ELEMS, 1>(
                        dc * A_ELEMS);

                esimd::simd<half, B_ELEMS> bk0 =
                    esimd::slm_block_load<half, B_ELEMS>(
                        slot + static_cast<uint32_t>(
                            (dc * NSUB) * B_BYTES));

                esimd::simd<half, B_ELEMS> bk1 =
                    esimd::slm_block_load<half, B_ELEMS>(
                        slot + static_cast<uint32_t>(
                            (dc * NSUB + 1) * B_BYTES));

                esimd::simd<float, A_ELEMS> acc0 =
                    scores.template select<A_ELEMS, 1>(0);

                esimd::simd<float, A_ELEMS> acc1 =
                    scores.template select<A_ELEMS, 1>(
                        A_ELEMS);

                scores.template select<A_ELEMS, 1>(0) =
                    xmx::dpas<8, 8, float, float, half, half>(
                        acc0,
                        bk0,
                        aq);

                scores.template select<A_ELEMS, 1>(
                    A_ELEMS) =
                    xmx::dpas<8, 8, float, float, half, half>(
                        acc1,
                        bk1,
                        aq);
            }

            // Convert scores to base-2 exponential units.
            if constexpr (I8) {
                esimd::simd<int32_t, TILE> ids(0, 1);

                esimd::simd<uint32_t, TILE> offsets =
                    esimd::simd<uint32_t, TILE>(ids) *
                    static_cast<uint32_t>(
                        a.hkv * sizeof(float));

                offsets.merge(
                    esimd::simd<uint32_t, TILE>(0u),
                    ids >= height);

                esimd::simd<float, TILE> key_scale =
                    esimd::gather<float, TILE>(
                        a.ks + kv_row,
                        offsets);

                key_scale *= a.scale2;

                esimd::simd<float, 16> ks0 =
                    key_scale.template select<16, 1>(0);

                esimd::simd<float, 16> ks1 =
                    key_scale.template select<16, 1>(16);

#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    scores.template select<16, 1>(
                        r * 16) *= ks0;

                    scores.template select<16, 1>(
                        A_ELEMS + r * 16) *= ks1;
                }
            } else {
                scores *= a.scale2;
            }

            // The entire causal mask is outside the common softmax
            // path. Only key tiles overlapping the diagonal need it.
            if (t0 + TILE - 1 > first_position) {
                esimd::simd<int32_t, 16> ids0(t0, 1);

                esimd::simd<int32_t, 16> ids1(
                    t0 + SUB,
                    1);

                esimd::simd<float, 16> masked(-INFINITY);

#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int position = positions[r];

                    esimd::simd<float, 16> s0 =
                        scores.template select<16, 1>(
                            r * 16);

                    esimd::simd<float, 16> s1 =
                        scores.template select<16, 1>(
                            A_ELEMS + r * 16);

                    s0.merge(masked, ids0 > position);
                    s1.merge(masked, ids1 > position);

                    scores.template select<16, 1>(
                        r * 16) = s0;

                    scores.template select<16, 1>(
                        A_ELEMS + r * 16) = s1;
                }
            }

            // Conservative score-window test:
            //
            // common_limit = min_r(reference[r]) + window.
            //
            // If max(scores) <= common_limit then, for every row r,
            // max(scores[r]) <= reference[r] + window.
            //
            // A positive result is only a request to examine the
            // individual rows, not an unconditional rescale.
            {
                esimd::simd<float, 128> m128 =
                    fold_max<256>(scores);

                esimd::simd<float, 64> m64 =
                    fold_max<128>(m128);

                esimd::simd<float, 32> m32 =
                    fold_max<64>(m64);

                const bool inspect_rows =
                    (m32 > common_limit).any();

                if (inspect_rows) {
                    esimd::simd<float, ROWS> updated_ref =
                        running_ref;

#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        esimd::simd<float, 16> s0 =
                            scores.template select<16, 1>(
                                r * 16);

                        esimd::simd<float, 16> s1 =
                            scores.template select<16, 1>(
                                A_ELEMS + r * 16);

                        s0.merge(s1, s1 > s0);

                        const float peak =
                            esimd::hmax<float>(s0);

                        const float previous =
                            running_ref[r];

                        updated_ref[r] =
                            peak > previous + RESCALE_WINDOW
                                ? peak
                                : previous;
                    }

                    if (tile != tile_begin &&
                        (updated_ref > running_ref).any()) {

                        esimd::simd<float, ROWS> alpha =
                            esimd::exp2(
                                running_ref - updated_ref);

                        esimd::simd<float, A_ELEMS> factor;

#pragma unroll
                        for (int r = 0; r < ROWS; ++r) {
                            const float ar = alpha[r];

                            factor.template select<16, 1>(
                                r * 16) = ar;

                            striped_sum.template select<
                                STRIPES, 1>(
                                    r * STRIPES) *= ar;
                        }

#pragma unroll
                        for (int dc = 0; dc < DC; ++dc) {
                            output.template select<A_ELEMS, 1>(
                                dc * A_ELEMS) *= factor;
                        }
                    }

                    running_ref = updated_ref;

                    // Compute the minimum via the supported hmax
                    // operation. NEG_MAX remains a finite reference
                    // for entirely masked rows.
                    esimd::simd<float, ROWS> negative_ref =
                        -running_ref;

                    common_limit =
                        -esimd::hmax<float>(negative_ref) +
                        RESCALE_WINDOW;
                }
            }

            // Compute FP32 exponentials and accumulate eight FP32
            // denominator stripes per row. Only the probability
            // operands entering P.V are rounded to FP16.
            //
            // Each stripe receives positions i, i+8, i+16, i+24
            // of the current key tile.
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float ref = running_ref[r];

                esimd::simd<float, 16> s0 =
                    scores.template select<16, 1>(
                        r * 16);

                esimd::simd<float, 16> s1 =
                    scores.template select<16, 1>(
                        A_ELEMS + r * 16);

                esimd::simd<float, 16> p0 =
                    esimd::exp2(s0 - ref);

                esimd::simd<float, 16> p1 =
                    esimd::exp2(s1 - ref);

                esimd::simd<float, 16> pair_sum =
                    p0 + p1;

                esimd::simd<float, STRIPES> lo =
                    pair_sum.template select<STRIPES, 1>(0);

                esimd::simd<float, STRIPES> hi =
                    pair_sum.template select<STRIPES, 1>(
                        STRIPES);

                striped_sum.template select<STRIPES, 1>(
                    r * STRIPES) += lo + hi;

                esimd::simd<half, 16> hp0 = p0;
                esimd::simd<half, 16> hp1 = p1;

                probabilities.template select<16, 1>(
                    r * 16) = hp0;

                probabilities.template select<16, 1>(
                    A_ELEMS + r * 16) = hp1;
            }

            // At this point the Q.K score registers are dead.
            // Use the freed register space for the next tile's
            // global block-load responses.
            //
            // The stage and compute operations target distinct SLM
            // slots. No additional reader-completion barrier is
            // necessary between them.
            if (has_next) {
                const int next_remaining =
                    remaining - TILE;

                const int next_height =
                    next_remaining < TILE
                        ? next_remaining
                        : TILE;

                const size_t next_row =
                    kv_row +
                    static_cast<size_t>(TILE) * a.hkv;

                stage_tile<true>(
                    a,
                    next_row,
                    next_height,
                    pitch,
                    stage_sub,
                    stage_pair,
                    next_slot,
                    slot,
                    output,
                    probabilities);
            } else {
                // Drain the pipeline without issuing speculative
                // reads beyond the assigned split or the causal end.
                pv_quarter<0, 0>(
                    output,
                    probabilities,
                    slot);

                pv_quarter<0, 8>(
                    output,
                    probabilities,
                    slot);

                pv_quarter<1, 0>(
                    output,
                    probabilities,
                    slot);

                pv_quarter<1, 8>(
                    output,
                    probabilities,
                    slot);
            }
        }

        if (!active)
            return;

        // The only horizontal denominator reductions in the entire
        // key traversal. Each stripe has retained FP32 precision.
        esimd::simd<float, ROWS> running_sum;

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            esimd::simd<float, STRIPES> stripe =
                striped_sum.template select<STRIPES, 1>(
                    r * STRIPES);

            running_sum[r] =
                esimd::reduce<float>(
                    stripe,
                    std::plus<>());
        }

        if (partial) {
            float* pb =
                a.scratch +
                (static_cast<size_t>(unit) * THREADS + wi) *
                    PART_FLOATS;

            esimd::block_store<float, ROWS>(
                pb,
                running_ref);

            esimd::block_store<float, ROWS>(
                pb + ROWS,
                running_sum);

            // Partial output is row-major so each merge work-item
            // can read its entire row with two contiguous loads.
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (local_first + r >= valid)
                    continue;

#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    esimd::simd<float, 128> row_block;

#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        row_block.template select<16, 1>(
                            d * 16) =
                            output.template select<16, 1>(
                                (b * 8 + d) * A_ELEMS +
                                r * 16);
                    }

                    esimd::block_store<float, 128>(
                        pb + 16 + r * D + b * 128,
                        row_block);
                }
            }

            return;
        }

        // Vectorized normalization with explicitly safe divisors
        // for rows having no visible keys.
        esimd::simd<float, ROWS> safe_sum =
            running_sum;

        safe_sum.merge(
            esimd::simd<float, ROWS>(1.0f),
            running_sum <= 0.0f);

        esimd::simd<float, ROWS> inverse =
            1.0f / safe_sum;

        inverse.merge(
            esimd::simd<float, ROWS>(0.0f),
            running_sum <= 0.0f);

        int token = initial_token;
        int head = initial_head;

#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (local_first + r < valid) {
                const size_t out_row =
                    static_cast<size_t>(token) * a.hq +
                    kv_head * a.ratio + head;

                float* op = a.out + out_row * D;

                const float inv = inverse[r];

#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    esimd::simd<float, 128> row_block;

#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        row_block.template select<16, 1>(
                            d * 16) =
                            output.template select<16, 1>(
                                (b * 8 + d) * A_ELEMS +
                                r * 16);
                    }

                    esimd::block_store<float, 128>(
                        op + b * 128,
                        row_block * inv);
                }
            }

            ++head;

            const bool carry = head == a.ratio;

            head = carry ? 0 : head;
            token += static_cast<int>(carry);
        }
    }
};

// Deterministic FP32 split-K merge.
//
// A partial numerator and denominator are relative to the same local
// normalization reference. Multiplying both by exp2(local-global)
// therefore gives a numerically stable, consistent merge even when
// the local reference was retained across several score peaks.
struct Flash256MergeXe2 {
    Arguments a;
    int tail;

    auto get(syclex::properties_tag) const {
        return syclex::properties{
            intelex::grf_size<256>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t id = it.get_global_id(0);

        if (id >= static_cast<size_t>(tail) * GROUP_ROWS)
            return;

        const int tail_index =
            static_cast<int>(id / GROUP_ROWS);

        const int within =
            static_cast<int>(id % GROUP_ROWS);

        const int logical_group =
            a.whole + tail_index;

        const int block =
            a.blocks - 1 - logical_group / a.hkv;

        const int kv_head =
            logical_group % a.hkv;

        const int64_t flat =
            static_cast<int64_t>(block) * GROUP_ROWS +
            within;

        if (flat >=
            static_cast<int64_t>(a.tokens) * a.ratio) {
            return;
        }

        const int token =
            static_cast<int>(flat / a.ratio);

        const int head =
            static_cast<int>(flat % a.ratio);

        const int wi = within / ROWS;
        const int r = within % ROWS;

        const float* base =
            a.scratch +
            (static_cast<size_t>(tail_index) *
                 a.split * THREADS +
             wi) *
                PART_FLOATS;

        esimd::simd<int32_t, MAX_SPLIT> indices(0, 1);

        esimd::simd<uint32_t, MAX_SPLIT> offsets =
            esimd::simd<uint32_t, MAX_SPLIT>(indices) *
            static_cast<uint32_t>(
                UNIT_FLOATS * sizeof(float));

        offsets.merge(
            esimd::simd<uint32_t, MAX_SPLIT>(0u),
            indices >= a.split);

        esimd::simd<float, MAX_SPLIT> references =
            esimd::gather<float, MAX_SPLIT>(
                base + r,
                offsets);

        esimd::simd<float, MAX_SPLIT> sums =
            esimd::gather<float, MAX_SPLIT>(
                base + ROWS + r,
                offsets);

        sums.merge(
            esimd::simd<float, MAX_SPLIT>(0.0f),
            indices >= a.split);

        references.merge(
            esimd::simd<float, MAX_SPLIT>(NEG_MAX),
            sums <= 0.0f);

        const float global_ref =
            esimd::hmax<float>(references);

        esimd::simd<float, MAX_SPLIT> weight =
            esimd::exp2(references - global_ref);

        weight.merge(
            esimd::simd<float, MAX_SPLIT>(0.0f),
            sums <= 0.0f);

        esimd::simd<float, MAX_SPLIT> scaled_sum =
            weight * sums;

        const float denominator =
            esimd::reduce<float>(
                scaled_sum,
                std::plus<>());

        const float inv =
            denominator > 0.0f
                ? 1.0f / denominator
                : 0.0f;

        const size_t out_row =
            static_cast<size_t>(token) * a.hq +
            kv_head * a.ratio + head;

        float* op = a.out + out_row * D;

        esimd::simd<float, 128> low(0.0f);
        esimd::simd<float, 128> high(0.0f);

#pragma unroll 1
        for (int s = 0; s < a.split; ++s) {
            const float* pp =
                base +
                static_cast<size_t>(s) * UNIT_FLOATS +
                16 + r * D;

            const float w = weight[s];

            esimd::simd<float, 128> v0 =
                esimd::block_load<float, 128>(pp);

            esimd::simd<float, 128> v1 =
                esimd::block_load<float, 128>(pp + 128);

            low += v0 * w;
            high += v1 * w;
        }

        esimd::block_store<float, 128>(
            op,
            low * inv);

        esimd::block_store<float, 128>(
            op + 128,
            high * inv);
    }
};

// Alignment-independent fallback for USM suballocations that do not
// meet the surface-base requirements of Xe2 block-2D instructions.
template <bool I8>
class Flash256UnalignedKernel;

template <bool I8>
static void launch_unaligned(
    sycl::queue& q,
    const Arguments& a,
    float scale) {

    constexpr size_t SG = 16;
    constexpr size_t LOCAL = 128;

    const size_t rows =
        static_cast<size_t>(a.tokens) * a.hq;

    const size_t global =
        ((rows * SG + LOCAL - 1) / LOCAL) * LOCAL;

    q.submit([&](sycl::handler& h) {
        h.parallel_for<Flash256UnalignedKernel<I8>>(
            sycl::nd_range<1>(
                sycl::range<1>(global),
                sycl::range<1>(LOCAL)),
            [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(16)]] {

                const sycl::sub_group sg =
                    it.get_sub_group();

                const size_t row =
                    it.get_group(0) * (LOCAL / SG) +
                    sg.get_group_linear_id();

                if (row >= rows)
                    return;

                const int lane =
                    static_cast<int>(
                        sg.get_local_linear_id());

                const int token =
                    static_cast<int>(row / a.hq);

                const int q_head =
                    static_cast<int>(row % a.hq);

                const int kv_head =
                    q_head / a.ratio;

                const int visible =
                    a.keys - a.tokens + token + 1;

                float query[16];
                float accum[16];

#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    query[d] =
                        static_cast<float>(
                            a.q[row * D + d * 16 + lane]);

                    accum[d] = 0.0f;
                }

                float m = NEG_MAX;
                float l = 0.0f;

                for (int k = 0; k < visible; ++k) {
                    const size_t kv_row =
                        static_cast<size_t>(k) * a.hkv +
                        kv_head;

                    const size_t off =
                        kv_row * D + lane;

                    float dot = 0.0f;

#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        float key;

                        if constexpr (I8) {
                            key = static_cast<float>(
                                a.k8[off + d * 16]);
                        } else {
                            key = static_cast<float>(
                                a.k16[off + d * 16]);
                        }

                        dot = sycl::fma(
                            query[d],
                            key,
                            dot);
                    }

                    float score =
                        sycl::reduce_over_group(
                            sg,
                            dot,
                            sycl::plus<float>());

                    score *= scale;

                    if constexpr (I8)
                        score *= a.ks[kv_row];

                    const float next =
                        sycl::fmax(m, score);

                    const float alpha =
                        sycl::exp(m - next);

                    const float prob =
                        sycl::exp(score - next);

                    l = l * alpha + prob;
                    m = next;

                    float value_scale = 1.0f;

                    if constexpr (I8)
                        value_scale = a.vs[kv_row];

#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        float value;

                        if constexpr (I8) {
                            value =
                                static_cast<float>(
                                    a.v8[off + d * 16]) *
                                value_scale;
                        } else {
                            value =
                                static_cast<float>(
                                    a.v16[off + d * 16]);
                        }

                        accum[d] =
                            sycl::fma(
                                prob,
                                value,
                                accum[d] * alpha);
                    }
                }

                const float inv =
                    l > 0.0f ? 1.0f / l : 0.0f;

#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    a.out[row * D + d * 16 + lane] =
                        accum[d] * inv;
                }
            });
    });
}

template <bool I8>
static void launch_xe2(
    sycl::queue& q,
    Arguments args,
    float scale,
    size_t scratch_floats) {

    const uintptr_t k_address =
        I8
            ? reinterpret_cast<uintptr_t>(args.k8)
            : reinterpret_cast<uintptr_t>(args.k16);

    const uintptr_t v_address =
        I8
            ? reinterpret_cast<uintptr_t>(args.v8)
            : reinterpret_cast<uintptr_t>(args.v16);

    const uintptr_t q_address =
        reinterpret_cast<uintptr_t>(args.q);

    const uintptr_t out_address =
        reinterpret_cast<uintptr_t>(args.out);

    const size_t pitch_bytes =
        static_cast<size_t>(args.hkv) * D *
        (I8 ? sizeof(int8_t) : sizeof(half));

    // D=256 preserves the block-2D alignment of every subsequent
    // token/head surface base. Guard excessively large dynamic
    // strides as well as unaligned USM suballocations.
    if (((k_address | v_address) & uintptr_t(63)) != 0 ||
        ((q_address | out_address) & uintptr_t(15)) != 0 ||
        pitch_bytes > (size_t(1) << 24)) {

        launch_unaligned<I8>(
            q,
            args,
            scale);

        return;
    }

    if (args.scratch != nullptr &&
        (reinterpret_cast<uintptr_t>(args.scratch) &
         uintptr_t(63)) != 0) {
        args.scratch = nullptr;
    }

    const int workgroups =
        args.blocks * args.hkv;

    const TailPlan plan = make_tail_plan(
        workgroups,
        args.blocks,
        args.hkv,
        args.ratio,
        args.tokens,
        args.keys,
        args.scratch,
        scratch_floats);

    args.whole = workgroups - plan.tail;
    args.split = plan.split;

    const size_t launch_groups =
        static_cast<size_t>(args.whole) +
        static_cast<size_t>(plan.tail) * plan.split;

    const Flash256Xe2<I8> kernel{args};

    const sycl::event main_event = q.submit(
        [&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(
                    sycl::range<1>(
                        launch_groups * THREADS),
                    sycl::range<1>(THREADS)),
                kernel);
        });

    if (plan.tail == 0)
        return;

    const Flash256MergeXe2 merge{
        args,
        plan.tail
    };

    const size_t merge_items =
        static_cast<size_t>(plan.tail) * GROUP_ROWS;

    q.submit([&](sycl::handler& h) {
        // Preserve correctness on out-of-order queues.
        h.depends_on(main_event);

        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(merge_items),
                sycl::range<1>(16)),
            merge);
    });
}

} // namespace

void launch_flash256_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K_fp16,
    const sycl::half* V_fp16,
    const int8_t* K_i8,
    const int8_t* V_i8,
    const float* K_scales,
    const float* V_scales,
    float* Out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int N,
    int Hq,
    int Hkv,
    float scale,
    bool kv_i8) {

    if (T <= 0 ||
        Hq <= 0 ||
        Hkv <= 0 ||
        Hq % Hkv != 0) {
        return;
    }

    if (N <= 0) {
        q.memset(
            Out,
            0,
            static_cast<size_t>(T) *
                Hq * D * sizeof(float));

        return;
    }

    const int ratio = Hq / Hkv;

    const int blocks = static_cast<int>(
        (static_cast<int64_t>(T) * ratio +
         GROUP_ROWS - 1) /
        GROUP_ROWS);

    const Arguments args{
        Q,
        K_fp16,
        V_fp16,
        K_i8,
        V_i8,
        K_scales,
        V_scales,
        Out,
        scratch,
        T,
        N,
        Hq,
        Hkv,
        ratio,
        blocks,
        0,
        1,
        scale * LOG2_E
    };

    if (kv_i8) {
        launch_xe2<true>(
            q,
            args,
            scale,
            scratch_floats);
    } else {
        launch_xe2<false>(
            q,
            args,
            scale,
            scratch_floats);
    }
}

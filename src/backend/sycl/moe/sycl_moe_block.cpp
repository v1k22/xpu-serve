// Adapted from Xenithium src/kernels/moe/moe.cpp (moe_decode's launches: route, gate_up, down, combine; moe_rows'
// route and combine) and include/xenithium/kernels/moe/moe.hpp (MoeRoute) (https://github.com/Niluthon/Xenithium,
// commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0 (third_party/xenithium/LICENSE). Changes: the router's
// GEMV stays the graph's MatMul, and the shared expert's gate logit is a dot product in the route's launch (theirs: a
// row appended to the router), added up by down; the route ranks the softmax probabilities in f32, ties to the lower
// expert id, as TopK(Softmax) does (theirs: bf16 logits in 32-bit keys), and renormalizes them by their sum; the step's
// experts listed once each in ascending id with the rows that picked them (a presence bitmap and popcounts, as
// theirs), the shared expert as the last slot (theirs: the grid's first work-group row), its weights the pack's q4 /
// q8 as the bank's (theirs: int8); the experts' GEMVs are ours (sycl_gemv_rows.h quant_rows_dot: lanes along K over
// the pack's q4 / q8 rows in their stored layout, every row of the slot read with each chunk of codes, f32 x and h) in
// place of their DPAS bodies over 1 KB W4 tiles: on our row-major banks a lane per output feature streamed the codes
// at two thirds of the GEMV's rate; gate and up of two features a sub-group with silu(gate) * up in the epilogue, h in
// f32; the routed weights and the shared gate applied in down's epilogue, so the combine adds each row's slots in its
// pick order, the shared expert last (theirs: weighed in ascending slot order); SIMT kernels in place of ESIMD; no
// cards, mailboxes, CPU path, Hadamard rotation, W4A8, row packs or hit counts. Past kMoeBlockRows rows: a route by
// rows writing each row's picks with the shared expert as expert E, our grouped GEMMs (sycl_expert_gemm.cpp moe_gemm)
// and a combine reading each row's pairs where the grouping put them.
//
// The MoE block of blocks::moe with a softmax router renormalized over its top k, SwiGLU experts in a fused gate|up
// bank and a shared expert gated by sigmoid(x . w), as the SYCL session runs it once plan_moe has found its ops
// (sycl_moe.h moe_block). No float atomics: every sum runs in a fixed order, the same bits run to run.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"
#include "backend/sycl/moe/sycl_moe.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

constexpr int kSg = 16;     // a sub-group
constexpr int kTm = 8;      // the most rows of a step that takes the decode launches
constexpr int kStep = 256;  // columns of a shared gate logit's part (a sub-group's 16 values a lane)
constexpr int kSlices = kStep / kSg;
constexpr int kRouteItems = kTm * kSg;                          // the route's work-groups: a sub-group a row
constexpr int kPicks = static_cast<int>(kMoeBlockMaxTopK) + 1;  // a row's picks and its shared slot
constexpr int kSlotsMax = static_cast<int>(kMoeBlockRows * kMoeBlockMaxTopK) + 1;
constexpr int kCombineCols = 4;  // columns a combine work-item adds
constexpr int kUpFeatures = 2;   // features of h a gate_up sub-group makes (a gate and an up row each)
constexpr int kDownRows = 4;     // output features a down sub-group makes

static_assert(kMoeBlockRows == kTm, "a decode step's rows are a slot's row mask");

// What the decode route writes. Slots [0, count) are the step's routed experts in ascending id, slot count the shared
// expert's.
struct MoeRoute {
    int32_t count;
    int32_t expert[kSlotsMax];               // slot -> expert id (experts: the shared one)
    uint32_t rows[kSlotsMax];                // slot -> bit r: row r reads it
    int32_t slot[kMoeBlockRows][kPicks];     // row r's j-th pick's slot (j = k: the shared slot)
    float weight[kSlotsMax][kMoeBlockRows];  // slot u's weight in row r (the routed slots')
};

size_t align64(size_t v) {
    return (v + 63) / 64 * 64;
}

// The decode scratch: the route, the shared gate logit's parts [8, H / 256], h [slots, 8, I], y [slots, 8, H] (a slot's
// rows at their step rows; the ones that did not pick it unwritten).
struct DecodeScratch {
    size_t gp, h, y, bytes;
    DecodeScratch(const MoeBlockWeights& w, int64_t rows) {
        const auto slots = static_cast<size_t>(std::min(rows * w.top_k, w.experts) + (w.shared() ? 1 : 0));
        const auto hdim = static_cast<size_t>(w.hidden), idim = static_cast<size_t>(w.inter);
        gp = align64(sizeof(MoeRoute));
        h = gp + align64(hdim / kStep * kTm * sizeof(float));
        y = h + align64(slots * kTm * idim * sizeof(float));
        bytes = y + align64(slots * kTm * hdim * sizeof(float));
    }
};

// The prefill scratch: each row's picks (expert ids, E: the shared one) and weights [rows, k + 1], then the grouped
// GEMMs' (moe_gemm_scratch).
struct RowsScratch {
    size_t weights, gemm, bytes;
    RowsScratch(const MoeBlockWeights& w, int64_t rows, bool w4a8) {
        const auto pairs = static_cast<size_t>(rows * (w.top_k + (w.shared() ? 1 : 0)));
        weights = align64(pairs * sizeof(int32_t));
        gemm = weights + align64(pairs * sizeof(float));
        bytes = gemm + moe_gemm_scratch(w, static_cast<int64_t>(pairs), w4a8);
    }
};

// ---- the route: a sub-group a row ----
// Lane l holds experts l, l + 16, ...: their softmax probabilities as Softmax computes them (exp(l - max) times the
// reciprocal of the sum), ranked by their bits (non-negative floats order as integers); each pick the largest, then the
// lowest id (a sub-group maximum, then a minimum over the lanes that hold it), the winner removed. Lane j keeps pick j;
// the weights are the picks' probabilities over their sum in pick order.
template <int PER>
struct RowPicks {
    int expert = 0;  // lane j < k: pick j
    float weight = 0.0f;

    void route(const sycl::sub_group& sg, int lane, const float* logits, int64_t experts, int64_t top_k) {
        float p[PER];
        float peak = -std::numeric_limits<float>::infinity();
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t e = lane + kSg * j;
            p[j] = e < experts ? logits[e] : -std::numeric_limits<float>::infinity();
            peak = sycl::fmax(peak, p[j]);
        }
        peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            p[j] = lane + kSg * j < experts ? sycl::exp(p[j] - peak) : 0.0f;
            sum += p[j];
        }
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        const float inv = 1.0f / sum;
        int32_t key[PER];  // the probability's bits, -1 once picked or past the experts
#pragma unroll
        for (int j = 0; j < PER; ++j)
            key[j] = lane + kSg * j < experts ? sycl::bit_cast<int32_t>(p[j] * inv) : -1;
        float mine = 0.0f;
        for (int64_t t = 0; t < top_k; ++t) {
            int32_t best = -1;
            int best_e = std::numeric_limits<int>::max();
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                if (key[j] > best) {  // strictly: the lowest of the lane's equal keys
                    best = key[j];
                    best_e = lane + kSg * j;
                }
            }
            const int32_t top = sycl::reduce_over_group(sg, best, sycl::maximum<int32_t>());
            const int win = sycl::reduce_over_group(sg, best == top ? best_e : std::numeric_limits<int>::max(),
                                                    sycl::minimum<int>());
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                if (lane + kSg * j == win) key[j] = -1;
            }
            if (lane == t) {
                expert = win;
                mine = sycl::bit_cast<float>(top);
            }
        }
        float total = 0.0f;
        for (int64_t t = 0; t < top_k; ++t)
            total += sycl::select_from_group(sg, mine, static_cast<int>(t));
        weight = mine / total;
    }
};

// The shared expert's gate logit's part over columns [c0, c0 + 256) of row x: lane l's columns c0 + 16 j + l, in j
// order, then a sub-group sum.
template <typename SW>
inline float gate_part(const sycl::sub_group& sg, int lane, const float* x, const SW* sgw, int64_t c0) {
    float v[kSlices];
    SW w[kSlices];
#pragma unroll
    for (int j = 0; j < kSlices; ++j) {
        v[j] = x[c0 + j * kSg + lane];
        w[j] = sgw[c0 + j * kSg + lane];
    }
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < kSlices; ++j)
        dot += v[j] * static_cast<float>(w[j]);
    return sycl::reduce_over_group(sg, dot, sycl::plus<float>());
}

// Work-group 0: the routing of a step of up to 8 rows into the MoeRoute. The others: a sub-group per (row, 256
// columns), the shared expert's gate logit's part there (the down launch adds the parts in order).
template <int PER, typename SW>
struct RouteDecodeKernel {
    const float* logits;
    const float* x;
    const SW* sgw;  // null: no shared expert
    MoeRoute* rt;
    float* gp;  // [8 rows][H / 256]
    int64_t rows, experts, top_k, hidden;
    sycl::local_accessor<uint32_t, 1> masks;    // [E]: bit r, row r picked the expert
    sycl::local_accessor<uint32_t, 1> present;  // [ceil(E / 32)]: bit e, some row picked expert e

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    void operator()(sycl::nd_item<1> it) const {
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const auto lid = static_cast<int64_t>(it.get_local_linear_id());
        const sycl::sub_group sg = it.get_sub_group();
        const auto r = static_cast<int64_t>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        if (wg > 0) {  // (row, part) = unit: uniform across the sub-group
            const int64_t parts = hidden / kStep, unit = (wg - 1) * kTm + r;
            const int64_t row = unit / parts, part = unit % parts;
            if (row >= rows) return;
            const float sum = gate_part(sg, lane, x + row * hidden, sgw, part * kStep);
            if (lane == 0) gp[row * parts + part] = sum;
            return;
        }
        const int64_t words = (experts + 31) / 32;
        for (int64_t e = lid; e < experts; e += kRouteItems)
            masks[e] = 0u;
        for (int64_t i = lid; i < words; i += kRouteItems)
            present[i] = 0u;
        sycl::group_barrier(it.get_group());
        RowPicks<PER> picks;
        const bool row = r < rows;
        if (row) {
            picks.route(sg, lane, logits + r * experts, experts, top_k);
            if (lane < top_k) {
                const auto e = static_cast<size_t>(picks.expert);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(masks[e])
                    .fetch_or(1u << r);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(present[e / 32])
                    .fetch_or(1u << (e % 32));
            }
        }
        sycl::group_barrier(it.get_group());
        if (row && lane < top_k) {
            const int e = picks.expert;
            int slot = 0;  // the experts picked below e: its place in the list
            for (int i = 0; i < e / 32; ++i)
                slot += sycl::popcount(present[static_cast<size_t>(i)]);
            slot += sycl::popcount(present[static_cast<size_t>(e / 32)] & ((1u << (e % 32)) - 1u));
            rt->slot[r][lane] = slot;
            rt->weight[slot][r] = picks.weight;
            const uint32_t m = masks[static_cast<size_t>(e)];
            if (sycl::ctz(m) == static_cast<uint32_t>(r)) {  // the expert's first row lists it
                rt->expert[slot] = e;
                rt->rows[slot] = m;
            }
        }
        if (lid == 0) {
            int32_t count = 0;
            for (int64_t i = 0; i < words; ++i)
                count += static_cast<int32_t>(sycl::popcount(present[i]));
            rt->count = count;
            if (sgw != nullptr) {
                rt->expert[count] = static_cast<int32_t>(experts);
                rt->rows[count] = (1u << rows) - 1u;
                for (int64_t rr = 0; rr < rows; ++rr)
                    rt->slot[rr][top_k] = count;
            }
        }
    }
};

// ---- the experts over a step's listed slots: the GEMV of sycl_gemv_rows.h with the slot's rows as its inputs ----
// A slot's rows: the step rows of its mask in ascending order, M of them (the count rounded up to 1, 2, 4 or 8; the
// tail repeats the last, computed and not stored).
template <int M>
struct SlotRows {
    int row[M];
    int count;
    explicit SlotRows(uint32_t mask) {
        int last = 0;
        count = 0;
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const bool more = mask != 0u;
            last = more ? static_cast<int>(sycl::ctz(mask)) : last;
            row[i] = last;
            count += more ? 1 : 0;
            mask &= mask - 1u;  // 0 stays 0
        }
    }
};

// Calls f.template operator()<M>() for a slot of `n` rows.
template <typename F>
inline void by_rows(int n, F&& f) {
    if (n <= 1) return f.template operator()<1>();
    if (n <= 2) return f.template operator()<2>();
    if (n <= 4) return f.template operator()<4>();
    f.template operator()<8>();
}

// gate_up: a work-group per (slot, kQSgPerWg * kUpFeatures features of h), a sub-group per two features: their gate
// and up rows of the slot's expert (the shared expert's own weights for its slot) over the slot's rows of x, lanes
// along K; then h = silu(gate) * up for each row in f32.
template <QuantCode QC>
struct GateUpKernel {
    MoeBlockWeights w;
    const MoeRoute* rt;
    const float* x;
    float* h;
    int64_t rows;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    template <int M>
    void run(const sycl::sub_group& sg, int lane, int64_t slot, int64_t e, uint32_t mask, int64_t f) const {
        using Shape = QuantGemvShape<quant_nibbles(QC), M, false>;
        const int64_t inter = w.inter, hidden = w.hidden;
        const SlotRows<M> sr(mask);
        const float* xs[M];
#pragma unroll
        for (int mm = 0; mm < M; ++mm)
            xs[mm] = x + sr.row[mm] * hidden;
        // rows j < kUpFeatures: the gate's, then the up's; one pass over x for all of them where they are one weight
        float acc[2 * kUpFeatures][M] = {};
        if (e < w.experts) {
            int64_t rr[2 * kUpFeatures];
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j) {
                rr[j] = e * 2 * inter + f + j;
                rr[kUpFeatures + j] = e * 2 * inter + inter + f + j;
            }
            quant_rows_dot<QC, false, M, 2 * kUpFeatures, Shape::kBytes>(w.gate_up, rr, xs, lane, hidden, 0, hidden,
                                                                         acc);
        } else {
            int64_t rr[kUpFeatures];
            float g[kUpFeatures][M] = {}, u[kUpFeatures][M] = {};
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j)
                rr[j] = f + j;
            quant_rows_dot<QC, false, M, kUpFeatures, Shape::kBytes>(w.shared_gate, rr, xs, lane, hidden, 0, hidden, g);
            quant_rows_dot<QC, false, M, kUpFeatures, Shape::kBytes>(w.shared_up, rr, xs, lane, hidden, 0, hidden, u);
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j) {
#pragma unroll
                for (int mm = 0; mm < M; ++mm) {
                    acc[j][mm] = g[j][mm];
                    acc[kUpFeatures + j][mm] = u[j][mm];
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            if (mm >= sr.count) break;  // uniform across the sub-group
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j) {
                const float gs = sycl::reduce_over_group(sg, acc[j][mm], sycl::plus<float>());
                const float us = sycl::reduce_over_group(sg, acc[kUpFeatures + j][mm], sycl::plus<float>());
                if (lane == j) h[(slot * kTm + sr.row[mm]) * inter + f + j] = gs / (1.0f + sycl::exp(-gs)) * us;
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t blocks = w.inter / (kQSgPerWg * kUpFeatures);
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t slot = wg / blocks, block = wg % blocks;
        const int32_t count = rt->count;  // the record's words loaded together
        const int64_t e = rt->expert[slot];
        const uint32_t mask = rt->rows[slot];
        if (slot >= count + (w.shared() ? 1 : 0)) return;  // uniform across the work-group
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t f = (block * kQSgPerWg + sg.get_group_linear_id()) * kUpFeatures;
        by_rows(sycl::popcount(mask), [&]<int M>() { run<M>(sg, lane, slot, e, mask, f); });
    }
};

// down: a work-group per (slot, kQSgPerWg * kDownRows output features), a sub-group per four of them over the slot's
// rows of h, lanes along K; y = the sum times the slot's weight in the row (the route's, or the shared expert's
// sigmoid of its gate logit, its parts added in order).
template <QuantCode QC>
struct DownKernel {
    MoeBlockWeights w;
    const MoeRoute* rt;
    const float* h;
    const float* gp;
    float* y;
    int64_t rows;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSg>}; }

    template <int M>
    void run(const sycl::sub_group& sg, int lane, int64_t slot, int64_t e, uint32_t mask, int64_t f) const {
        using Shape = QuantGemvShape<quant_nibbles(QC), M, false>;
        const int64_t inter = w.inter, hidden = w.hidden;
        const SlotRows<M> sr(mask);
        const bool routed = e < w.experts;
        float wt[M];
        const int64_t parts = hidden / kStep;
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            if (routed) {
                wt[mm] = rt->weight[slot][sr.row[mm]];
            } else {
                float logit = 0.0f;
                for (int64_t p = 0; p < parts; ++p)
                    logit += gp[sr.row[mm] * parts + p];
                wt[mm] = 1.0f / (1.0f + sycl::exp(-logit));
            }
        }
        const float* xs[M];
#pragma unroll
        for (int mm = 0; mm < M; ++mm)
            xs[mm] = h + (slot * kTm + sr.row[mm]) * inter;
        int64_t rr[kDownRows];
#pragma unroll
        for (int j = 0; j < kDownRows; ++j)
            rr[j] = (routed ? e * hidden : 0) + std::min<int64_t>(f + j, hidden - 1);
        float acc[kDownRows][M] = {};
        quant_rows_dot<QC, false, M, kDownRows, Shape::kBytes>(routed ? w.down : w.shared_down, rr, xs, lane, inter, 0,
                                                               inter, acc);
#pragma unroll
        for (int mm = 0; mm < M; ++mm) {
            if (mm >= sr.count) break;  // uniform across the sub-group
#pragma unroll
            for (int j = 0; j < kDownRows; ++j) {
                const float v = sycl::reduce_over_group(sg, acc[j][mm], sycl::plus<float>());
                if (lane == j && f + j < hidden) y[(slot * kTm + sr.row[mm]) * hidden + f + j] = v * wt[mm];
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int64_t blocks = ceil_div(w.hidden, kQSgPerWg * kDownRows);
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t slot = wg / blocks, block = wg % blocks;
        const int32_t count = rt->count;
        const int64_t e = rt->expert[slot];
        const uint32_t mask = rt->rows[slot];
        if (slot >= count + (w.shared() ? 1 : 0)) return;  // uniform across the work-group
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t f = (block * kQSgPerWg + sg.get_group_linear_id()) * kDownRows;
        by_rows(sycl::popcount(mask), [&]<int M>() { run<M>(sg, lane, slot, e, mask, f); });
    }
};

template <QuantCode QC>
void experts_decode(sycl::queue& q, const MoeBlockWeights& w, const MoeRoute* rt, const float* x, const float* gp,
                    float* h, float* y, int64_t rows) {
    const int64_t slots = std::min(rows * w.top_k, w.experts) + (w.shared() ? 1 : 0);
    constexpr size_t local = kQSgPerWg * kSg;
    const int64_t up_wgs = slots * (w.inter / (kQSgPerWg * kUpFeatures));
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(up_wgs) * local, local),
                      GateUpKernel<QC>{w, rt, x, h, rows});
    const int64_t down_wgs = slots * ceil_div(w.hidden, kQSgPerWg * kDownRows);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(down_wgs) * local, local),
                      DownKernel<QC>{w, rt, h, gp, y, rows});
}

// out [rows, H]: the sum of each row's picks' weighed y in pick order, then the shared expert's; every pick's slot
// loaded first, then all their values.
void combine_decode(sycl::queue& q, const MoeRoute* rt, const float* y, float* out, int64_t rows, int64_t hidden,
                    int64_t top_k, bool shared) {
    const int64_t chunks = hidden / kCombineCols;
    const int64_t picks = top_k + (shared ? 1 : 0);
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(chunks)),
                         [=](sycl::item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
                             const auto r = static_cast<int>(it[0]);
                             const int c = static_cast<int>(it[1]) * kCombineCols;
                             const int hd = static_cast<int>(hidden);
                             using V = sycl::vec<float, kCombineCols>;
                             int slot[kPicks];
#pragma unroll
                             for (int j = 0; j < kPicks; ++j)
                                 slot[j] = j < picks ? rt->slot[r][j] : 0;
                             V v[kPicks];
#pragma unroll
                             for (int j = 0; j < kPicks; ++j) {
                                 v[j] = j < picks ? *reinterpret_cast<const V*>(y + (slot[j] * kTm + r) * hd + c)
                                                  : V(0.0f);
                             }
                             V acc(0.0f);
#pragma unroll
                             for (int j = 0; j < kPicks; ++j) {
                                 if (j < picks) acc += v[j];
                             }
                             *reinterpret_cast<V*>(out + r * hd + c) = acc;
                         });
}

template <int PER, typename SW>
void route_decode_t(sycl::queue& q, const float* logits, const float* x, const SW* sgw, MoeRoute* rt, float* gp,
                    int64_t rows, const MoeBlockWeights& w) {
    // the gate logit's parts: a sub-group per (row, 256 columns), kTm a work-group
    const int64_t part_wgs = sgw != nullptr ? ceil_div(rows * (w.hidden / kStep), kTm) : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint32_t, 1> masks(sycl::range<1>(static_cast<size_t>(w.experts)), cgh);
        sycl::local_accessor<uint32_t, 1> present(sycl::range<1>(static_cast<size_t>((w.experts + 31) / 32)), cgh);
        syclex::nd_launch(
            cgh, sycl::nd_range<1>(static_cast<size_t>(1 + part_wgs) * kRouteItems, kRouteItems),
            RouteDecodeKernel<PER, SW>{logits, x, sgw, rt, gp, rows, w.experts, w.top_k, w.hidden, masks, present});
    });
}

// Calls f.template operator()<PER, SW>() for the experts a lane holds and the shared gate's weight type.
template <typename F>
void route_dispatch(const MoeBlockWeights& w, F&& f) {
    const auto by_type = [&]<int PER>() {
        if (w.shared_logit_f16) return f.template operator()<PER, half>();
        return f.template operator()<PER, float>();
    };
    if (w.experts <= 8 * kSg) return by_type.template operator()<8>();
    if (w.experts <= 16 * kSg) return by_type.template operator()<16>();
    by_type.template operator()<32>();
}

// ---- single-row decode (rows == 1): three 128-register launches, no bitmap/atomics, down + combine fused ----
// One row's top_k picks are always distinct, so slots 0..top_k-1 are in pick order and slot top_k is the shared
// expert. Sub-group 0 routes the row; sub-group 1 (when shared) computes sigmoid(x . sgw) in 256-column steps.
template <int PER, typename SW>
struct RouteDecode1Kernel {
    const float* logits;
    const float* x;
    const SW* sgw;  // null: no shared expert
    MoeRoute* rt;
    int64_t experts, top_k, hidden;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        if (sgid == 0) {
            RowPicks<PER> picks;
            picks.route(sg, lane, logits, experts, top_k);
            if (lane < top_k) {
                rt->expert[lane] = picks.expert;
                rt->weight[lane][0] = picks.weight;
            }
            if (lane == 0) {
                rt->count = static_cast<int32_t>(top_k);
                if (sgw != nullptr) rt->expert[top_k] = static_cast<int32_t>(experts);
            }
            return;
        }
        float logit = 0.0f;
        for (int64_t c0 = 0; c0 < hidden; c0 += kStep) logit += gate_part(sg, lane, x, sgw, c0);
        if (lane == 0) rt->weight[top_k][0] = 1.0f / (1.0f + sycl::exp(-logit));
    }
};

// Single-row gate_up: no by_rows dispatch (128 registers), shared gate and up in one pass over x, tight h [slots, I].
template <QuantCode QC>
struct GateUp1Kernel {
    MoeBlockWeights w;
    const MoeRoute* rt;
    const float* x;
    float* h;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Shape = QuantGemvShape<quant_nibbles(QC), 1, false>;
        const int64_t inter = w.inter, hidden = w.hidden;
        const int64_t blocks = inter / (kQSgPerWg * kUpFeatures);
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t slot = wg / blocks, block = wg % blocks;
        const int64_t e = rt->expert[slot];
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t f = (block * kQSgPerWg + static_cast<int64_t>(sg.get_group_linear_id())) * kUpFeatures;
        const float* const xs[1] = {x};
        float acc[2 * kUpFeatures][1] = {};
        if (e < w.experts) {
            int64_t rr[2 * kUpFeatures];
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j) {
                rr[j] = e * 2 * inter + f + j;
                rr[kUpFeatures + j] = e * 2 * inter + inter + f + j;
            }
            quant_rows_dot<QC, false, 1, 2 * kUpFeatures, Shape::kBytes>(w.gate_up, rr, xs, lane, hidden, 0, hidden,
                                                                         acc);
        } else {
            int64_t rr[2 * kUpFeatures];
#pragma unroll
            for (int j = 0; j < kUpFeatures; ++j) rr[j] = rr[kUpFeatures + j] = f + j;
            const auto weight_of = [&](int r) -> const QuantWeight& {
                return r < kUpFeatures ? w.shared_gate : w.shared_up;
            };
            quant_rows_dot_of<QC, false, 1, 2 * kUpFeatures, Shape::kBytes>(weight_of, rr, xs, lane, hidden, 0, hidden,
                                                                            acc);
        }
#pragma unroll
        for (int j = 0; j < kUpFeatures; ++j) {
            const float gs = sycl::reduce_over_group(sg, acc[j][0], sycl::plus<float>());
            const float us = sycl::reduce_over_group(sg, acc[kUpFeatures + j][0], sycl::plus<float>());
            if (lane == j) h[slot * inter + f + j] = gs / (1.0f + sycl::exp(-gs)) * us;
        }
    }
};

// Single-row down + combine: a sub-group computes kDown1Rows output features across all picks in pick order (the
// shared expert last) and writes out directly, eliminating the y buffer and the combine launch.
constexpr int kDown1Rows = 2;

template <QuantCode QC>
struct DownCombine1Kernel {
    MoeBlockWeights w;
    const MoeRoute* rt;
    const float* h;
    float* out;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Shape = QuantGemvShape<quant_nibbles(QC), 1, false>;
        const int64_t inter = w.inter, hidden = w.hidden;
        const int64_t picks = w.top_k + (w.shared() ? 1 : 0);
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t f =
            (static_cast<int64_t>(it.get_group(0)) * kQSgPerWg + static_cast<int64_t>(sg.get_group_linear_id())) *
            kDown1Rows;
        float total[kDown1Rows] = {};
        for (int64_t slot = 0; slot < picks; ++slot) {
            const int64_t e = rt->expert[slot];
            const float wt = rt->weight[slot][0];
            const bool routed = e < w.experts;
            const float* const xs[1] = {h + slot * inter};
            int64_t rr[kDown1Rows];
#pragma unroll
            for (int j = 0; j < kDown1Rows; ++j)
                rr[j] = (routed ? e * hidden : 0) + std::min<int64_t>(f + j, hidden - 1);
            float acc[kDown1Rows][1] = {};
            quant_rows_dot<QC, false, 1, kDown1Rows, Shape::kBytes>(routed ? w.down : w.shared_down, rr, xs, lane,
                                                                    inter, 0, inter, acc);
#pragma unroll
            for (int j = 0; j < kDown1Rows; ++j) {
                const float v = sycl::reduce_over_group(sg, acc[j][0], sycl::plus<float>());
                if (lane == j) total[j] += v * wt;
            }
        }
#pragma unroll
        for (int j = 0; j < kDown1Rows; ++j) {
            if (lane == j && f + j < hidden) out[f + j] = total[j];
        }
    }
};

template <QuantCode QC>
void experts_decode_1(sycl::queue& q, const MoeBlockWeights& w, const MoeRoute* rt, const float* x, float* h,
                      float* out) {
    const int64_t slots = w.top_k + (w.shared() ? 1 : 0);
    constexpr size_t local = kQSgPerWg * kSg;
    const int64_t up_wgs = slots * (w.inter / (kQSgPerWg * kUpFeatures));
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(up_wgs) * local, local),
                      GateUp1Kernel<QC>{w, rt, x, h});
    const int64_t down_wgs = ceil_div(w.hidden, kQSgPerWg * kDown1Rows);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(down_wgs) * local, local),
                      DownCombine1Kernel<QC>{w, rt, h, out});
}

void moe_block_decode(sycl::queue& q, const float* x, const float* logits, const MoeBlockWeights& w, float* out,
                      int64_t rows, void* scratch) {
    const DecodeScratch at(w, rows);
    char* base = static_cast<char*>(scratch);
    auto* rt = reinterpret_cast<MoeRoute*>(base);
    auto* gp = reinterpret_cast<float*>(base + at.gp);
    auto* h = reinterpret_cast<float*>(base + at.h);
    auto* y = reinterpret_cast<float*>(base + at.y);
    if (rows == 1) {
        route_dispatch(w, [&]<int PER, typename SW>() {
            const size_t local = static_cast<size_t>((w.shared() ? 2 : 1) * kSg);
            syclex::nd_launch(
                q, sycl::nd_range<1>(local, local),
                RouteDecode1Kernel<PER, SW>{logits, x, static_cast<const SW*>(w.shared() ? w.shared_logit : nullptr),
                                            rt, w.experts, w.top_k, w.hidden});
        });
        switch (quant_code(w.gate_up)) {
            case QuantCode::Q8:
                return experts_decode_1<QuantCode::Q8>(q, w, rt, x, h, out);
            case QuantCode::Q4:
                return experts_decode_1<QuantCode::Q4>(q, w, rt, x, h, out);
            case QuantCode::Q4Sym:
                return experts_decode_1<QuantCode::Q4Sym>(q, w, rt, x, h, out);
        }
    }
    route_dispatch(w, [&]<int PER, typename SW>() {
        route_decode_t<PER, SW>(q, logits, x, static_cast<const SW*>(w.shared() ? w.shared_logit : nullptr), rt, gp,
                                rows, w);
    });
    switch (quant_code(w.gate_up)) {
        case QuantCode::Q8:
            experts_decode<QuantCode::Q8>(q, w, rt, x, gp, h, y, rows);
            break;
        case QuantCode::Q4:
            experts_decode<QuantCode::Q4>(q, w, rt, x, gp, h, y, rows);
            break;
        case QuantCode::Q4Sym:
            experts_decode<QuantCode::Q4Sym>(q, w, rt, x, gp, h, y, rows);
            break;
    }
    combine_decode(q, rt, y, out, rows, w.hidden, w.top_k, w.shared());
}

// ---- past kMoeBlockRows rows ----

// Each row's picks as expert ids and weights [rows, k + 1] (the shared expert E last, weighed by sigmoid of its gate
// logit: gate_part over the row's steps in order): a sub-group a row.
template <int PER, typename SW>
void route_rows_t(sycl::queue& q, const float* logits, const float* x, const SW* sgw, int32_t* idx, float* wts,
                  int64_t rows, const MoeBlockWeights& w) {
    const int64_t experts = w.experts, top_k = w.top_k, hidden = w.hidden;
    const int64_t picks = top_k + (sgw != nullptr ? 1 : 0);
    const int64_t wgs = ceil_div(rows, kTm);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(wgs) * kRouteItems, kRouteItems),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                          const sycl::sub_group sg = it.get_sub_group();
                          const int64_t r = static_cast<int64_t>(it.get_group(0)) * kTm + sg.get_group_linear_id();
                          if (r >= rows) return;  // uniform across the sub-group
                          const int lane = static_cast<int>(sg.get_local_linear_id());
                          RowPicks<PER> p;
                          p.route(sg, lane, logits + r * experts, experts, top_k);
                          if (lane < top_k) {
                              idx[r * picks + lane] = p.expert;
                              wts[r * picks + lane] = p.weight;
                          }
                          if (sgw != nullptr) {
                              float logit = 0.0f;
                              for (int64_t c0 = 0; c0 < hidden; c0 += kStep)
                                  logit += gate_part(sg, lane, x + r * hidden, sgw, c0);
                              if (lane == 0) {
                                  idx[r * picks + top_k] = static_cast<int32_t>(experts);
                                  wts[r * picks + top_k] = 1.0f / (1.0f + sycl::exp(-logit));
                              }
                          }
                      });
}

// out [rows, H]: each row's pairs' y (where the grouping put them) times their weights in pick order, the shared
// expert's last.
void combine_rows(sycl::queue& q, const float* y, const int32_t* place, const float* wts, float* out, int64_t rows,
                  int64_t hidden, int64_t picks) {
    const int64_t chunks = hidden / kCombineCols;
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(chunks)),
                         [=](sycl::item<2> it) {
                             const auto r = static_cast<int64_t>(it[0]);
                             const int64_t c = static_cast<int64_t>(it[1]) * kCombineCols;
                             using V = sycl::vec<float, kCombineCols>;
                             V acc(0.0f);
                             for (int64_t j = 0; j < picks; ++j) {
                                 const int64_t at = place[r * picks + j];
                                 acc += *reinterpret_cast<const V*>(y + at * hidden + c) * wts[r * picks + j];
                             }
                             *reinterpret_cast<V*>(out + r * hidden + c) = acc;
                         });
}

void moe_block_rows(sycl::queue& q, const float* x, const float* logits, const MoeBlockWeights& w, float* out,
                    int64_t rows, void* scratch, bool w4a8) {
    const RowsScratch at(w, rows, w4a8);
    char* base = static_cast<char*>(scratch);
    auto* idx = reinterpret_cast<int32_t*>(base);
    auto* wts = reinterpret_cast<float*>(base + at.weights);
    const int64_t picks = w.top_k + (w.shared() ? 1 : 0);
    route_dispatch(w, [&]<int PER, typename SW>() {
        route_rows_t<PER, SW>(q, logits, x, static_cast<const SW*>(w.shared() ? w.shared_logit : nullptr), idx, wts,
                              rows, w);
    });
    const MoeGemmOut g = moe_gemm(q, x, idx, w, rows, picks, base + at.gemm, w4a8);
    combine_rows(q, g.y, g.place, wts, out, rows, w.hidden, picks);
}

bool aligned(const void* p, uintptr_t to) {
    return reinterpret_cast<uintptr_t>(p) % to == 0;
}

// A weight of the block in the banks' format: q8 / q4 of one code kind and group, no AWQ scales, its codes and a step's
// scales and biases read as aligned vectors.
bool weight_fits(const QuantWeight& v, const QuantWeight& first) {
    return v.block == nullptr && v.codes != nullptr && v.input_scales == nullptr &&
           quant_code(v) == quant_code(first) && v.group == first.group && aligned(v.codes, 64) &&
           aligned(v.scales, 16) && aligned(v.biases, 16);
}

}  // namespace

bool moe_block_fits(const MoeBlockWeights& w, int64_t rows) {
    const QuantWeight& f = w.gate_up;
    if (f.group != 32 && f.group != 64 && f.group != 128) return false;
    if (!weight_fits(w.gate_up, f) || !weight_fits(w.down, f)) return false;
    if (w.shared() && (!weight_fits(w.shared_gate, f) || !weight_fits(w.shared_up, f) ||
                       !weight_fits(w.shared_down, f) || w.shared_logit == nullptr))
        return false;
    // decode: K a whole number of 256-column steps, the gathered x and h as 2D block surfaces; past it, the grouped
    // GEMMs' (expert_gemm_quant_fits) and a combine of 4 columns a work-item
    const bool shape = w.hidden % kStep == 0 && w.inter % kStep == 0 && w.hidden * 2 < (int64_t{1} << 24) &&
                       w.experts >= 1 && w.experts <= kMoeBlockMaxExperts && w.top_k >= 1 &&
                       w.top_k <= kMoeBlockMaxTopK && w.top_k <= w.experts;
    if (!shape || rows < 1) return false;
    if (rows <= kMoeBlockRows) return true;
    const int64_t pairs = rows * (w.top_k + (w.shared() ? 1 : 0));
    return expert_gemm_quant_fits(w.gate_up, pairs, w.experts + 1, 2 * w.inter, w.hidden) &&
           expert_gemm_quant_fits(w.down, pairs, w.experts + 1, w.hidden, w.inter);
}

size_t moe_block_scratch(const MoeBlockWeights& w, int64_t rows, bool w4a8) {
    return rows <= kMoeBlockRows ? DecodeScratch(w, rows).bytes : RowsScratch(w, rows, w4a8).bytes;
}

void moe_block(sycl::queue& q, const float* x, const float* logits, const MoeBlockWeights& w, float* out, int64_t rows,
               void* scratch, bool w4a8) {
    XS_CHECK(moe_block_fits(w, rows) && aligned(x, 16) && aligned(scratch, 64), "sycl moe_block: ", rows, " rows over ",
             w.experts, " experts of ", w.inter, " (hidden ", w.hidden, ", top ", w.top_k, ")");
    if (rows <= kMoeBlockRows) return moe_block_decode(q, x, logits, w, out, rows, scratch);
    moe_block_rows(q, x, logits, w, out, rows, scratch, w4a8);
}

}  // namespace xs::sycl_be

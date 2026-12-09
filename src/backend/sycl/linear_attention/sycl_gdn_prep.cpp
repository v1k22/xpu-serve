// Adapted from Xenithium src/kernels/linear_attention/gdn_rows.cpp (gdn_rows' conv / prep / gate launch, GrCp, and the
// window launch, GrWin) (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026 Niluthon, Apache
// License 2.0 (third_party/xenithium/LICENSE). Changes: SIMT in place of ESIMD, a 16-lane sub-group per (16 rows, Dk
// channels; fewer rows in a short step) with each lane's channels as runs of 4 (a sub-group's stores contiguous), the
// q, k and v groups alike; Dk of 32, 64 or 128 (theirs 128); f32 throughout (theirs rounds the conv's inputs and
// outputs to bf16); our f32 window [kernel - 1, C] read from one state buffer and written to the other in the same
// launch (theirs: a second launch over one buffer); the pending rows of the previous step from our slot's log (GdnLog)
// in place of their parity buffers, and the step's input rows kept for the next step by the lanes that read them; v
// written in place in the conv's rows beside q and k (no slices); the gates left to the recurrence (gated_delta_rows
// forms them); the segments of a step of several sequences.
//
// gdn_conv_prep: a Gated DeltaNet layer's causal conv with its SiLU, and the l2 norms of q and k (q times its scale),
// in one launch over the conv's rows (graph.h CausalConv, Silu, and GatedDelta's norms). One sub-group per (block of
// 16 rows (fewer in a short step), group of Dk channels: a q head, a k head, or Dk channels of v); its lanes slide the
// conv over the block's rows with the taps and the window in registers, so each input row is read once a block; a q
// or k group's norm is a sum over the sub-group.

#include <cmath>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"

namespace xs::sycl_be {

namespace {

// Rows a sub-group: 16 over a long step (theirs: kCvRows), fewer over a short one, whose few rows would leave the
// device idle (8 rows in blocks of 16: 13.7 us a Qwen4 layer on the B60, the conv, slices and gates before it 11.3).
constexpr int64_t row_block(int64_t tokens) {
    return tokens <= 8 ? 1 : tokens <= 64 ? 4 : 16;
}
constexpr int kTaps = 4;      // gdn_fused_fits
constexpr int kGroupsWg = 4;  // sub-groups a work-group

// One launch's rows (or one segment's): x [tokens, C] after `pending` rows of log [pending, C], over the window in
// [kTaps - 1, C]; y [tokens, C]; the window after `commit` rows to out; the step's x rows kept in keep.
struct PrepRows {
    const float* x = nullptr;
    float* y = nullptr;
    const float* in = nullptr;
    float* out = nullptr;
    const float* log = nullptr;
    float* keep = nullptr;
    int64_t tokens = 0, pending = 0, commit = 0;
};

// PER channels a lane: runs of R = 4 (2 at Dk 32), 16 R apart (PER / R runs), so a sub-group's loads and stores of a
// run are 16 R contiguous floats.
template <int PER>
struct GdnConvPrep {
    static constexpr int kRun = PER < 4 ? PER : 4;
    static constexpr int kRuns = PER / kRun;
    static constexpr int kWidth = PER * kSubGroup;  // channels a group: Dk
    using V4 = sycl::vec<float, kRun>;
    PrepRows rows;
    const float* w;                                                 // [C, kTaps]
    int64_t channels, norm_groups, groups, blocks, rows_per_block;  // norm_groups: the q and k heads, 2 Hk
    int64_t k_groups_from;                                          // the first k group (Hk)
    float q_scale, eps;
    const StateSegment* segs = nullptr;  // a launch over segments: count * blocks * groups sub-groups
    int64_t count = 1;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<kSubGroup>}; }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t id = static_cast<int64_t>(it.get_global_id(0)) / kSubGroup;
        const int64_t per_seg = blocks * groups;
        int64_t local = id;
        PrepRows r = rows;
        if (id >= count * per_seg) return;
        if (segs != nullptr) {
            const StateSegment& s = segs[id / per_seg];
            local = id % per_seg;
            r = {rows.x + s.first * channels,
                 rows.y + s.first * channels,
                 s.in,
                 s.out,
                 s.log[0],
                 s.keep[0],
                 s.tokens,
                 s.pending,
                 s.hold ? s.pending : s.pending + s.tokens};
        }
        const int64_t group = local % groups;
        const int64_t t0 = local / groups * rows_per_block;
        if (t0 >= r.tokens) return;
        const int64_t t1 = sycl::min(t0 + rows_per_block, r.tokens);
        const int64_t c0 = group * kWidth;
        // channel of element i: run i / R at c0 + 16 R run + R lane
        const auto chan = [&](int run) { return c0 + run * kRun * kSubGroup + lane * kRun; };
        // the conv's input sequence: the window, the pending rows, the step's rows
        const auto load = [&](int64_t j, float* e) {
            const float* src = j < kTaps - 1               ? r.in + j * channels
                               : j < kTaps - 1 + r.pending ? r.log + (j - (kTaps - 1)) * channels
                                                           : r.x + (j - (kTaps - 1) - r.pending) * channels;
#pragma unroll
            for (int u = 0; u < kRuns; ++u) {
                const V4 v = *reinterpret_cast<const V4*>(src + chan(u));
#pragma unroll
                for (int k = 0; k < kRun; ++k)
                    e[u * kRun + k] = v[k];
            }
        };
        const auto store = [](float* dst, const float* v, float scale) {
            V4 o;
#pragma unroll
            for (int k = 0; k < kRun; ++k)
                o[k] = v[k] * scale;
            *reinterpret_cast<V4*>(dst) = o;
        };
        float taps[kTaps][PER];
#pragma unroll
        for (int u = 0; u < kRuns; ++u) {
#pragma unroll
            for (int k = 0; k < kRun; ++k) {
                const sycl::vec<float, kTaps> tv =
                    *reinterpret_cast<const sycl::vec<float, kTaps>*>(w + (chan(u) + k) * kTaps);
#pragma unroll
                for (int j = 0; j < kTaps; ++j)
                    taps[j][u * kRun + k] = tv[j];
            }
        }
        // the window of output row t0: inputs pending + t0 .. + kTaps - 2
        float e[kTaps][PER];
#pragma unroll
        for (int j = 0; j < kTaps - 1; ++j)
            load(r.pending + t0 + j, e[j]);
        const bool normed = group < norm_groups;
        const float scale = group < k_groups_from ? q_scale : 1.0f;
        for (int64_t t = t0; t < t1; ++t) {
            load(r.pending + t + kTaps - 1, e[kTaps - 1]);  // x row t
            if (r.keep != nullptr) {
#pragma unroll
                for (int u = 0; u < kRuns; ++u)
                    store(r.keep + t * channels + chan(u), e[kTaps - 1] + u * kRun, 1.0f);
            }
            float c[PER];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < PER; ++i) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < kTaps; ++j)
                    acc += taps[j][i] * e[j][i];
                c[i] = apply_unary<UnaryOp::Silu>(acc, 0.0f, 0.0f);
                sum += c[i] * c[i];
            }
            float inv = scale;
            if (normed && eps > 0.0f)
                inv = scale / sycl::sqrt(sycl::reduce_over_group(sg, sum, sycl::plus<float>()) + eps);
#pragma unroll
            for (int u = 0; u < kRuns; ++u)
                store(r.y + t * channels + chan(u), c + u * kRun, normed ? inv : 1.0f);
#pragma unroll
            for (int j = 0; j < kTaps - 1; ++j) {
#pragma unroll
                for (int i = 0; i < PER; ++i)
                    e[j][i] = e[j + 1][i];
            }
        }
        if (t0 == 0) {  // the window after `commit` rows: inputs commit .. commit + kTaps - 2
            float row[PER];
            for (int j = 0; j < kTaps - 1; ++j) {
                load(r.commit + j, row);
#pragma unroll
                for (int u = 0; u < kRuns; ++u)
                    store(r.out + j * channels + chan(u), row + u * kRun, 1.0f);
            }
        }
    }
};

template <int PER>
void launch_prep(sycl::queue& q, const GdnShape& s, const PrepRows& rows, const float* w, const StateSegment* segs,
                 int64_t count, int64_t max_tokens, float q_scale, float eps) {
    const int64_t channels = s.channels();
    const int64_t groups = channels / (PER * kSubGroup);
    const int64_t rb = row_block(max_tokens);
    const int64_t blocks = ceil_div(max_tokens, rb);
    const int64_t sgs = count * blocks * groups;
    const auto items = static_cast<size_t>(ceil_div(sgs, kGroupsWg) * kGroupsWg * kSubGroup);
    syclex::nd_launch(
        q, sycl::nd_range<1>(items, kGroupsWg * kSubGroup),
        GdnConvPrep<PER>{rows, w, channels, 2 * s.k_heads, groups, blocks, rb, s.k_heads, q_scale, eps, segs, count});
}

}  // namespace

void gdn_conv_prep(sycl::queue& q, const GdnShape& s, const float* x, const float* w, const float* state_in,
                   float* state_out, float* y, int64_t tokens, float q_scale, float eps, const GdnLog& log) {
    const PrepRows rows{x,         y,           state_in,
                        state_out, log.log[0],  log.keep[0],
                        tokens,    log.pending, log.hold ? log.pending : log.pending + tokens};
    switch (s.dk) {
        case 32:
            return launch_prep<2>(q, s, rows, w, nullptr, 1, tokens, q_scale, eps);
        case 64:
            return launch_prep<4>(q, s, rows, w, nullptr, 1, tokens, q_scale, eps);
        default:
            return launch_prep<8>(q, s, rows, w, nullptr, 1, tokens, q_scale, eps);
    }
}

void gdn_conv_prep_segments(sycl::queue& q, const GdnShape& s, const float* x, const float* w, const StateSegment* segs,
                            int64_t count, int64_t max_tokens, float* y, float q_scale, float eps) {
    const PrepRows rows{x, y};
    switch (s.dk) {
        case 32:
            return launch_prep<2>(q, s, rows, w, segs, count, max_tokens, q_scale, eps);
        case 64:
            return launch_prep<4>(q, s, rows, w, segs, count, max_tokens, q_scale, eps);
        default:
            return launch_prep<8>(q, s, rows, w, segs, count, max_tokens, q_scale, eps);
    }
}

}  // namespace xs::sycl_be

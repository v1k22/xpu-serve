// The gated delta rule (graph.h GatedDelta), by shape: a lane per state column with every row in registers (any
// number of tokens, and the segments of a step of several sequences), a few tokens with the rows split between
// sub-groups, or a work-group per value head. The lanes kernel also runs the fused Gated DeltaNet path
// (gated_delta_rows): q, k and v read from gdn_conv_prep's rows, already normed, the gates formed from the raw
// projections, and a speculative step's rows kept for the next step to run first (GdnLog; the pending log of
// Xenithium's GDN decode core, https://github.com/Niluthon/Xenithium, gdn.hpp: the idea, not its code).

#include "backend/sycl/linear_attention/sycl_linear_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"

namespace xs::sycl_be {

namespace {

// Sum over the `P` adjacent lanes of a sub-group that share one column.
template <int P>
inline float reduce_lanes(sycl::sub_group sg, float v) {
    for (int m = 1; m < P; m <<= 1)
        v += sycl::permute_group_by_xor(sg, v, m);
    return v;
}

// Gated delta rule. One work-group per v head; P lanes per state column, each holding kDeltaRows rows of it in
// registers, so a sub-group covers 16 / P columns and the work-group all Dv columns (Dv * P threads). Tokens go in
// blocks of one per sub-group: the block's q and k (l2-normed, q scaled), v, exp(g) and beta are staged in local
// memory in parallel, then every column steps through the block in order.
constexpr int kDeltaRows = 32;

// The same for a few tokens (decode): one work-group per (v head, 16 columns of its state), each of its eight
// sub-groups holding RS = dk / 8 rows of those columns in registers, a lane per column. The state then streams in
// whole rows and the device fills at one token; the two sums over the rows (k . S, q . S) go through local memory,
// and every sub-group finds the q and k norms itself.
constexpr int kDeltaColsSgs = 8;
constexpr int64_t kDeltaColsMaxTokens = 8;

template <int RS>
void gated_delta_cols_t(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                        const float* beta, const float* state_in, float* state_out, float* out, int64_t tokens,
                        int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv, float eps) {
    const int64_t group = v_heads / k_heads;
    const int64_t col_blocks = dv / kSubGroup;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_parts(sycl::range<1>(kDeltaColsSgs * kSubGroup), h);
        sycl::local_accessor<float, 1> o_parts(sycl::range<1>(kDeltaColsSgs * kSubGroup), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(v_heads * col_blocks * kDeltaColsSgs * kSubGroup),
                                               kDeltaColsSgs * kSubGroup),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t hv = static_cast<int64_t>(it.get_group(0)) / col_blocks;
            const int64_t col = (static_cast<int64_t>(it.get_group(0)) % col_blocks) * kSubGroup + lane;
            const int64_t kh = hv / group;
            const int64_t row0 = static_cast<int64_t>(sgid) * RS;
            float s[RS];
            const float* s_in = state_in + hv * dk * dv;
            for (int r = 0; r < RS; ++r)
                s[r] = s_in[(row0 + r) * dv + col];
            for (int64_t t = 0; t < tokens; ++t) {
                const float* qt = qp + (t * k_heads + kh) * dk;
                const float* kt = kp + (t * k_heads + kh) * dk;
                float q_norm = q_scale;
                float k_norm = 1.0f;
                if (eps > 0.0f) {
                    float sq = 0.0f;
                    float sk = 0.0f;
                    for (int64_t d = lane; d < dk; d += kSubGroup) {
                        sq += qt[d] * qt[d];
                        sk += kt[d] * kt[d];
                    }
                    q_norm = q_scale / sycl::sqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()) + eps);
                    k_norm = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, sk, sycl::plus<float>()) + eps);
                }
                const float decay = sycl::exp(g[t * v_heads + hv]);
                float kr[RS];
                float kv = 0.0f;
                for (int r = 0; r < RS; ++r) {
                    kr[r] = kt[row0 + r] * k_norm;
                    s[r] *= decay;
                    kv += s[r] * kr[r];
                }
                kv_parts[sgid * kSubGroup + lane] = kv;
                sycl::group_barrier(it.get_group());
                kv = 0.0f;
                for (int j = 0; j < kDeltaColsSgs; ++j)
                    kv += kv_parts[j * kSubGroup + lane];
                const float delta = beta[t * v_heads + hv] * (vp[(t * v_heads + hv) * dv + col] - kv);
                float o = 0.0f;
                for (int r = 0; r < RS; ++r) {
                    s[r] += kr[r] * delta;
                    o += s[r] * (qt[row0 + r] * q_norm);
                }
                o_parts[sgid * kSubGroup + lane] = o;
                sycl::group_barrier(it.get_group());  // also: every kv_parts read is done before the next token writes
                if (sgid == 0) {
                    o = 0.0f;
                    for (int j = 0; j < kDeltaColsSgs; ++j)
                        o += o_parts[j * kSubGroup + lane];
                    out[(t * v_heads + hv) * dv + col] = o;
                }
            }
            float* s_out = state_out + hv * dk * dv;
            for (int r = 0; r < RS; ++r)
                s_out[(row0 + r) * dv + col] = s[r];
        });
    });
}

// Where the rows of a lanes launch come from: q, k, v and the gates (the log decay g and beta, or with
// LanesGates::dt_bias set the raw a and b they are formed from) at their row strides, in floats.
struct LanesRows {
    const float *q = nullptr, *k = nullptr, *v = nullptr, *ga = nullptr, *gb = nullptr;
    int64_t ld_q = 0, ld_k = 0, ld_v = 0, ld_g = 0;
    // the same rows `first` rows on
    LanesRows at(int64_t first) const {
        return {q != nullptr ? q + first * ld_q : nullptr, k + first * ld_k, v + first * ld_v, ga + first * ld_g,
                gb + first * ld_g, ld_q, ld_k, ld_v, ld_g};
    }
};
// Where a launch keeps the rows of its step for a later replay (GdnLog::keep): k and v at their offsets in rows of
// `ld` (the layout of gdn_conv_prep's output), a and b in rows of v_heads. Null: nothing kept.
struct LanesKeep {
    float *kv = nullptr, *a = nullptr, *b = nullptr;
    int64_t ld = 0, k_at = 0, v_at = 0;
};
struct LanesGates {
    const float* dt_bias = nullptr;  // null: ga and gb are g and beta
    const float* neg_a = nullptr;
};

// The same for many tokens (prefill): one sub-group per (v head, 16 state columns), a lane per column holding all DK
// rows of it in registers (256 per thread), so the sums over rows (k . S, q . S) stay within the lane and the tokens
// step without a barrier. Each lane loads a DK / 16 slice of the token's q and k (one coalesced load, and the norms'
// partial sums) and the rows reach every lane by sub-group broadcasts. (One work-group per v head, the rows split
// between lanes and staged per token, kept 48 work-groups on the GPU's 160 cores: 99 ms of a 512-token Qwen3.8
// prefill; uniform loads of q and k per row cost more still.)
// The fused path (gated_delta_rows): q and k come normed (`prepared`), the gates raw; `pending` rows of a log run
// first, without outputs; the state goes out after every row, or with `hold` after the pending ones, and the step's
// rows may be kept (LanesKeep) by the lanes that read them.
template <int DK, bool kFused = false>
struct GatedDeltaLanes {
    static constexpr int kSlice = DK / kSubGroup;  // q and k values per lane
    LanesRows rows;
    LanesRows logged;  // the pending rows (no q)
    LanesGates gates;
    LanesKeep keep;
    const float* state_in;
    float* state_out;
    float* out;
    int64_t tokens, pending, k_heads, v_heads, dv;
    float eps, q_scale;
    // kFused: the fused path's launch (q and k normed, raw gates, a log, keep, hold); the graph op's launch compiles
    // without them (they cost it 4 % on the B60)
    static constexpr bool prepared = kFused;
    bool hold = false;  // the state after the pending rows alone goes out (GdnLog::hold)
    bool tiled = false;  // v, a and b in a tiled checkpoint's head order (GdnShape::tiled)
    // Not null: a launch over segments (gated_delta_segments, gated_delta_rows_segments), a group of
    // v_heads * dv / 16 work-groups each; the fields above are then the first row's, and each segment's state, rows,
    // log and keep its own.
    const StateSegment* segs = nullptr;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t blocks = dv / kSubGroup;
        int64_t group = static_cast<int64_t>(it.get_group(0));
        // The rows and state this work-group reads: the launch's, or its segment's.
        LanesRows now = rows;
        const float* in = state_in;
        float* state = state_out;
        float* o_rows = out;
        int64_t count = tokens, past = pending;
        bool wait = hold;
        const StateSegment* seg = nullptr;
        if (segs != nullptr) {
            seg = &segs[group / (v_heads * blocks)];
            group %= v_heads * blocks;
            now = rows.at(seg->first);
            in = seg->in;
            state = seg->out;
            o_rows = out + seg->first * v_heads * dv;
            count = seg->tokens;
            if (prepared) {  // the fused path's log and keep (the graph op's keep[] is keep_segment_inputs')
                past = seg->pending;
                wait = seg->hold;
            }
        }
        const int64_t hv = group / blocks;
        const int64_t col = (group % blocks) * kSubGroup + lane;
        const int64_t kh = hv / (v_heads / k_heads);
        // the head v, a, b and the gates' leaves are read at: hv, or a tiled checkpoint's (GdnShape::tiled)
        const int64_t hs = kFused && tiled ? (hv % (v_heads / k_heads)) * k_heads + kh : hv;
        constexpr int kAcc = 4;  // partial sums: the chains over rows run in parallel
        // every loop over rows unrolled: s stays in registers (a loop indexes it in scratch memory). The state's stores
        // stay out of the loops over rows: 128 stores inside one, even untaken, cost the B60 2.5 times the kernel's
        // time.
        float s[DK];
        const float* s_in = in + hv * DK * dv;
        #pragma unroll
        for (int i = 0; i < DK; ++i) s[i] = s_in[i * dv + col];
        if (kFused && past > 0) {
            // The pending rows of a log (the fused path), the state alone: their k and v in rows of keep.ld (the layout
            // of gdn_conv_prep's rows), a and b in rows of v_heads.
            const float* lk = seg != nullptr ? seg->log[0] + keep.k_at : logged.k;
            const float* lv = seg != nullptr ? seg->log[0] + keep.v_at : logged.v;
            const float* la = seg != nullptr ? seg->log[1] : logged.ga;
            const float* lb = seg != nullptr ? seg->log[2] : logged.gb;
            for (int64_t t = 0; t < past; ++t) {
                const sycl::vec<float, kSlice> kl =
                    *reinterpret_cast<const sycl::vec<float, kSlice>*>(lk + t * keep.ld + kh * DK + lane * kSlice);
                const float v = lv[t * keep.ld + hs * dv + col];
                const float log_decay =
                    apply_unary<UnaryOp::Softplus>(la[t * v_heads + hs] + gates.dt_bias[hs], 0.0f, 0.0f) *
                    gates.neg_a[hs];
                const float beta = apply_unary<UnaryOp::Sigmoid>(lb[t * v_heads + hs], 0.0f, 0.0f);
                const float decay = sycl::exp(log_decay);
                float kv[kAcc] = {};
                #pragma unroll
                for (int i = 0; i < DK; ++i) {
                    s[i] *= decay;
                    kv[i % kAcc] += s[i] * sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice);
                }
                const float delta = beta * (v - ((kv[0] + kv[1]) + (kv[2] + kv[3])));
                #pragma unroll
                for (int i = 0; i < DK; ++i) s[i] += sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice) * delta;
            }
        }
        float* s_out = state + hv * DK * dv;
        if (kFused && wait) {  // the step's rows wait for the next step: the state after the pending rows
            #pragma unroll
            for (int i = 0; i < DK; ++i) s_out[i * dv + col] = s[i];
        }
        // The step's rows, kept for a replay where asked (one sub-group a key head keeps k, one a value head a and b).
        float* kept_kv = !kFused ? nullptr : seg != nullptr ? seg->keep[0] : keep.kv;
        float* kept_a = !kFused ? nullptr : seg != nullptr ? seg->keep[1] : keep.a;
        float* kept_b = !kFused ? nullptr : seg != nullptr ? seg->keep[2] : keep.b;
        const bool keeps_k = kept_kv != nullptr && hv % (v_heads / k_heads) == 0 && group % blocks == 0;
        const bool keeps_gates = kept_a != nullptr && group % blocks == 0;
        // the fused path's gates, formed for 16 rows at a time, a lane a row (each lane forming every row's cost the
        // B60 a fifth of the kernel's time)
        float decay_rows = 0.0f, beta_rows = 0.0f;
        for (int64_t t = 0; t < count; ++t) {
            if (kFused && t % kSubGroup == 0) {
                const int64_t r = t + lane;
                const float ga = r < count ? now.ga[r * now.ld_g + hs] : 0.0f;
                const float gb = r < count ? now.gb[r * now.ld_g + hs] : 0.0f;
                decay_rows = sycl::exp(apply_unary<UnaryOp::Softplus>(ga + gates.dt_bias[hs], 0.0f, 0.0f) *
                                       gates.neg_a[hs]);
                beta_rows = apply_unary<UnaryOp::Sigmoid>(gb, 0.0f, 0.0f);
                if (keeps_gates && r < count) {
                    kept_a[r * v_heads + hs] = ga;
                    kept_b[r * v_heads + hs] = gb;
                }
            }
            const sycl::vec<float, kSlice> kl =
                *reinterpret_cast<const sycl::vec<float, kSlice>*>(now.k + t * now.ld_k + kh * DK + lane * kSlice);
            const sycl::vec<float, kSlice> ql =
                *reinterpret_cast<const sycl::vec<float, kSlice>*>(now.q + t * now.ld_q + kh * DK + lane * kSlice);
            const float v = now.v[t * now.ld_v + hs * dv + col];
            float q_norm = prepared ? 1.0f : q_scale;
            float k_norm = 1.0f;
            if (!prepared && eps > 0.0f) {
                float sq = 0.0f;
                float sk = 0.0f;
                #pragma unroll
                for (int i = 0; i < kSlice; ++i) {
                    sq += ql[i] * ql[i];
                    sk += kl[i] * kl[i];
                }
                q_norm = q_scale / sycl::sqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()) + eps);
                k_norm = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, sk, sycl::plus<float>()) + eps);
            }
            // the gates: g and beta, or formed as the graph's ops form them (Add, Softplus, Mul; Sigmoid)
            float decay, beta;
            if (kFused) {
                decay = sycl::group_broadcast(sg, decay_rows, static_cast<int>(t % kSubGroup));
                beta = sycl::group_broadcast(sg, beta_rows, static_cast<int>(t % kSubGroup));
            } else {
                decay = sycl::exp(now.ga[t * now.ld_g + hv]);
                beta = now.gb[t * now.ld_g + hv];
            }
            if (keeps_k) {
                *reinterpret_cast<sycl::vec<float, kSlice>*>(kept_kv + t * keep.ld + keep.k_at + kh * DK +
                                                             lane * kSlice) = kl;
            }
            if (kept_kv != nullptr) kept_kv[t * keep.ld + keep.v_at + hs * dv + col] = v;
            // row i of q and k lives in lane i / kSlice (broadcast where used: a register each, not 2 x DK more)
            float kv[kAcc] = {};
            #pragma unroll
            for (int i = 0; i < DK; ++i) {
                s[i] *= decay;
                kv[i % kAcc] += s[i] * sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice);
            }
            const float kv_sum = (kv[0] + kv[1]) + (kv[2] + kv[3]);
            const float delta = beta * (v - kv_sum * k_norm) * k_norm;
            float o[kAcc] = {};
            #pragma unroll
            for (int i = 0; i < DK; ++i) {
                s[i] += sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice) * delta;
                o[i % kAcc] += s[i] * sycl::group_broadcast(sg, ql[i % kSlice], i / kSlice);
            }
            o_rows[(t * v_heads + hv) * dv + col] = ((o[0] + o[1]) + (o[2] + o[3])) * q_norm;
        }
        if (!kFused || !wait) {
            #pragma unroll
            for (int i = 0; i < DK; ++i) s_out[i * dv + col] = s[i];
        }
    }
};

// The graph op's rows: q, k [T, Hk, DK], v [T, Hv, Dv], g and beta [T, Hv].
LanesRows op_rows(const float* qp, const float* kp, const float* vp, const float* g, const float* beta,
                  int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv) {
    return {qp, kp, vp, g, beta, k_heads * dk, k_heads * dk, v_heads * dv, v_heads};
}

template <int DK>
void gated_delta_lanes_t(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                         const float* beta, const float* state_in, float* state_out, float* out, int64_t tokens,
                         int64_t k_heads, int64_t v_heads, int64_t dv, float eps, const StateSegment* segs = nullptr,
                         int64_t count = 1) {
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(DK));
    const auto sgs = static_cast<size_t>(count * v_heads * (dv / kSubGroup));
    GatedDeltaLanes<DK> k{op_rows(qp, kp, vp, g, beta, k_heads, v_heads, DK, dv),
                          {},
                          {},
                          {},
                          state_in,
                          state_out,
                          out,
                          tokens,
                          0,
                          k_heads,
                          v_heads,
                          dv,
                          eps,
                          q_scale};
    k.segs = segs;
    syclex::nd_launch(q, sycl::nd_range<1>(sgs * kSubGroup, kSubGroup), k);
}

template <int P>
void gated_delta_t(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                   const float* beta, const float* state_in, float* state_out, float* out, int64_t tokens,
                   int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv, float eps) {
    constexpr int kCols = kSubGroup / P;
    const int64_t group = v_heads / k_heads;
    const int64_t wg_size = dv * P;
    const int64_t block = wg_size / kSubGroup;  // tokens staged at a time: one per sub-group
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(static_cast<size_t>(block * dk)), h);
        sycl::local_accessor<float, 1> ks(sycl::range<1>(static_cast<size_t>(block * dk)), h);
        sycl::local_accessor<float, 1> vs(sycl::range<1>(static_cast<size_t>(block * dv)), h);
        sycl::local_accessor<float, 1> gb(sycl::range<1>(static_cast<size_t>(2 * block)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(v_heads * wg_size), static_cast<size_t>(wg_size)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sgid = sg.get_group_linear_id();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t hv = static_cast<int64_t>(it.get_group(0));
            const int64_t kh = hv / group;
            const int64_t col = sgid * kCols + lane / P;
            const int part = lane % P;
            const int64_t row0 = static_cast<int64_t>(part) * kDeltaRows;

            float s[kDeltaRows];
            const float* s_in = state_in + hv * dk * dv;
            for (int r = 0; r < kDeltaRows; ++r)
                s[r] = s_in[(row0 + r) * dv + col];

            for (int64_t t0 = 0; t0 < tokens; t0 += block) {
                const int64_t count = std::min<int64_t>(block, tokens - t0);
                if (sgid < count) {  // sub-group sgid stages token t0 + sgid
                    const int64_t t = t0 + sgid;
                    const float* qt = qp + (t * k_heads + kh) * dk;
                    const float* kt = kp + (t * k_heads + kh) * dk;
                    float sq = 0.0f;
                    float sk = 0.0f;
                    for (int64_t d = lane; d < dk; d += kSubGroup) {
                        sq += qt[d] * qt[d];
                        sk += kt[d] * kt[d];
                    }
                    float q_norm = q_scale;
                    float k_norm = 1.0f;
                    if (eps > 0.0f) {
                        q_norm = q_scale / sycl::sqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()) + eps);
                        k_norm = 1.0f / sycl::sqrt(sycl::reduce_over_group(sg, sk, sycl::plus<float>()) + eps);
                    }
                    for (int64_t d = lane; d < dk; d += kSubGroup) {
                        qs[sgid * dk + d] = qt[d] * q_norm;
                        ks[sgid * dk + d] = kt[d] * k_norm;
                    }
                    const float* vt = vp + (t * v_heads + hv) * dv;
                    for (int64_t d = lane; d < dv; d += kSubGroup)
                        vs[sgid * dv + d] = vt[d];
                    if (lane == 0) {
                        gb[2 * sgid] = sycl::exp(g[t * v_heads + hv]);
                        gb[2 * sgid + 1] = beta[t * v_heads + hv];
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int64_t j = 0; j < count; ++j) {
                    const int64_t kq = j * dk + row0;
                    const float decay = gb[2 * j];
                    float kv = 0.0f;
                    for (int r = 0; r < kDeltaRows; ++r) {
                        s[r] *= decay;
                        kv += s[r] * ks[kq + r];
                    }
                    kv = reduce_lanes<P>(sg, kv);
                    const float delta = gb[2 * j + 1] * (vs[j * dv + col] - kv);
                    float o = 0.0f;
                    for (int r = 0; r < kDeltaRows; ++r) {
                        s[r] += ks[kq + r] * delta;
                        o += s[r] * qs[kq + r];
                    }
                    o = reduce_lanes<P>(sg, o);
                    if (part == 0) out[((t0 + j) * v_heads + hv) * dv + col] = o;
                }
                sycl::group_barrier(it.get_group());
            }
            float* s_out = state_out + hv * dk * dv;
            for (int r = 0; r < kDeltaRows; ++r)
                s_out[(row0 + r) * dv + col] = s[r];
        });
    });
}

}  // namespace

void gated_delta(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g, const float* beta,
                 const float* state_in, float* state_out, float* out, int64_t tokens, int64_t k_heads,
                 int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps) {
    // a lane per state column with every row in registers where they fit (any number of tokens); else a few tokens
    // with the rows split between sub-groups, or a work-group per head
    if (dv % kSubGroup == 0 && (dk == 64 || dk == 128)) {
        return dk == 64 ? gated_delta_lanes_t<64>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads,
                                                  v_heads, dv, qk_l2norm_eps)
                        : gated_delta_lanes_t<128>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads,
                                                   v_heads, dv, qk_l2norm_eps);
    }
    if (tokens <= kDeltaColsMaxTokens && dv % kSubGroup == 0 && dk % kDeltaColsSgs == 0) {
        switch (dk / kDeltaColsSgs) {
            case 8:
                return gated_delta_cols_t<8>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads,
                                             dk, dv, qk_l2norm_eps);
            case 16:
                return gated_delta_cols_t<16>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads,
                                              v_heads, dk, dv, qk_l2norm_eps);
            case 32:
                return gated_delta_cols_t<32>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads,
                                              v_heads, dk, dv, qk_l2norm_eps);
            default: break;
        }
    }
    switch (dk / kDeltaRows) {
        case 1:
            return gated_delta_t<1>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dk, dv,
                                    qk_l2norm_eps);
        case 2:
            return gated_delta_t<2>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dk, dv,
                                    qk_l2norm_eps);
        case 4:
            return gated_delta_t<4>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dk, dv,
                                    qk_l2norm_eps);
        case 8:
            return gated_delta_t<8>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dk, dv,
                                    qk_l2norm_eps);
        default:
            return gated_delta_t<16>(q, qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dk, dv,
                                     qk_l2norm_eps);
    }
}

bool gated_delta_segments(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                          const float* beta, const StateSegment* segs, int64_t count, int64_t max_tokens, float* out,
                          int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps) {
    if (dv % kSubGroup != 0 || (dk != 64 && dk != 128)) return false;
    if (dk == 64) {
        gated_delta_lanes_t<64>(q, qp, kp, vp, g, beta, nullptr, nullptr, out, max_tokens, k_heads, v_heads, dv,
                                qk_l2norm_eps, segs, count);
    } else {
        gated_delta_lanes_t<128>(q, qp, kp, vp, g, beta, nullptr, nullptr, out, max_tokens, k_heads, v_heads, dv,
                                 qk_l2norm_eps, segs, count);
    }
    return true;
}

bool gdn_fused_fits(const GdnShape& s) {
    return (s.dk == 32 || s.dk == 64 || s.dk == 128) && s.dv == s.dk && s.kernel == 4 && s.k_heads > 0 &&
           s.v_heads % s.k_heads == 0;
}

namespace {

// The lanes kernel over gdn_conv_prep's rows (y: q | k | v in rows of C) with the gates formed from a and b.
template <int DK>
GatedDeltaLanes<DK, true> fused_lanes(const GdnShape& s, const float* y, const GdnGates& gates, const float* state_in,
                                      float* state_out, float* out, int64_t tokens, const GdnLog& log) {
    const int64_t c = s.channels(), kw = s.k_heads * s.dk;
    GatedDeltaLanes<DK, true> k{LanesRows{y, y + kw, y + 2 * kw, gates.a, gates.b, c, c, c, gates.ld},
                          LanesRows{nullptr, log.log[0] != nullptr ? log.log[0] + kw : nullptr,
                                    log.log[0] != nullptr ? log.log[0] + 2 * kw : nullptr, log.log[1], log.log[2], 0, c,
                                    c, s.v_heads},
                          LanesGates{gates.dt_bias, gates.neg_a},
                          LanesKeep{log.keep[0], log.keep[1], log.keep[2], c, kw, 2 * kw},
                          state_in,
                          state_out,
                          out,
                          tokens,
                          log.pending,
                          s.k_heads,
                          s.v_heads,
                          s.dv,
                          0.0f,
                          1.0f};
    k.hold = log.hold;
    k.tiled = s.tiled;
    return k;
}

}  // namespace

void gated_delta_rows(sycl::queue& q, const GdnShape& s, const float* y, const GdnGates& gates, const float* state_in,
                      float* state_out, float* out, int64_t tokens, const GdnLog& log) {
    const auto sgs = static_cast<size_t>(s.v_heads * (s.dv / kSubGroup));
    const sycl::nd_range<1> range(sgs * kSubGroup, kSubGroup);
    const auto launch = [&](auto k) { syclex::nd_launch(q, range, k); };
    switch (s.dk) {
        case 32: return launch(fused_lanes<32>(s, y, gates, state_in, state_out, out, tokens, log));
        case 64: return launch(fused_lanes<64>(s, y, gates, state_in, state_out, out, tokens, log));
        default: return launch(fused_lanes<128>(s, y, gates, state_in, state_out, out, tokens, log));
    }
}

void gated_delta_rows_segments(sycl::queue& q, const GdnShape& s, const float* y, const GdnGates& gates,
                               const StateSegment* segs, int64_t count, int64_t max_tokens, float* out) {
    const auto sgs = static_cast<size_t>(count * s.v_heads * (s.dv / kSubGroup));
    const sycl::nd_range<1> range(sgs * kSubGroup, kSubGroup);
    const auto launch = [&](auto k) {
        k.segs = segs;
        syclex::nd_launch(q, range, k);
    };
    switch (s.dk) {
        case 32: return launch(fused_lanes<32>(s, y, gates, nullptr, nullptr, out, max_tokens, {}));
        case 64: return launch(fused_lanes<64>(s, y, gates, nullptr, nullptr, out, max_tokens, {}));
        default: return launch(fused_lanes<128>(s, y, gates, nullptr, nullptr, out, max_tokens, {}));
    }
}

}  // namespace xs::sycl_be

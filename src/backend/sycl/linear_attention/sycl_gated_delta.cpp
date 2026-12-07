// The gated delta rule (graph.h GatedDelta), by shape: a lane per state column with every row in registers (any
// number of tokens, and the segments of a step of several sequences), a few tokens with the rows split between
// sub-groups, or a work-group per value head.

#include "backend/sycl/linear_attention/sycl_linear_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"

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

// The same for many tokens (prefill): one sub-group per (v head, 16 state columns), a lane per column holding all DK
// rows of it in registers (256 per thread), so the sums over rows (k . S, q . S) stay within the lane and the tokens
// step without a barrier. Each lane loads a DK / 16 slice of the token's q and k (one coalesced load, and the norms'
// partial sums) and the rows reach every lane by sub-group broadcasts. (One work-group per v head, the rows split
// between lanes and staged per token, kept 48 work-groups on the GPU's 160 cores: 99 ms of a 512-token Qwen3.8
// prefill; uniform loads of q and k per row cost more still.)
template <int DK>
struct GatedDeltaLanes {
    static constexpr int kSlice = DK / kSubGroup;  // q and k values per lane
    const float* qp;
    const float* kp;
    const float* vp;
    const float* g;
    const float* beta;
    const float* state_in;
    float* state_out;
    float* out;
    int64_t tokens, k_heads, v_heads, dv;
    float eps, q_scale;
    // Not null: a launch over segments (gated_delta_segments), a group of v_heads * dv / 16 work-groups each; the
    // fields above are then the first row's, and each segment's state and rows its own.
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
        struct {
            const float *q, *k, *v, *g, *beta, *in;
            float *out, *state;
            int64_t tokens;
        } r{qp, kp, vp, g, beta, state_in, out, state_out, tokens};
        if (segs != nullptr) {
            const StateSegment seg = segs[group / (v_heads * blocks)];
            group %= v_heads * blocks;
            r = {qp + seg.first * k_heads * DK, kp + seg.first * k_heads * DK, vp + seg.first * v_heads * dv,
                 g + seg.first * v_heads,      beta + seg.first * v_heads,     seg.in,
                 out + seg.first * v_heads * dv, seg.out, seg.tokens};
        }
        const int64_t hv = group / blocks;
        const int64_t col = (group % blocks) * kSubGroup + lane;
        const int64_t kh = hv / (v_heads / k_heads);
        constexpr int kAcc = 4;  // partial sums: the chains over rows run in parallel
        // every loop over rows unrolled: s stays in registers (a loop indexes it in scratch memory)
        float s[DK];
        const float* s_in = r.in + hv * DK * dv;
        #pragma unroll
        for (int i = 0; i < DK; ++i) s[i] = s_in[i * dv + col];
        for (int64_t t = 0; t < r.tokens; ++t) {
            const sycl::vec<float, kSlice> kl =
                *reinterpret_cast<const sycl::vec<float, kSlice>*>(r.k + (t * k_heads + kh) * DK + lane * kSlice);
            const sycl::vec<float, kSlice> ql =
                *reinterpret_cast<const sycl::vec<float, kSlice>*>(r.q + (t * k_heads + kh) * DK + lane * kSlice);
            float q_norm = q_scale;
            float k_norm = 1.0f;
            if (eps > 0.0f) {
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
            const float decay = sycl::exp(r.g[t * v_heads + hv]);
            // row i of q and k lives in lane i / kSlice (broadcast where used: a register each, not 2 x DK more)
            float kv[kAcc] = {};
            #pragma unroll
            for (int i = 0; i < DK; ++i) {
                s[i] *= decay;
                kv[i % kAcc] += s[i] * sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice);
            }
            const float kv_sum = (kv[0] + kv[1]) + (kv[2] + kv[3]);
            const float delta =
                r.beta[t * v_heads + hv] * (r.v[(t * v_heads + hv) * dv + col] - kv_sum * k_norm) * k_norm;
            float o[kAcc] = {};
            #pragma unroll
            for (int i = 0; i < DK; ++i) {
                s[i] += sycl::group_broadcast(sg, kl[i % kSlice], i / kSlice) * delta;
                o[i % kAcc] += s[i] * sycl::group_broadcast(sg, ql[i % kSlice], i / kSlice);
            }
            r.out[(t * v_heads + hv) * dv + col] = ((o[0] + o[1]) + (o[2] + o[3])) * q_norm;
        }
        float* s_out = r.state + hv * DK * dv;
        #pragma unroll
        for (int i = 0; i < DK; ++i) s_out[i * dv + col] = s[i];
    }
};

template <int DK>
void gated_delta_lanes_t(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                         const float* beta, const float* state_in, float* state_out, float* out, int64_t tokens,
                         int64_t k_heads, int64_t v_heads, int64_t dv, float eps, const StateSegment* segs = nullptr,
                         int64_t count = 1) {
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(DK));
    const auto sgs = static_cast<size_t>(count * v_heads * (dv / kSubGroup));
    syclex::nd_launch(q, sycl::nd_range<1>(sgs * kSubGroup, kSubGroup),
                      GatedDeltaLanes<DK>{qp, kp, vp, g, beta, state_in, state_out, out, tokens, k_heads, v_heads, dv,
                                          eps, q_scale, segs});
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

}  // namespace xs::sycl_be

// Adapted from Xenithium src/kernels/linear_attention/gdn_core.hpp (the GDN decode core, `core`) and
// src/kernels/linear_attention/gdn.cpp (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026
// Niluthon, Apache License 2.0 (third_party/xenithium/LICENSE). Changes: SIMT in place of ESIMD, a 16-lane sub-group
// per (16 value columns, a quarter or a half of the key rows) with a lane's column of those rows in registers, the
// parts of k . S met in local memory (theirs: an item per 4 value rows, every key in registers); Dk = Dv of 32, 64 or
// 128 (theirs 128); f32 throughout (theirs rounds the conv's inputs and outputs, a, b, o and y to bf16); a and b from
// our matmuls' rows or projected here over f16 weights, z from our matmul's rows; our state layout [Hv, Dk, Dv] and
// our slots: the window and the state from one buffer to the other, the pending rows of the previous step from our
// logs (GdnLog: the conv's input rows, its output rows and the raw gates) and a held step's rows written to them, in
// place of their parity buffers and accept word; the norms of q and k and the gated RMSNorm as our gdn_conv_prep and
// rms_norm_gated compute them; a GGUF checkpoint's tiled value heads read and written at their source head; no
// trees, segments or streaming state stores.
//
// gdn_decode_core: a short step of a Gated DeltaNet layer in one launch (the fused path's gdn_conv_prep,
// gated_delta_rows and rms_norm_gated: the conv with its SiLU, q's and k's l2 norms and q's scale, the gates from the
// raw a and b, the gated delta rule, and the gated RMSNorm of each row's output with act(z); a and b's projections
// too where the session folds them in). A work-group per value head: first the head's state is loaded (a lane's
// column over a quarter of the key rows, or a half where a work-group of quarters per head would not fit the device's
// threads at once), then the conv of the head's q, k and v channels (an item a channel) and the gates go to local
// memory, then each row runs the recurrence (the parts' sums of k . S met in local memory, one barrier a row), and
// last the rows' gated norms. 128 registers a thread.

#include <cmath>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"

namespace xs::sycl_be {

namespace {

#if defined(__SYCL_DEVICE_ONLY__)
#define XS_GDN_SLM __attribute__((opencl_local))
#else
#define XS_GDN_SLM
#endif

constexpr int kTaps = 4;  // gdn_fused_fits
using F4 = sycl::vec<float, 4>;

// Local memory of a launch, in floats: the a and b projections' sub-group sums, the step's conv rows (q normed and
// scaled | k normed | v), the pending rows' k and v, the gates of every row (decay, beta), the q / k norms' sub-group
// sums, the quarters' k . S (two rows' worth) and o of the step's rows, and the gated norm's sub-group sums.
struct CoreSlm {
    int64_t ab, y, pk, gates, sq, kv, o, nsq, total;
    CoreSlm(int64_t d, int64_t tokens, int64_t pending, int64_t kQuarters) {
        const int64_t cb = d / kSubGroup;
        ab = 0;
        y = ab + tokens * 2 * kQuarters * cb;
        pk = y + tokens * 3 * d;
        gates = pk + pending * 2 * d;
        sq = gates + 2 * (pending + tokens);
        kv = sq + tokens * 2 * cb;
        o = kv + 2 * kQuarters * d;
        nsq = o + tokens * kQuarters * d;
        total = nsq + kQuarters * cb;
    }
};

template <int D, int kQuarters, UnaryOp Act, typename Y>
struct GdnCore {
    static constexpr int kR = D / kQuarters;   // key rows a lane holds
    static constexpr int kCb = D / kSubGroup;  // value column blocks
    static constexpr int kItems = kQuarters * D;
    int64_t k_heads, v_heads;
    bool tiled;
    GdnCoreArgs a;
    Y* out;
    CoreSlm at;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int item = static_cast<int>(it.get_local_linear_id());
        const int sgi = item / kSubGroup;
        const int64_t hv = static_cast<int64_t>(it.get_group(0));
        const int64_t r = v_heads / k_heads, kh = hv / r;
        // v, a, b, z and the output at the head they are stored at (a tiled checkpoint's), the state at hv
        const int64_t hs = tiled ? (hv % r) * k_heads + kh : hv;
        const int64_t kw = k_heads * D, channels = 2 * kw + v_heads * D, vw = v_heads * D;
        const int64_t tokens = a.tokens, pend = a.log.pending, cpend = a.conv_log.pending;
        XS_GDN_SLM float* m = slm.template get_multi_ptr<sycl::access::decorated::yes>().get_decorated();

        // ---- the state: a lane's column `col` over the key rows of quarter `qt`, loaded first ----
        const int qt = sgi / kCb, col = (sgi % kCb) * kSubGroup + lane;
        float s[kR];
        {
            const float* sp = a.state_in + (hv * D + qt * kR) * D + col;
#pragma unroll
            for (int i = 0; i < kR; ++i) s[i] = sp[i * D];
        }

        // ---- the conv: an item a channel of the head's q, k (its key head's) and v; the window after `commit` ----
        for (int ci = item; ci < 3 * D; ci += kItems) {
            const int g = ci / D, c = ci % D;  // g: 0 q, 1 k, 2 v
            const int64_t ch = g == 0 ? kh * D + c : g == 1 ? kw + kh * D + c : 2 * kw + hs * D + c;
            const bool owner = g == 2 || hv % r == 0;  // q and k: the first value head of their key head
            const sycl::vec<float, kTaps> taps = *reinterpret_cast<const sycl::vec<float, kTaps>*>(a.w + ch * kTaps);
            // the conv's input sequence: the window, the pending rows, the step's rows
            const auto input = [&](int64_t j) {
                return j < kTaps - 1             ? a.window_in[j * channels + ch]
                       : j < kTaps - 1 + cpend ? a.conv_log.log[0][(j - (kTaps - 1)) * channels + ch]
                                                 : a.x[(j - (kTaps - 1) - cpend) * channels + ch];
            };
            float e[kTaps - 1];
#pragma unroll
            for (int j = 0; j < kTaps - 1; ++j) e[j] = input(cpend + j);
            if (owner) {
                const int64_t commit = a.conv_log.hold ? cpend : cpend + tokens;
#pragma unroll
                for (int j = 0; j < kTaps - 1; ++j) a.window_out[j * channels + ch] = input(commit + j);
            }
            for (int64_t t = 0; t < tokens; ++t) {
                const float u = a.x[t * channels + ch];
                if (owner && a.conv_log.keep[0] != nullptr) a.conv_log.keep[0][t * channels + ch] = u;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < kTaps - 1; ++j) acc += taps[j] * e[j];
                acc += taps[kTaps - 1] * u;
                const float y = apply_unary<UnaryOp::Silu>(acc, 0.0f, 0.0f);
                m[at.y + t * 3 * D + g * D + c] = y;
                if (g < 2) {
                    const float sum = sycl::reduce_over_group(sg, y * y, sycl::plus<float>());
                    if (lane == 0) m[at.sq + t * 2 * kCb + ci / kSubGroup] = sum;
                }
#pragma unroll
                for (int j = 0; j < kTaps - 2; ++j) e[j] = e[j + 1];
                e[kTaps - 2] = u;
            }
        }
        // the pending rows' k and v (the conv's output rows of the log: q | k | v, normed)
        for (int64_t i = item; i < pend * 2 * D; i += kItems) {
            const int64_t p = i / (2 * D), j = i % (2 * D);
            m[at.pk + i] = a.log.log[0][p * channels + (j < D ? kw + kh * D + j : 2 * kw + hs * D + j - D)];
        }
        // the step's a and b where the launch projects them: each sub-group's sums over its part of the row
        if (a.wa != nullptr) {
            const half* wa = a.wa + hs * a.hidden;
            const half* wb = a.wb + hs * a.hidden;
            const bool vec4 = (a.hidden % 4 == 0) && (reinterpret_cast<uintptr_t>(a.ab_x) % 16 == 0) &&
                              (reinterpret_cast<uintptr_t>(wa) % 8 == 0) &&
                              (reinterpret_cast<uintptr_t>(wb) % 8 == 0);
            for (int64_t t = 0; t < tokens; ++t) {
                const float* xr = a.ab_x + t * a.hidden;
                float pa = 0.0f, pb = 0.0f;
                if (vec4) {
                    for (int64_t k = static_cast<int64_t>(item) * 4; k < a.hidden; k += kItems * 4) {
                        const F4 xv = *reinterpret_cast<const F4*>(xr + k);
                        const F4 av = reinterpret_cast<const sycl::vec<half, 4>*>(wa + k)->template convert<float>();
                        const F4 bv = reinterpret_cast<const sycl::vec<half, 4>*>(wb + k)->template convert<float>();
                        const F4 ap = xv * av, bp = xv * bv;
                        pa += (ap[0] + ap[1]) + (ap[2] + ap[3]);
                        pb += (bp[0] + bp[1]) + (bp[2] + bp[3]);
                    }
                } else {
                    for (int64_t k = item; k < a.hidden; k += kItems) {
                        pa += xr[k] * static_cast<float>(wa[k]);
                        pb += xr[k] * static_cast<float>(wb[k]);
                    }
                }
                pa = sycl::reduce_over_group(sg, pa, sycl::plus<float>());
                pb = sycl::reduce_over_group(sg, pb, sycl::plus<float>());
                if (lane == 0) {
                    m[at.ab + (2 * t) * (kItems / kSubGroup) + sgi] = pa;
                    m[at.ab + (2 * t + 1) * (kItems / kSubGroup) + sgi] = pb;
                }
            }
        }
        sycl::group_barrier(it.get_group());
        // the gates of every row: decay = exp(softplus(a + dt_bias) neg_a), beta = sigmoid(b)
        if (item < pend + tokens) {
            const bool past = item < pend;
            const int64_t t = item - pend;
            float ga, gb;
            if (past) {
                ga = a.log.log[1][item * v_heads + hs];
                gb = a.log.log[2][item * v_heads + hs];
            } else if (a.wa != nullptr) {
                ga = gb = 0.0f;
                for (int j = 0; j < kItems / kSubGroup; ++j) {
                    ga += m[at.ab + (2 * t) * (kItems / kSubGroup) + j];
                    gb += m[at.ab + (2 * t + 1) * (kItems / kSubGroup) + j];
                }
            } else {
                ga = a.gates.a[t * a.gates.ld + hs];
                gb = a.gates.b[t * a.gates.ld + hs];
            }
            m[at.gates + 2 * item] =
                sycl::exp(apply_unary<UnaryOp::Softplus>(ga + a.gates.dt_bias[hs], 0.0f, 0.0f) * a.gates.neg_a[hs]);
            m[at.gates + 2 * item + 1] = apply_unary<UnaryOp::Sigmoid>(gb, 0.0f, 0.0f);
            if (!past && a.log.keep[1] != nullptr) {
                a.log.keep[1][t * v_heads + hs] = ga;
                a.log.keep[2][t * v_heads + hs] = gb;
            }
        }
        // q's and k's l2 norms (q times its scale); the step's conv output rows kept for the next step (k and v: the
        // lanes kernel's log)
        for (int ci = item; ci < 3 * D; ci += kItems) {
            const int g = ci / D, c = ci % D;
            const int64_t ch = g == 0 ? kh * D + c : g == 1 ? kw + kh * D + c : 2 * kw + hs * D + c;
            const bool owner = g == 2 || hv % r == 0;
            for (int64_t t = 0; t < tokens; ++t) {
                XS_GDN_SLM float& y = m[at.y + t * 3 * D + g * D + c];
                if (g < 2) {
                    float sum = 0.0f;
                    for (int j = 0; j < kCb; ++j) sum += m[at.sq + t * 2 * kCb + g * kCb + j];
                    const float scale = g == 0 ? a.q_scale : 1.0f;
                    y *= a.eps > 0.0f ? scale / sycl::sqrt(sum + a.eps) : scale;
                }
                if (g > 0 && owner && a.log.keep[0] != nullptr) a.log.keep[0][t * channels + ch] = y;
            }
        }
        sycl::group_barrier(it.get_group());

        // ---- the recurrence: the pending rows (the state alone), then the step's ----
        XS_GDN_SLM float* kvp = m + at.kv;
        // one row of the gated delta rule: k and q (when `output`) from local memory, kR of each a quarter
        const auto row = [&](int64_t n, const XS_GDN_SLM float* k, float v, bool output, XS_GDN_SLM float* o_part) {
            const float decay = m[at.gates + 2 * n], beta = m[at.gates + 2 * n + 1];
            const XS_GDN_SLM F4* kq = reinterpret_cast<const XS_GDN_SLM F4*>(k + qt * kR);
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < kR / 4; ++i) {
                const F4 kk = kq[i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[4 * i + j] *= decay;
                    part += s[4 * i + j] * kk[j];
                }
            }
            // two rows' buffers: a row's writes wait for one barrier
            XS_GDN_SLM float* buf = kvp + (n % 2) * kQuarters * D;
            buf[qt * D + col] = part;
            sycl::group_barrier(it.get_group());
            float kv = 0.0f;
#pragma unroll
            for (int j = 0; j < kQuarters; ++j) kv += buf[j * D + col];
            const float delta = beta * (v - kv);
#pragma unroll
            for (int i = 0; i < kR / 4; ++i) {
                const F4 kk = kq[i];
#pragma unroll
                for (int j = 0; j < 4; ++j) s[4 * i + j] += kk[j] * delta;
            }
            if (output) {
                const XS_GDN_SLM F4* qq = reinterpret_cast<const XS_GDN_SLM F4*>(k - D + qt * kR);  // q before k
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < kR / 4; ++i) {
                    const F4 q4 = qq[i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) o += s[4 * i + j] * q4[j];
                }
                o_part[qt * D + col] = o;
            }
        };
        for (int64_t p = 0; p < pend; ++p)
            row(p, m + at.pk + p * 2 * D, m[at.pk + p * 2 * D + D + col], false, nullptr);
        float* s_out = a.state_out + (hv * D + qt * kR) * D + col;
        if (a.log.hold) {  // the step's rows wait for the next step: the state after the pending rows
#pragma unroll
            for (int i = 0; i < kR; ++i) s_out[i * D] = s[i];
        }
        for (int64_t t = 0; t < tokens; ++t) {
            const XS_GDN_SLM float* y = m + at.y + t * 3 * D;
            row(pend + t, y + D, y[2 * D + col], true, m + at.o + t * kQuarters * D);
        }
        if (!a.log.hold) {
#pragma unroll
            for (int i = 0; i < kR; ++i) s_out[i * D] = s[i];
        }
        sycl::group_barrier(it.get_group());

        // ---- the gated norm of each row: up to 4 rows at a time, an item a value column ----
        const int c = item % D;
        for (int64_t t0 = 0; t0 < tokens; t0 += kQuarters) {
            const int64_t t = t0 + item / D;
            float o = 0.0f;
            if (t < tokens) {
#pragma unroll
                for (int j = 0; j < kQuarters; ++j) o += m[at.o + t * kQuarters * D + j * D + c];
            }
            const float sum = sycl::reduce_over_group(sg, o * o, sycl::plus<float>());
            if (lane == 0) m[at.nsq + (item / D) * kCb + c / kSubGroup] = sum;
            sycl::group_barrier(it.get_group());
            if (t < tokens) {
                float total = 0.0f;
                for (int j = 0; j < kCb; ++j) total += m[at.nsq + (item / D) * kCb + j];
                const float inv = 1.0f / sycl::sqrt(total / static_cast<float>(D) + a.norm_eps);
                const int64_t at_out = t * vw + hs * D + c;
                const float gate = apply_unary<Act>(a.z[at_out], 0.0f, 0.0f);
                out[at_out] = static_cast<Y>(gate * (o * inv * a.norm_w[c]));
            }
            if (t0 + kQuarters < tokens) sycl::group_barrier(it.get_group());
        }
    }
};

template <int D, int Q, UnaryOp Act, typename Y>
void launch_core_q(sycl::queue& q, const GdnShape& s, const GdnCoreArgs& args, Y* out) {
    const CoreSlm at(D, args.tokens, args.log.pending, Q);
    constexpr int kItems = GdnCore<D, Q, Act, Y>::kItems;
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(at.total)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(s.v_heads * kItems), kItems),
                          GdnCore<D, Q, Act, Y>{s.k_heads, s.v_heads, s.tiled, args, out, at, slm});
    });
}
// The key rows' split: in quarters (a lane 32 rows at Dk 128) while a work-group per value head at 4 Dv / 16 threads
// fits the device's threads at once, else in halves (64 rows a lane, half the threads).
bool core_quarters(const GdnShape& s, int64_t device_threads) {
    return device_threads <= 0 || s.v_heads * (4 * s.dv / kSubGroup) <= device_threads;
}

template <int D, UnaryOp Act, typename Y>
void launch_core(sycl::queue& q, const GdnShape& s, const GdnCoreArgs& args, Y* out) {
    if (core_quarters(s, args.device_threads)) return launch_core_q<D, 4, Act>(q, s, args, out);
    launch_core_q<D, 2, Act>(q, s, args, out);
}

template <UnaryOp Act, typename Y>
void core_by_dim(sycl::queue& q, const GdnShape& s, const GdnCoreArgs& args, Y* out) {
    switch (s.dk) {
        case 32: return launch_core<32, Act>(q, s, args, out);
        case 64: return launch_core<64, Act>(q, s, args, out);
        default: return launch_core<128, Act>(q, s, args, out);
    }
}

}  // namespace

// Rows a launch takes: kGdnCoreRows in quarters; in halves the rows cost twice the time each, and past 4 the three
// launches are as fast (Qwen3.8-27B's 48 value heads on the B60).
int64_t gdn_core_rows(const GdnShape& s, int64_t device_threads) {
    return core_quarters(s, device_threads) ? kGdnCoreRows : 4;
}

bool gdn_core_fits(const GdnShape& s, int64_t tokens, int64_t pending, int64_t device_threads) {
    return gdn_fused_fits(s) && tokens >= 1 && tokens <= gdn_core_rows(s, device_threads) &&
           pending <= kGdnCorePending;
}

template <typename Y>
void gdn_decode_core(sycl::queue& q, const GdnShape& s, const GdnCoreArgs& args, UnaryOp act, Y* out) {
    if (act == UnaryOp::Silu) return core_by_dim<UnaryOp::Silu>(q, s, args, out);
    core_by_dim<UnaryOp::Sigmoid>(q, s, args, out);
}

template void gdn_decode_core<float>(sycl::queue&, const GdnShape&, const GdnCoreArgs&, UnaryOp, float*);
template void gdn_decode_core<half>(sycl::queue&, const GdnShape&, const GdnCoreArgs&, UnaryOp, half*);

}  // namespace xs::sycl_be

#pragma once

// A Gated DeltaNet layer as qwen3_5_decoder.cpp builds it: the conv over q | k | v with its SiLU, the three slices,
// beta = sigmoid(b), the log decay neg_a * softplus(a + dt_bias), the gated delta rule with its l2 norms, and the gated
// RMSNorm (Qwen4's sigmoid gate or Qwen3.5's SiLU). That is the pattern the SYCL session runs on its fused path
// (plan_gdn, plan_norm_gate). Checked against one fp64 pass over every token, over prefill chunks and short steps that
// carry the conv's window and the state across runs; and, as GdnLayer, through session_cases.h's checks of a
// session's state (truncate inside a step, the last step undone, segments of several sequences, snapshots, copies).
// Each backend's test file runs them with its own tolerance.

#include <doctest/doctest.h>

#include <cmath>
#include <string>
#include <vector>

#include "backend_test_util.h"
#include "reference_ops.h"
#include "session_cases.h"

namespace xs::test::gdn {

using graph::Graph;
using graph::kT;
using graph::Value;

struct Spec {
    int64_t hk = 2, hv = 4, d = 32;  // key heads, value heads, their width (Dk = Dv)
    bool sigmoid_gate = false;       // Qwen4's output gate; else Qwen3.5's SiLU
    bool tiled = false;              // a GGUF checkpoint's value head order, swapped around the recurrence
    int64_t hidden = 0;  // a and b projected from rows h [T, hidden] by f16 weights, as the decoder does; 0: inputs
    int64_t channels() const { return 2 * hk * d + hv * d; }
};

// The decoder's swap_head_order: x [T, a b (, d)] read as [T, a, b (, d)] with the two axes swapped.
inline Value swap_heads(Graph& g, Value x, int64_t a, int64_t b, int64_t d) {
    if (d == 0) return g.reshape(g.transpose(g.reshape(x, {kT, a, b}), {0, 2, 1}), {kT, a * b});
    return g.reshape(g.transpose(g.reshape(x, {kT, a, b, d}), {0, 2, 1, 3}), {kT, a * b, d});
}
// The same in fp64 over t [N, a b, w] (w = 1 for the gates).
inline Tensor64 swap_heads(const Tensor64& t, int64_t a, int64_t b) {
    Tensor64 out(t.shape);
    const int64_t n = t.shape[0], w = t.numel() / (n * a * b);
    for (int64_t r = 0; r < n; ++r)
        for (int64_t i = 0; i < a; ++i)
            for (int64_t j = 0; j < b; ++j)
                for (int64_t c = 0; c < w; ++c)
                    out[((r * b + j) * a + i) * w + c] = t[((r * a + i) * b + j) * w + c];
    return out;
}

// The layer's weights under `prefix`: the conv's [C, 1, 4] taps, dt_bias, A_log's -exp, the norm's weight.
inline void add_weights(MemoryWeights& w, const Spec& s, const std::string& prefix, uint32_t seed) {
    TensorRng rng(seed);
    w.add(prefix + "conv", rng.uniform(DType::BF16, {s.channels(), 1, 4}, 0.6f));
    w.add(prefix + "dt_bias", rng.uniform(DType::F32, {s.hv}, 1.0f));
    HostTensor neg_a = rng.uniform(DType::F32, {s.hv}, 1.0f);
    for (int64_t i = 0; i < s.hv; ++i)
        neg_a.data<float>()[i] = -std::exp(neg_a.data<float>()[i]);
    w.add(prefix + "neg_a", std::move(neg_a));
    HostTensor nw = rng.uniform(DType::F32, {s.d}, 0.3f);
    for (int64_t i = 0; i < s.d; ++i)
        nw.data<float>()[i] += 1.0f;
    w.add(prefix + "norm", std::move(nw));
    if (s.hidden > 0) {
        w.add(prefix + "wa", rng.uniform(DType::F16, {s.hv, s.hidden}, 0.3f));
        w.add(prefix + "wb", rng.uniform(DType::F16, {s.hv, s.hidden}, 0.3f));
    }
}

// The layer's graph inputs: x, z, and a and b, or (Spec::hidden) h with a and b its projections.
struct Inputs {
    Value x, a, b, z;
};
inline Inputs graph_inputs(Graph& g, const MemoryWeights& w, const Spec& s, const std::string& prefix) {
    Inputs in;
    in.x = g.input("x", DType::F32, {kT, s.channels()});
    if (s.hidden > 0) {
        const Value h = g.input("h", DType::F32, {kT, s.hidden});
        in.a = g.matmul(h, g.weight(w, prefix + "wa"));
        in.b = g.matmul(h, g.weight(w, prefix + "wb"));
    } else {
        in.a = g.input("a", DType::F32, {kT, s.hv});
        in.b = g.input("b", DType::F32, {kT, s.hv});
    }
    in.z = g.input("z", DType::F32, {kT, s.hv, s.d});
    return in;
}

// The layer over x [T, C], a and b [T, Hv], z [T, Hv, D], as the decoder builds it. `plain`: the q slice and the
// norm are outputs too ("gdn.q", "gdn.norm"), which leaves nothing for a backend to fuse.
inline Value layer(Graph& g, const MemoryWeights& w, const Spec& s, const std::string& prefix, Value x, Value a,
                   Value b, Value z, const std::string& label, bool plain) {
    const int64_t kw = s.hk * s.d, c = s.channels();
    const int conv_slot = g.add_conv_slot(c, 4, label);
    const Value qkv = g.silu(g.causal_conv(conv_slot, x, g.reshape(g.weight(w, prefix + "conv"), {c, 4})));
    const Value q_rows = g.slice(qkv, 1, 0, kw);
    if (plain) g.output(prefix + "q", q_rows);
    const Value q = g.reshape(q_rows, {kT, s.hk, s.d});
    const Value k = g.reshape(g.slice(qkv, 1, kw, 2 * kw), {kT, s.hk, s.d});
    Value v = g.reshape(g.slice(qkv, 1, 2 * kw, c), {kT, s.hv, s.d});
    Value beta = g.sigmoid(b);
    Value decay = g.mul(g.softplus(g.add(a, g.weight(w, prefix + "dt_bias"))), g.constant(w.tensor(prefix + "neg_a")));
    const int64_t r = s.hv / s.hk;
    if (s.tiled) {
        v = swap_heads(g, v, r, s.hk, s.d);
        beta = swap_heads(g, beta, r, s.hk, 0);
        decay = swap_heads(g, decay, r, s.hk, 0);
    }
    const int slot = g.add_recurrent_slot(s.hv, s.d, s.d, label);
    Value o = g.gated_delta(slot, q, k, v, decay, beta, 1e-6f);
    if (s.tiled) o = swap_heads(g, o, s.hk, r, s.d);
    const Value normed = g.rms_norm(o, g.weight(w, prefix + "norm"), 1e-6f);
    if (plain) g.output(prefix + "norm", normed);
    return g.mul(normed, s.sigmoid_gate ? g.sigmoid(z) : g.silu(z));
}

// Inputs of `tokens` rows in the ranges a model's projections give.
inline TensorMap inputs(TensorRng& rng, const Spec& s, int64_t tokens) {
    TensorMap in;
    in["x"] = rng.uniform(DType::F32, {tokens, s.channels()}, 1.5f);
    if (s.hidden > 0) {
        in["h"] = rng.uniform(DType::F32, {tokens, s.hidden}, 1.0f);
    } else {
        in["a"] = rng.uniform(DType::F32, {tokens, s.hv}, 2.0f);
        in["b"] = rng.uniform(DType::F32, {tokens, s.hv}, 3.0f);
    }
    in["z"] = rng.uniform(DType::F32, {tokens, s.hv, s.d}, 2.0f);
    return in;
}

// fp64 over the whole sequence: the layer's output [N, Hv, D].
inline Tensor64 reference(const MemoryWeights& w, const Spec& s, const std::string& prefix, const Tensor64& x,
                          const Tensor64& a, const Tensor64& b, const Tensor64& z) {
    const int64_t n = x.shape[0], kw = s.hk * s.d, c = s.channels();
    Tensor64 taps = to_f64(w.tensor(prefix + "conv"));
    taps.shape = {c, 4};
    Tensor64 conv = ref::map(ref::causal_conv(x, taps), [](double v) { return v / (1.0 + std::exp(-v)); });
    const auto part = [&](int64_t from, int64_t width, int64_t heads) {
        Tensor64 t = ref::slice(conv, 1, from, from + width);
        t.shape = {n, heads, s.d};
        return t;
    };
    const Tensor64 q = part(0, kw, s.hk), k = part(kw, kw, s.hk), v = part(2 * kw, s.hv * s.d, s.hv);
    const Tensor64 dt = to_f64(w.tensor(prefix + "dt_bias")), neg_a = to_f64(w.tensor(prefix + "neg_a"));
    Tensor64 decay({n, s.hv}), beta({n, s.hv});
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t h = 0; h < s.hv; ++h) {
            const double u = a[t * s.hv + h] + dt[h];
            decay[t * s.hv + h] = neg_a[h] * (u > 20 ? u : std::log1p(std::exp(u)));
            beta[t * s.hv + h] = 1.0 / (1.0 + std::exp(-b[t * s.hv + h]));
        }
    }
    const int64_t r = s.hv / s.hk;
    const Tensor64 o = s.tiled ? swap_heads(ref::gated_delta(q, k, swap_heads(v, r, s.hk), swap_heads(decay, r, s.hk),
                                                             swap_heads(beta, r, s.hk), 1e-6),
                                            s.hk, r)
                               : ref::gated_delta(q, k, v, decay, beta, 1e-6);
    const Tensor64 nw = to_f64(w.tensor(prefix + "norm"));
    Tensor64 out = ref::rms_norm(o, &nw, 1e-6);
    for (int64_t i = 0; i < out.numel(); ++i) {
        const double sg = 1.0 / (1.0 + std::exp(-z[i]));
        out[i] *= s.sigmoid_gate ? sg : z[i] * sg;
    }
    return out;
}

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
    double atol = 1e-5;
    double rtol = 1e-5;
};

inline Tensor64 concat(const std::vector<HostTensor>& parts) {
    Tensor64 out;
    for (const HostTensor& p : parts) {
        const Tensor64 t = to_f64(p);
        if (out.shape.empty()) {
            out = t;
            continue;
        }
        out.shape[0] += t.shape[0];
        out.data.insert(out.data.end(), t.data.begin(), t.data.end());
    }
    return out;
}

// The layer over steps of `steps` tokens (prefill chunks and short steps after them: the window and the state carried
// across runs and kernels), every output against fp64 over all the tokens; and the graph a backend cannot fuse
// (plain) as close.
inline void steps_match_fp64(const Env& env, const Spec& s, const std::vector<int64_t>& steps) {
    CAPTURE(s.d);
    CAPTURE(s.sigmoid_gate);
    CAPTURE(s.tiled);
    MemoryWeights w;
    add_weights(w, s, "l.", static_cast<uint32_t>(11 + s.d + s.sigmoid_gate));
    const auto build = [&](bool plain) {
        Graph g;
        const Inputs in = graph_inputs(g, w, s, "l.");
        g.output("out", layer(g, w, s, "l.", in.x, in.a, in.b, in.z, "gdn", plain));
        return g;
    };
    const auto fused = env.compile(build(false), w);
    const auto plain = env.compile(build(true), w);
    TensorRng rng(static_cast<uint32_t>(5 + s.d));
    std::vector<HostTensor> xs, as, bs, zs, outs, plains;
    for (const int64_t t : steps) {
        CAPTURE(t);
        const TensorMap in = inputs(rng, s, t);
        TensorMap out, alt;
        fused->run(in, out);
        plain->run(in, alt);
        xs.push_back(in.at("x"));
        as.push_back(in.at(s.hidden > 0 ? "h" : "a"));
        bs.push_back(in.at(s.hidden > 0 ? "h" : "b"));
        zs.push_back(in.at("z"));
        outs.push_back(out.at("out").clone());
        plains.push_back(alt.at("out").clone());
        CHECK(all_close(out.at("out"), alt.at("out"), env.atol, env.rtol));
    }
    Tensor64 a_all = concat(as), b_all = concat(bs);
    if (s.hidden > 0) {  // the projections of h
        a_all = ref::matmul(a_all, to_f64(w.tensor("l.wa")));
        b_all = ref::matmul(b_all, to_f64(w.tensor("l.wb")));
    }
    const Tensor64 want = reference(w, s, "l.", concat(xs), a_all, b_all, concat(zs));
    const Tensor64 got = concat(outs), got_plain = concat(plains);
    const auto close = [&](const Tensor64& t) {
        const HostTensor h =
            HostTensor::from_vector(DType::F32, t.shape, std::vector<float>(t.data.begin(), t.data.end()));
        return all_close(h, want, env.atol, env.rtol);
    };
    CHECK(close(got));
    CHECK(close(got_plain));
}

// session_cases.h's layer of each kind of state with this layer in place of the conv and the gated delta rule alone:
// "gdn" the layer's output over x, a, b, z, and "attn" attention over a KV cache (in a sliding window, when given).
// Tiled: a GGUF checkpoint's value head order.
template <bool Tiled, int64_t Hidden = 0>
struct GdnLayerOf {
    static constexpr int64_t kHkv = session::HybridLayer::kHkv;
    static constexpr const char* kOutputs[] = {"gdn", "attn"};
    MemoryWeights weights;
    Graph graph;

    explicit GdnLayerOf(int64_t window = 0, bool segments = false, int64_t dk = session::HybridLayer::kDk,
                        int64_t d = session::HybridLayer::kD) {
        const Spec s = spec(dk);
        if (segments) graph.allow_segments();
        add_weights(weights, s, "l.", 41);
        const Inputs in = graph_inputs(graph, weights, s, "l.");
        graph.output("gdn", layer(graph, weights, s, "l.", in.x, in.a, in.b, in.z, "gdn", false));
        const int kv = graph.add_kv_slot(kHkv, d, window, "attn");
        const auto [k_all, v_all] = graph.kv_cache(kv, graph.input("ak", DType::F32, {kT, kHkv, d}),
                                                   graph.input("av", DType::F32, {kT, kHkv, d}));
        graph::AttentionAttrs attrs{0.2f};
        attrs.sliding_window = window;
        graph.output("attn", graph.attention(graph.input("aq", DType::F32, {kT, 2 * kHkv, d}), k_all, v_all, attrs));
        graph.validate();
    }

    static Spec spec(int64_t dk) { return Spec{2, 4, dk, false, Tiled, Hidden}; }

    static TensorMap inputs(TensorRng& rng, int64_t tokens, int64_t dk = session::HybridLayer::kDk,
                            int64_t d = session::HybridLayer::kD) {
        TensorMap in = gdn::inputs(rng, spec(dk), tokens);
        in["ak"] = rng.uniform(DType::F32, {tokens, kHkv, d});
        in["av"] = rng.uniform(DType::F32, {tokens, kHkv, d});
        in["aq"] = rng.uniform(DType::F32, {tokens, 2 * kHkv, d});
        return in;
    }

    static TensorMap head(const TensorMap& in, int64_t n) { return session::HybridLayer::head(in, n); }
};
using GdnLayer = GdnLayerOf<false>;
using TiledGdnLayer = GdnLayerOf<true>;
using ProjectedGdnLayer = GdnLayerOf<false, 96>;  // a and b from f16 projections, as the decoder builds them

// Speculative rounds over GdnLayer: a session that may cut a step of up to 4 tokens back inside (rewind_tokens 4),
// three sequences, against sessions of one sequence that never run the dropped tokens (the last step undone whole,
// then the kept rows run again). Each round's rows, every one, against the plain session's; cuts at every count 0 to
// R; rounds of several sequences at once (segments); a prefill chunk after a cut (the cut's rows run first, then a
// lead, whole chunks on the scan where the backend has one, a tail); a snapshot taken while a cut's rows wait, restored
// after more rounds. `dk`: the layer's head width.
template <class Layer = GdnLayer>
inline void spec_rounds(const session::Env& env, int64_t dk) {
    CAPTURE(dk);
    const Layer layer(0, true, dk, 32);
    const Graph* programs[] = {&layer.graph};
    const auto spec = env.compile(programs, layer.weights, 4, 3);
    std::vector<std::unique_ptr<Session>> plain;
    for (int s = 0; s < 3; ++s)
        plain.push_back(env.compile(programs, layer.weights, 0, 1));
    TensorRng rng(static_cast<uint32_t>(77 + dk));
    const auto in_of = [&](int64_t t) { return Layer::inputs(rng, t, dk, 32); };
    // seq s: one step of `step`; its outputs against the plain session's, which then keeps `keep` of its rows
    const auto alone = [&](int s, const TensorMap& step, int64_t keep) {
        CAPTURE(s);
        spec->use(s);
        TensorMap got, want;
        spec->run(step, got);
        const int64_t base = plain[s]->num_cached();
        plain[s]->run(step, want);
        CHECK(session::outputs_close(got, want, env));
        const int64_t rows = step.at("x").dim(0);
        if (keep < rows) {
            spec->truncate(base + keep);
            plain[s]->truncate(base);
            if (keep > 0) plain[s]->run(Layer::head(step, keep), want);
        }
        CHECK(spec->num_cached() == plain[s]->num_cached());
    };
    for (int s = 0; s < 3; ++s)
        alone(s, in_of(9 + 61 * s), 9 + 61 * s);  // prefixes, not held
    for (int64_t keep = 0; keep <= 4; ++keep) {   // every count of a 4-row round, and of 1- and 3-row ones
        CAPTURE(keep);
        alone(0, in_of(4), keep);
        alone(1, in_of(3), std::min<int64_t>(keep, 3));
        alone(2, in_of(1), keep % 2);
    }
    // rounds of the three sequences at once
    const auto together = [&](std::vector<Segment> segs, std::vector<int64_t> keep) {
        std::vector<TensorMap> parts;
        for (const Segment& s : segs)
            parts.push_back(in_of(s.tokens));
        TensorMap in, got;
        for (const auto& [name, t] : parts[0]) {
            std::vector<HostTensor> rows;
            for (const TensorMap& p : parts)
                rows.push_back(p.at(name));
            in[name] = xs::concat_rows(rows);
        }
        spec->run_segments(0, segs, in, got, {});
        int64_t row = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            CAPTURE(i);
            const auto s = static_cast<size_t>(segs[i].sequence);
            TensorMap want, mine;
            const int64_t base = plain[s]->num_cached();
            plain[s]->run(parts[i], want);
            for (const char* name : Layer::kOutputs)
                mine[name] = xs::rows_of(got.at(name), row, segs[i].tokens);
            CHECK(session::outputs_close(mine, want, env));
            row += segs[i].tokens;
            if (keep[i] < segs[i].tokens) {
                spec->use(segs[i].sequence);
                spec->truncate(base + keep[i]);
                plain[s]->truncate(base);
                if (keep[i] > 0) plain[s]->run(Layer::head(parts[i], keep[i]), want);
            }
        }
    };
    together({{0, 3}, {1, 1}, {2, 4}}, {1, 1, 2});
    together({{2, 2}, {0, 4}, {1, 3}}, {2, 0, 3});
    together({{1, 4}, {2, 1}, {0, 2}}, {4, 0, 2});
    for (int k = 0; k < 3; ++k)
        together({{1, 1}, {0, 1}, {2, 1}}, {1, k % 2, 1});
    alone(0, in_of(4), 2);
    // a prefill chunk after a cut: the cut's rows first, then the chunk (a lead to a multiple of 64, whole chunks, a
    // tail)
    alone(0, in_of(300), 300);
    alone(1, in_of(3), 1);
    // a snapshot of sequence 1 while a cut's row waits, restored after more rounds
    spec->use(1);
    const StateSnapshot snap = spec->save_state(0), plain_snap = plain[1]->save_state(0);
    const int64_t at = spec->num_cached();
    alone(1, in_of(4), 4);
    alone(1, in_of(2), 1);
    spec->use(1);
    spec->truncate(at + 4);
    spec->restore_state(0, snap);
    plain[1]->restore_state(0, plain_snap);
    CHECK(spec->num_cached() == at);
    CHECK(plain[1]->num_cached() == at);
    alone(1, in_of(3), 3);
    alone(1, in_of(130), 130);
}

// The same steps on two sessions of one layer that differ only in how a backend runs them (the SYCL session's short
// steps in one launch or in three, backend option gdn_core): speculative rounds of 1, 2 and 3 rows cut back at every
// count, a prefill chunk after a cut, decode steps after it; every output of one within the tolerance of the other's.
template <class Layer = GdnLayer>
inline void same_steps(const session::Env& env, const session::Env& other, int64_t dk) {
    CAPTURE(dk);
    const Layer layer(0, true, dk, 32);
    const Graph* programs[] = {&layer.graph};
    const auto a = env.compile(programs, layer.weights, 4, 1);
    const auto b = other.compile(programs, layer.weights, 4, 1);
    TensorRng rng(static_cast<uint32_t>(91 + dk));
    const auto both = [&](int64_t rows, int64_t keep) {
        CAPTURE(rows);
        CAPTURE(keep);
        const TensorMap in = Layer::inputs(rng, rows, dk, 32);
        TensorMap got, want;
        const int64_t base = a->num_cached();
        a->run(in, got);
        b->run(in, want);
        CHECK(session::outputs_close(got, want, env));
        if (keep < rows) {
            a->truncate(base + keep);
            b->truncate(base + keep);
        }
        CHECK(a->num_cached() == b->num_cached());
    };
    both(37, 37);
    for (const int64_t rows : {1, 2, 3}) {
        for (int64_t keep = 0; keep <= rows; ++keep) both(rows, keep);
    }
    both(3, 1);
    both(70, 70);  // the cut's row first, then the chunk
    both(1, 1);
    both(2, 0);
    both(1, 1);
}

}  // namespace xs::test::gdn

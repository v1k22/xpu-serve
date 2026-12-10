#pragma once

// Backend-agnostic cases for sessions of several programs (Backend::compile over a list of graphs): state slots shared
// by label, KvRead, truncate inside a short step (SessionOptions::rewind_tokens) for KV, conv and recurrent state, and
// runs asked for some of their outputs.
// Each backend's test file runs them with its own tolerance.

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <vector>

#include "backend_test_util.h"
#include "recurrent_ops_cases.h"
#include "reference_ops.h"
#include "util/error.h"

namespace xs::test::session {

using graph::Graph;
using graph::kT;
using graph::Value;

struct Env {
    std::function<std::unique_ptr<Session>(std::span<const Graph* const>, const WeightStore&, int64_t rewind_tokens,
                                           int64_t sequences)>
        compile;
    double atol = 1e-5;
    double rtol = 1e-5;
};

// One layer of each kind of state: a causal conv, a gated delta rule and attention over a KV cache (within a sliding
// window, when given one), each fed from its own inputs.
struct HybridLayer {
    static constexpr int64_t kChannels = 24, kKernel = 4, kHk = 2, kHv = 4, kDk = 32, kDv = 16, kHkv = 2, kD = 32;
    static constexpr const char* kOutputs[] = {"conv", "gdn", "attn"};
    MemoryWeights weights;
    Graph graph;

    // `segments`: the graph allows them (Graph::allow_segments). `dk`: the gated delta rule's key width (64 and 128 take
    // the GPU's lanes kernel); `d`: attention's head width (a TurboQuant cache takes multiples of 128).
    explicit HybridLayer(int64_t window = 0, bool segments = false, int64_t dk = kDk, int64_t d = kD) {
        TensorRng rng(41);
        if (segments) graph.allow_segments();
        weights.add("conv_w", rng.uniform(DType::BF16, {kChannels, kKernel}));
        const int conv = graph.add_conv_slot(kChannels, kKernel, "conv");
        graph.output("conv", graph.causal_conv(conv, graph.input("x", DType::F32, {kT, kChannels}),
                                               graph.weight(weights, "conv_w")));
        const int gdn = graph.add_recurrent_slot(kHv, dk, kDv, "gdn");
        graph.output("gdn", graph.gated_delta(gdn, graph.input("q", DType::F32, {kT, kHk, dk}),
                                              graph.input("k", DType::F32, {kT, kHk, dk}),
                                              graph.input("v", DType::F32, {kT, kHv, kDv}),
                                              graph.input("g", DType::F32, {kT, kHv}),
                                              graph.input("beta", DType::F32, {kT, kHv}), 1e-6f));
        const int kv = graph.add_kv_slot(kHkv, d, window, "attn");
        const auto [k_all, v_all] =
            graph.kv_cache(kv, graph.input("ak", DType::F32, {kT, kHkv, d}), graph.input("av", DType::F32, {kT, kHkv, d}));
        graph::AttentionAttrs attrs{0.2f};
        attrs.sliding_window = window;
        graph.output("attn", graph.attention(graph.input("aq", DType::F32, {kT, 2 * kHkv, d}), k_all, v_all, attrs));
        graph.validate();
    }

    // `tokens` rows of every input.
    static TensorMap inputs(TensorRng& rng, int64_t tokens, int64_t dk = kDk, int64_t d = kD) {
        TensorMap in;
        in["x"] = rng.uniform(DType::F32, {tokens, kChannels});
        in["q"] = rng.uniform(DType::F32, {tokens, kHk, dk});
        in["k"] = rng.uniform(DType::F32, {tokens, kHk, dk});
        in["v"] = rng.uniform(DType::F32, {tokens, kHv, kDv});
        HostTensor g = rng.uniform(DType::F32, {tokens, kHv}, 0.5f), beta = rng.uniform(DType::F32, {tokens, kHv}, 0.5f);
        for (int64_t i = 0; i < g.numel(); ++i) {
            g.data<float>()[i] -= 0.6f;     // log decay in [-1.1, -0.1]
            beta.data<float>()[i] += 0.5f;  // beta in [0, 1]
        }
        in["g"] = std::move(g);
        in["beta"] = std::move(beta);
        in["ak"] = rng.uniform(DType::F32, {tokens, kHkv, d});
        in["av"] = rng.uniform(DType::F32, {tokens, kHkv, d});
        in["aq"] = rng.uniform(DType::F32, {tokens, 2 * kHkv, d});
        return in;
    }

    // The first `n` rows of every input.
    static TensorMap head(const TensorMap& in, int64_t n) {
        TensorMap out;
        for (const auto& [name, t] : in) {
            const Tensor64 all = to_f64(t);
            Dims shape = t.shape();
            shape[0] = n;
            const auto row = static_cast<size_t>(all.numel() / t.dim(0));
            out[name] = HostTensor::from_vector(
                DType::F32, shape, std::vector<float>(all.data.begin(), all.data.begin() + static_cast<long>(row * n)));
        }
        return out;
    }
};

// HybridLayer's attention alone (a session without conv or recurrent state), with the same inputs of attention.
struct AttentionLayer {
    static constexpr const char* kOutputs[] = {"attn"};
    MemoryWeights weights;
    Graph graph;

    // As HybridLayer's; `dk` is of no use here.
    explicit AttentionLayer(int64_t window = 0, bool segments = false, int64_t /*dk*/ = HybridLayer::kDk,
                            int64_t d = HybridLayer::kD) {
        constexpr int64_t kHkv = HybridLayer::kHkv;
        if (segments) graph.allow_segments();
        const int kv = graph.add_kv_slot(kHkv, d, window, "attn");
        const Value ak = graph.input("ak", DType::F32, {kT, kHkv, d});
        const auto [k_all, v_all] = graph.kv_cache(kv, ak, graph.input("av", DType::F32, {kT, kHkv, d}));
        graph::AttentionAttrs attrs{0.2f};
        attrs.sliding_window = window;
        graph.output("attn", graph.attention(graph.input("aq", DType::F32, {kT, 2 * kHkv, d}), k_all, v_all, attrs));
        graph.validate();
    }

    // HybridLayer's inputs of attention (the same draws as theirs).
    static TensorMap inputs(TensorRng& rng, int64_t tokens, int64_t dk = HybridLayer::kDk,
                            int64_t d = HybridLayer::kD) {
        TensorMap all = HybridLayer::inputs(rng, tokens, dk, d), in;
        for (const char* name : {"ak", "av", "aq"}) in[name] = std::move(all.at(name));
        return in;
    }
    static TensorMap head(const TensorMap& in, int64_t n) { return HybridLayer::head(in, n); }
};

// Every output `b` holds, in `a` too.
inline bool outputs_close(const TensorMap& a, const TensorMap& b, const Env& env) {
    bool ok = true;
    for (const auto& [name, want] : b) {
        CAPTURE(name);
        const bool close = all_close(a.at(name), want, env.atol, env.rtol);
        CHECK(close);
        ok = ok && close;
    }
    return ok;
}

// A run asked for some outputs returns just those, with a full run's values, and advances every state slot all the
// same (what follows agrees with a session that asked for everything); a name the program lacks is refused.
inline void requested_outputs(const Env& env) {
    const HybridLayer layer;
    const Graph* programs[] = {&layer.graph};
    TensorRng rng(43);
    const TensorMap first = HybridLayer::inputs(rng, 3), second = HybridLayer::inputs(rng, 2);
    const auto full = env.compile(programs, layer.weights, 0, 1);
    const auto some = env.compile(programs, layer.weights, 0, 1);
    TensorMap want, got;
    full->run(0, first, want);
    const std::string only[] = {"attn"};
    some->run(0, first, got, only);
    CHECK(got.size() == 1);
    CHECK(all_close(got.at("attn"), want.at("attn"), env.atol, env.rtol));
    full->run(0, second, want);
    some->run(0, second, got);
    CHECK(got.size() == 3);
    outputs_close(got, want, env);
    const std::string missing[] = {"attn", "nope"};
    CHECK_THROWS_AS(some->run(0, second, got, missing), Error);
    CHECK(some->num_cached() == 5);  // the refusal ran nothing

    // An output nothing else reads (a row's argmax beside its scores) is not computed unless asked for, and equals
    // the full run's when it is.
    MemoryWeights w;
    w.add("w", rng.uniform(DType::F32, {40, 64}));
    Graph g;
    const Value scores = g.matmul(g.input("x", DType::F32, {kT, 64}), g.weight(w, "w"));
    g.output("scores", scores);
    g.output("argmax", g.reshape(g.topk(scores, 1).second, {kT}));
    const Graph* heads[] = {&g};
    const auto session = env.compile(heads, w, 0, 1);
    const TensorMap in{{"x", rng.uniform(DType::F32, {4, 64})}};
    TensorMap all, one;
    session->run(0, in, all);
    const std::string top[] = {"argmax"};
    session->run(0, in, one, top);
    CHECK(one.size() == 1);
    CHECK(to_ints(one.at("argmax")) == to_ints(all.at("argmax")));
    const std::string values[] = {"scores"};
    one.clear();
    session->run(0, in, one, values);
    CHECK(one.size() == 1);
    CHECK(all_close(one.at("scores"), all.at("scores"), 0, 0));
}

// After a step of up to rewind_tokens tokens, truncating to any count inside it and continuing gives what a session
// that never ran the dropped tokens gives; counts it cannot rebuild are refused and change nothing.
template <class Layer = HybridLayer>
inline void truncate_inside_step(const Env& env) {
    const Layer layer;
    const Graph* programs[] = {&layer.graph};
    TensorRng rng(42);
    const TensorMap prefix = Layer::inputs(rng, 5), step = Layer::inputs(rng, 3),
                    next = Layer::inputs(rng, 2);
    for (const int64_t keep : {0, 1, 2, 3}) {
        CAPTURE(keep);
        const auto spec = env.compile(programs, layer.weights, 4, 1);
        const auto plain = env.compile(programs, layer.weights, 0, 1);
        TensorMap out, want;
        spec->run(prefix, out);
        plain->run(prefix, want);
        CHECK_THROWS_AS(spec->truncate(4), xs::Error);  // the prefix (5 tokens) is longer than rewind_tokens
        spec->run(step, out);
        spec->truncate(5 + keep);
        CHECK(spec->num_cached() == 5 + keep);
        if (keep > 0) plain->run(Layer::head(step, keep), want);
        spec->run(next, out);
        plain->run(next, want);
        outputs_close(out, want, env);
        // The last step started at 5 + keep: below that is refused, and the refusal leaves every slot as it was.
        CHECK_THROWS_AS(spec->truncate(4 + keep), xs::Error);
        CHECK(spec->num_cached() == 7 + keep);
        const TensorMap after = Layer::inputs(rng, 1);
        spec->run(after, out);
        plain->run(after, want);
        outputs_close(out, want, env);
    }
    // Without rewind_tokens a step is kept or dropped whole: no count inside it.
    const auto plain = env.compile(programs, layer.weights, 0, 1);
    TensorMap out;
    plain->run(prefix, out);
    plain->run(step, out);
    CHECK_THROWS_AS(plain->truncate(6), xs::Error);
    CHECK(plain->num_cached() == 8);
    plain->truncate(0);
    CHECK(plain->num_cached() == 0);
}

// The last step can be undone whole, whatever its size and without rewind_tokens: what follows is what a session
// that never ran it gives. Once undone, the step before it cannot be (its state is gone).
template <class Layer = HybridLayer>
inline void undo_last_step(const Env& env) {
    const Layer layer;
    const Graph* programs[] = {&layer.graph};
    TensorRng rng(43);
    const TensorMap prefix = Layer::inputs(rng, 5), first = Layer::inputs(rng, 6),
                    second = Layer::inputs(rng, 3), third = Layer::inputs(rng, 4);
    const auto session = env.compile(programs, layer.weights, 0, 1);
    const auto plain = env.compile(programs, layer.weights, 0, 1);
    TensorMap out, want;
    session->run(prefix, out);
    plain->run(prefix, want);
    // Three tails after one prefix, each read from the prefix's state.
    for (const TensorMap* tail : {&first, &second, &third}) {
        session->run(*tail, out);
        const auto fresh = env.compile(programs, layer.weights, 0, 1);
        TensorMap prefix_out;
        fresh->run(prefix, prefix_out);
        fresh->run(*tail, want);
        outputs_close(out, want, env);
        session->truncate(5);
        CHECK(session->num_cached() == 5);
        session->truncate(5);  // already there: nothing to do
    }
    CHECK_THROWS_AS(session->truncate(3), xs::Error);  // inside the prefix
    CHECK(session->num_cached() == 5);
    // Two steps on, only the last can go.
    session->run(first, out);
    session->run(second, out);
    CHECK_THROWS_AS(session->truncate(5), xs::Error);
    session->truncate(11);
    session->run(third, out);
    plain->run(first, want);
    plain->run(third, want);
    outputs_close(out, want, env);
}

// A KV slot with a sliding window beside conv and recurrent state, which rule out cutting the sequence back before
// its last step: a backend may then keep only the window's keys. Over many steps, far past a few windows, with
// steps undone whole and cut inside, attention gives what it gives over every token kept.
template <class Layer = HybridLayer>
inline void windowed_slot(const Env& env) {
    const int64_t window = 6;
    const Layer layer(window);
    const Graph* programs[] = {&layer.graph};
    TensorRng rng(45);
    const auto session = env.compile(programs, layer.weights, 4, 1);
    ref::AttentionSpec spec;
    spec.scale = 0.2;
    spec.sliding_window = window;
    std::vector<HostTensor> ks, vs;
    struct Step {
        int64_t tokens;
        int64_t keep;  // of the step, after it ran: all, none (undone whole) or a count inside it
    };
    int64_t cached = 0;
    for (const Step& s : {Step{5, 5}, Step{1, 1},  Step{1, 1},  Step{9, 9}, Step{3, 0}, Step{3, 3}, Step{1, 1},
                          Step{4, 2}, Step{1, 1},  Step{20, 20}, Step{1, 1}, Step{2, 1}, Step{7, 7}, Step{1, 0},
                          Step{1, 1}, Step{30, 30}, Step{4, 3},  Step{1, 1}, Step{1, 1}, Step{12, 0}, Step{2, 2}}) {
        CAPTURE(cached);
        CAPTURE(s.tokens);
        const TensorMap in = Layer::inputs(rng, s.tokens);
        TensorMap out;
        session->run(in, out);
        ks.push_back(in.at("ak").clone());
        vs.push_back(in.at("av").clone());
        CHECK(all_close(out.at("attn"),
                        ref::attention(to_f64(in.at("aq")), recurrent::concat_rows(ks), recurrent::concat_rows(vs), spec),
                        env.atol, env.rtol));
        if (s.keep < s.tokens) {
            session->truncate(cached + s.keep);
            ks.pop_back();
            vs.pop_back();
            if (s.keep > 0) {
                const TensorMap kept = Layer::head(in, s.keep);
                ks.push_back(kept.at("ak").clone());
                vs.push_back(kept.at("av").clone());
            }
        }
        cached += s.keep;
        CHECK(session->num_cached() == cached);
    }
    // before the last step: conv state cannot (a slot that keeps its window alone may hold what that needs, or not)
    if constexpr (std::is_same_v<Layer, HybridLayer>) CHECK_THROWS_AS(session->truncate(cached - 3), xs::Error);
    session->truncate(0);
    const TensorMap in = Layer::inputs(rng, 9);
    TensorMap out;
    session->run(in, out);
    CHECK(all_close(out.at("attn"), ref::attention(to_f64(in.at("aq")), to_f64(in.at("ak")), to_f64(in.at("av")), spec),
                    env.atol, env.rtol));
}

// Programs that name the same KV slot share it: two writers extend one sequence, a KvRead reader attends to all of it
// without appending, and a slot declared with two shapes is refused.
inline void shared_kv_slot(const Env& env) {
    constexpr int64_t kHkv = 2, kD = 32, kHq = 4;
    const auto writer = [&](int64_t head_dim) {
        auto g = std::make_unique<Graph>();
        const int slot = g->add_kv_slot(kHkv, head_dim, 0, "layer");
        const auto [k_all, v_all] = g->kv_cache(slot, g->input("k", DType::F32, {kT, kHkv, head_dim}),
                                                g->input("v", DType::F32, {kT, kHkv, head_dim}));
        g->output("out", g->attention(g->input("q", DType::F32, {kT, kHq, head_dim}), k_all, v_all,
                                      graph::AttentionAttrs{0.25f}));
        return g;
    };
    const auto reader = [&](int64_t head_dim) {
        auto g = std::make_unique<Graph>();
        const int slot = g->add_kv_slot(kHkv, head_dim, 0, "layer");
        const auto [k_all, v_all] = g->kv_read(slot);
        g->output("out", g->attention(g->input("q", DType::F32, {kT, kHq, head_dim}), k_all, v_all,
                                      graph::AttentionAttrs{0.25f}));
        return g;
    };
    const auto first = writer(kD), second = writer(kD), read = reader(kD);
    const Graph* programs[] = {first.get(), second.get(), read.get()};
    const auto session = env.compile(programs, MemoryWeights{}, 0, 1);
    TensorRng rng(43);
    std::vector<HostTensor> ks, vs;
    const auto write = [&](size_t program, int64_t tokens) {
        ks.push_back(rng.uniform(DType::F32, {tokens, kHkv, kD}));
        vs.push_back(rng.uniform(DType::F32, {tokens, kHkv, kD}));
        TensorMap out;
        session->run(program, {{"k", ks.back()}, {"v", vs.back()}, {"q", rng.uniform(DType::F32, {tokens, kHq, kD})}},
                     out);
    };
    const auto rows = [](const std::vector<HostTensor>& parts, int64_t n) {
        Tensor64 all;
        for (const HostTensor& p : parts) {
            const Tensor64 t = to_f64(p);
            if (all.shape.empty()) {
                all.shape = t.shape;
                all.shape[0] = 0;
            }
            all.shape[0] += t.shape[0];
            all.data.insert(all.data.end(), t.data.begin(), t.data.end());
        }
        all.data.resize(static_cast<size_t>(all.numel() / all.shape[0] * n));
        all.shape[0] = n;
        return all;
    };
    const auto check_reader = [&](int64_t len) {
        CAPTURE(len);
        const HostTensor q = rng.uniform(DType::F32, {1, kHq, kD});
        TensorMap out;
        session->run(2, {{"q", q}}, out);
        ref::AttentionSpec spec;
        spec.scale = 0.25;
        CHECK(all_close(out.at("out"), ref::attention(to_f64(q), rows(ks, len), rows(vs, len), spec), env.atol,
                        env.rtol));
        CHECK(session->num_cached(2) == 0);  // a reader writes nothing
    };
    write(0, 3);
    write(1, 2);
    CHECK(session->num_cached(0) == 5);
    CHECK(session->num_cached(1) == 5);
    check_reader(5);
    session->truncate(1, 4);
    CHECK(session->num_cached(0) == 4);
    check_reader(4);
    session->reset();
    ks.clear();
    vs.clear();
    CHECK(session->num_cached(0) == 0);
    write(1, 2);
    check_reader(2);

    const auto wide = reader(2 * kD);
    const Graph* mismatched[] = {first.get(), wide.get()};
    CHECK_THROWS_AS(env.compile(mismatched, MemoryWeights{}, 0, 1), xs::Error);
}

// A graph whose runs take at least 16 tokens (Graph::min_tokens): a chain of matmuls over its T rows matches the
// reference at 16 and 40 tokens (the SYCL backend keeps the values between them in f16 then, as for a static shape),
// and a run of 15 is refused.
inline void min_tokens(const Env& env) {
    TensorRng rng(61);
    MemoryWeights w;
    w.add("w1", rng.uniform(DType::BF16, {96, 64}, 0.2f));
    w.add("w2", rng.uniform(DType::BF16, {32, 96}, 0.2f));
    w.add("shift", rng.uniform(DType::F32, {64}));
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 64});
    const Value h = g.matmul(g.add(x, g.weight(w, "shift")), g.weight(w, "w1"));
    g.output("out", g.matmul(g.mul(g.silu(h), h), g.weight(w, "w2")));
    g.set_min_tokens(16);
    const Graph* programs[] = {&g};
    const auto session = env.compile(programs, w, 0, 1);
    const Tensor64 w1 = to_f64(w.tensor("w1")), w2 = to_f64(w.tensor("w2")), shift = to_f64(w.tensor("shift"));
    for (const int64_t tokens : {int64_t{16}, int64_t{40}}) {
        CAPTURE(tokens);
        const HostTensor xs = rng.uniform(DType::F32, {tokens, 64});
        Tensor64 expected({tokens, 32});
        const Tensor64 x64 = to_f64(xs);
        for (int64_t t = 0; t < tokens; ++t) {
            std::vector<double> hv(96);
            for (int64_t j = 0; j < 96; ++j) {
                double acc = 0;
                for (int64_t c = 0; c < 64; ++c)
                    acc += (x64[t * 64 + c] + shift[c]) * w1[j * 64 + c];
                hv[static_cast<size_t>(j)] = acc / (1.0 + std::exp(-acc)) * acc;
            }
            for (int64_t o = 0; o < 32; ++o) {
                double acc = 0;
                for (int64_t j = 0; j < 96; ++j)
                    acc += hv[static_cast<size_t>(j)] * w2[o * 96 + j];
                expected[t * 32 + o] = acc;
            }
        }
        TensorMap out;
        session->run(0, {{"x", xs}}, out);
        CHECK(all_close(out.at("out"), expected, env.atol, env.rtol));
    }
    TensorMap out;
    CHECK_THROWS_WITH_AS(session->run(0, {{"x", rng.uniform(DType::F32, {15, 64})}}, out),
                         doctest::Contains("at least 16"), xs::Error);
}

// Buffers (graph.h): a writer program puts rows of its input into a buffer a part a run, a reader program takes
// windows of them (exact at f32, f16 storage at f16 precision); release_scratch empties it; a node that takes the
// label with another shape is refused. Planted: a window one row off.
inline void buffers(const Env& env) {
    const Dims shape{2, 10, 6};  // rows along axis 1
    auto writer = std::make_unique<Graph>();
    writer->output("written", writer->buffer_write("map", shape, 1, writer->input("x", DType::F32, {2, 4, 6}),
                                                   writer->input("place", DType::I32, {3})));
    auto reader = std::make_unique<Graph>();
    reader->output("rows", reader->buffer_read("map", shape, 1, 5, reader->input("at", DType::I32, {1})));
    auto other = std::make_unique<Graph>();
    other->output("rows", other->buffer_read("map", {2, 12, 6}, 1, 5, other->input("at", DType::I32, {1})));
    const Graph* programs[] = {writer.get(), reader.get(), other.get()};
    const auto session = env.compile(programs, MemoryWeights{}, 0, 1);
    const auto ints = [](std::vector<int32_t> v) {
        const auto n = static_cast<int64_t>(v.size());
        return HostTensor::from_vector(DType::I32, {n}, std::move(v));
    };
    const auto window = [](const Tensor64& all, int64_t at, int64_t rows) {  // rows [at, at + rows) along axis 1
        Tensor64 w({2, rows, 6});
        for (int64_t o = 0; o < 2; ++o) {
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t e = 0; e < 6; ++e)
                    w[(o * rows + r) * 6 + e] = all[(o * 10 + at + r) * 6 + e];
            }
        }
        return w;
    };
    Tensor64 all(shape);
    TensorRng rng(53);
    for (const auto& [from, count, at] : {std::tuple{1, 3, 0}, std::tuple{0, 4, 3}, std::tuple{0, 3, 7}}) {
        const HostTensor x = rng.uniform(DType::F32, {2, 4, 6});
        TensorMap out;
        session->run(0, {{"x", x}, {"place", ints({from, count, at})}}, out);
        const Tensor64 x64 = to_f64(x);
        for (int64_t o = 0; o < 2; ++o) {
            for (int64_t r = 0; r < count; ++r) {
                for (int64_t e = 0; e < 6; ++e)
                    all[(o * 10 + at + r) * 6 + e] = x64[(o * 4 + from + r) * 6 + e];
            }
        }
    }
    for (const int32_t at : {0, 3, 5}) {
        CAPTURE(at);
        TensorMap out;
        session->run(1, {{"at", ints({at})}}, out);
        CHECK(all_close(out.at("rows"), window(all, at, 5), env.atol, env.rtol));
        if (at == 3) CHECK_FALSE(all_close(out.at("rows"), window(all, 4, 5), env.atol, env.rtol));  // planted
    }
    TensorMap out;
    CHECK_THROWS_AS(session->run(2, {{"at", ints({0})}}, out), xs::Error);
    session->release_scratch();
    session->run(1, {{"at", ints({2})}}, out);
    CHECK(all_close(out.at("rows"), Tensor64({2, 5, 6}), env.atol, env.rtol));  // a new buffer: zeros
}

// Row-indexed buffers (BufferScatter / BufferGather): exact f32 storage even in f16 sessions, dropped negative rows,
// survival across release_scratch and sequence switches, segmented scatter/gather across sequences, aligned (width % 4
// == 0) and unaligned widths.
inline void row_buffers(const Env& env) {
    for (const int64_t width : {16, 10}) {
        CAPTURE(width);
        const Dims shape{12, width};
        auto writer = std::make_unique<Graph>();
        writer->allow_segments();
        const Value wx = writer->input("x", DType::F32, {kT, width});
        const Value wr = writer->input("rows", DType::I32, {kT});
        writer->buffer_scatter("ring", shape, wx, wr);
        writer->output("echo", wx);  // segmented output with kT first; BufferScatter is not an output
        writer->validate();

        auto reader = std::make_unique<Graph>();
        reader->allow_segments();
        const Value rr = reader->input("rows", DType::I32, {kT});
        reader->output("out", reader->buffer_gather("ring", shape, rr));
        reader->validate();

        auto static_rw = std::make_unique<Graph>();
        const Value sr = static_rw->input("rows", DType::I32, {1});
        const Value sx = static_rw->input("x", DType::F32, {1, width});
        static_rw->output("written", static_rw->buffer_scatter("ring", shape, sx, sr));
        static_rw->validate();

        const Graph* programs[] = {writer.get(), reader.get(), static_rw.get()};
        const auto session = env.compile(programs, MemoryWeights{}, 0, 2);
        const auto ints = [](std::vector<int32_t> v) {
            const auto n = static_cast<int64_t>(v.size());
            return HostTensor::from_vector(DType::I32, {n}, std::move(v));
        };
        // Values with low mantissa bits that f16 would round: must come back bit-identical in f32.
        auto make_rows = [&](int64_t n, float base) {
            std::vector<float> v(static_cast<size_t>(n * width));
            for (int64_t i = 0; i < n * width; ++i) {
                v[static_cast<size_t>(i)] = base + static_cast<float>(i) * 1.0001234e-4f + 0.1234567f;
            }
            return HostTensor::from_vector(DType::F32, {n, width}, std::move(v));
        };
        std::vector<float> expected(static_cast<size_t>(12 * width), 0.0f);
        auto record = [&](const HostTensor& x, const std::vector<int32_t>& rows) {
            for (size_t r = 0; r < rows.size(); ++r) {
                if (rows[r] < 0) continue;
                std::copy_n(x.data<float>() + static_cast<int64_t>(r) * width, width,
                            expected.data() + static_cast<int64_t>(rows[r]) * width);
            }
        };

        // Scatter with some negative (dropped) indices, on sequence 0.
        const HostTensor batch1 = make_rows(4, 1.0f);
        const std::vector<int32_t> idx1{2, -1, 5, 0};
        TensorMap out;
        session->run(0, {{"x", batch1}, {"rows", ints(idx1)}}, out);
        record(batch1, idx1);

        // Static R = 1 scatter on sequence 1 (session-wide buffer survives use()).
        session->use(1);
        const HostTensor one = make_rows(1, 3.0f);
        session->run(2, {{"x", one}, {"rows", ints({9})}}, out);
        CHECK(out.at("written").data<int32_t>()[0] == 0);
        record(one, {9});

        // Release scratch: persistent row-indexed buffer MUST survive intact.
        session->release_scratch();

        // Segmented scatter across sequence 0 and sequence 1 (overwrite slot 5, write 7 and 11, drop -1).
        const HostTensor batch2 = make_rows(4, 5.0f);
        const std::vector<int32_t> idx2{7, -1, 5, 11};
        const Segment segs[] = {{0, 2}, {1, 2}};
        session->run_segments(0, segs, {{"x", batch2}, {"rows", ints(idx2)}}, out, {});
        record(batch2, idx2);

        // Segmented gather of written, overwritten, untouched (0), and cross-sequence slots: exact bit match.
        const std::vector<int32_t> query{0, 2, 3, 5, 7, 9, 11};
        const Segment qsegs[] = {{0, 4}, {1, 3}};
        session->run_segments(1, qsegs, {{"rows", ints(query)}}, out, {});
        const HostTensor& got = out.at("out");
        REQUIRE(got.shape() == Dims{static_cast<int64_t>(query.size()), width});
        for (size_t r = 0; r < query.size(); ++r) {
            const float* g = got.data<float>() + static_cast<int64_t>(r) * width;
            const float* e = expected.data() + static_cast<int64_t>(query[r]) * width;
            CHECK(std::memcmp(g, e, static_cast<size_t>(width) * sizeof(float)) == 0);
        }
    }
}

// Attention after a cache (AttentionAttrs::after_cache): a writer keys a prefix into a slot once, a reader attends to
// that prefix and its step's own keys, every key visible, run again and again over the same prefix (a denoising
// loop's flow steps) and over two sequences' prefixes; with a bias over the cache's rows; and causal over the step's
// own keys (SmolVLA's action tokens: query i sees the cache and the step's keys 0 to i), with and without the bias.
// Steps of `tokens` and 13 more (and of 1): past 128 at head_dim 128 the SYCL backend's long kernel takes them at f16.
// Planted: the step's keys left out, causal over everything, the step's keys all visible.
inline void after_cache(const Env& env, int64_t d = 64, int64_t tokens0 = 70) {
    constexpr int64_t kHkv = 4, kHq = 4;
    auto writer = std::make_unique<Graph>();
    {
        const int slot = writer->add_kv_slot(kHkv, d, 0, "prefix");
        const auto [k_all, v_all] = writer->kv_cache(slot, writer->input("k", DType::F32, {kT, kHkv, d}),
                                                      writer->input("v", DType::F32, {kT, kHkv, d}));
        writer->output("out", writer->attention(writer->input("q", DType::F32, {kT, kHq, d}), k_all, v_all,
                                                graph::AttentionAttrs{0.125f}));
    }
    const auto reader = [&](bool bias, bool causal) {
        auto g = std::make_unique<Graph>();
        const int slot = g->add_kv_slot(kHkv, d, 0, "prefix");
        const auto [k_cache, v_cache] = g->kv_read(slot);
        graph::AttentionAttrs a{0.125f};
        a.causal = causal;
        a.after_cache = true;
        const Value cache_bias = bias ? g->input("bias", DType::F32, {graph::kL}) : Value{};
        g->output("out", g->attention_after_cache(g->input("q", DType::F32, {kT, kHq, d}), k_cache, v_cache,
                                                  g->input("k", DType::F32, {kT, kHkv, d}),
                                                  g->input("v", DType::F32, {kT, kHkv, d}), cache_bias, a));
        return g;
    };
    const auto plain = reader(false, false), biased = reader(true, false);
    const auto causal_plain = reader(false, true), causal_biased = reader(true, true);
    const Graph* programs[] = {writer.get(), plain.get(), biased.get(), causal_plain.get(), causal_biased.get()};
    const auto session = env.compile(programs, MemoryWeights{}, 0, 2);
    TensorRng rng(47);
    const auto join = [](const HostTensor& a, const HostTensor& b) {
        Tensor64 all = to_f64(a);
        const Tensor64 t = to_f64(b);
        all.shape[0] += t.shape[0];
        all.data.insert(all.data.end(), t.data.begin(), t.data.end());
        return all;
    };
    std::vector<std::pair<HostTensor, HostTensor>> prefixes;
    for (const int64_t len : {int64_t{37}, int64_t{5}}) {  // a prefix a sequence
        session->use(static_cast<int64_t>(prefixes.size()));
        prefixes.emplace_back(rng.uniform(DType::F32, {len, kHkv, d}), rng.uniform(DType::F32, {len, kHkv, d}));
        TensorMap out;
        session->run(0, {{"k", prefixes.back().first}, {"v", prefixes.back().second},
                         {"q", rng.uniform(DType::F32, {len, kHq, d})}}, out);
    }
    for (int step = 0; step < 3; ++step) {
        for (int64_t seq = 0; seq < 2; ++seq) {
            for (const int program : {1, 2, 3, 4}) {
                const bool bias = program % 2 == 0, causal_step = program >= 3;
                CAPTURE(step);
                CAPTURE(seq);
                CAPTURE(bias);
                CAPTURE(causal_step);
                session->use(seq);
                const auto& [pk, pv] = prefixes[static_cast<size_t>(seq)];
                const int64_t tokens = step == 2 ? 1 : tokens0 + 13 * step;
                const HostTensor q = rng.uniform(DType::F32, {tokens, kHq, d});
                const HostTensor k = rng.uniform(DType::F32, {tokens, kHkv, d});
                const HostTensor v = rng.uniform(DType::F32, {tokens, kHkv, d});
                TensorMap in{{"q", q}, {"k", k}, {"v", v}};
                ref::AttentionSpec spec;
                spec.scale = 0.125;
                spec.causal = causal_step;  // the queries sit at the last positions: the cache's keys all visible
                if (bias) {
                    std::vector<float> b(static_cast<size_t>(pk.dim(0)), 0.0f);
                    for (size_t i = 0; i < b.size(); i += 3) b[i] = -std::numeric_limits<float>::infinity();
                    b[1] = 0.75f;
                    in["bias"] = make_tensor(DType::F32, {pk.dim(0)}, b);
                    spec.key_bias.assign(b.begin(), b.end());
                    spec.key_bias.resize(static_cast<size_t>(pk.dim(0) + tokens), 0.0);
                }
                TensorMap out;
                session->run(program, in, out);
                CHECK(session->num_cached(0) == pk.dim(0));  // the reader appends nothing
                const Tensor64 ref_out = ref::attention(to_f64(q), join(pk, k), join(pv, v), spec);
                CHECK(all_close(out.at("out"), ref_out, env.atol, env.rtol));
                if (causal_step && step == 0) {
                    ref::AttentionSpec every = spec;  // planted: every step key visible
                    every.causal = false;
                    CHECK_FALSE(all_close(out.at("out"), ref::attention(to_f64(q), join(pk, k), join(pv, v), every),
                                          env.atol, env.rtol));
                }
                if (!bias && !causal_step && step == 0) {
                    ref::AttentionSpec cache_only = spec;  // planted: the step's own keys left out
                    CHECK_FALSE(all_close(out.at("out"), ref::attention(to_f64(q), to_f64(pk), to_f64(pv), cache_only),
                                          env.atol, env.rtol));
                    ref::AttentionSpec causal = spec;  // planted: causal over the prefix and the step
                    causal.causal = true;
                    CHECK_FALSE(all_close(out.at("out"), ref::attention(to_f64(q), join(pk, k), join(pv, v), causal),
                                          env.atol, env.rtol));
                }
            }
        }
    }
}

// Three sequences of one session, each with its conv, recurrent and KV state, run in turns: each gives what a session
// of its own gives over the same steps; reset and truncate touch the current one alone.
template <class Layer = HybridLayer>
inline void sequences(const Env& env) {
    const Layer layer(6);
    const Graph* programs[] = {&layer.graph};
    const auto shared = env.compile(programs, layer.weights, 0, 3);
    TensorRng rng(9);
    std::vector<std::unique_ptr<Session>> alone;
    for (int s = 0; s < 3; ++s) alone.push_back(env.compile(programs, layer.weights, 0, 1));
    const std::vector<std::pair<int, int64_t>> turns = {{0, 5}, {1, 3}, {0, 1}, {2, 7}, {1, 1}, {0, 2}, {2, 1}, {1, 4}};
    for (const auto& [s, tokens] : turns) {
        CAPTURE(s);
        const TensorMap in = Layer::inputs(rng, tokens);
        TensorMap got, want;
        shared->use(s);
        shared->run(in, got);
        alone[static_cast<size_t>(s)]->run(in, want);
        CHECK(outputs_close(got, want, env));
        CHECK(shared->num_cached() == alone[static_cast<size_t>(s)]->num_cached());
    }
    // A reset of sequence 1 leaves 0 and 2 as they were.
    shared->use(1);
    shared->reset();
    CHECK(shared->num_cached() == 0);
    shared->use(2);
    CHECK(shared->num_cached() == 8);
    const TensorMap in = Layer::inputs(rng, 2);
    TensorMap got, want;
    shared->run(in, got);
    alone[2]->run(in, want);
    CHECK(outputs_close(got, want, env));
    CHECK_THROWS_AS(shared->use(3), xs::Error);
}

// Steps of several sequences at once (Session::run_segments), between steps of one: each segment gives what a session
// of its own gives over the same steps, its rows in the segments' order; the current sequence stays current; a step
// that fails leaves every sequence as it was; a program that does not allow segments, and a sequence twice, are
// refused. `d`: attention's head width (128 for a TurboQuant cache).
template <class Layer = HybridLayer>
inline void segments(const Env& env, int64_t d = HybridLayer::kD) {
    const Layer layer(6, true, 64, d);
    const Graph* programs[] = {&layer.graph};
    const auto shared = env.compile(programs, layer.weights, 0, 3);
    TensorRng rng(13);
    std::vector<std::unique_ptr<Session>> alone;
    for (int s = 0; s < 3; ++s) alone.push_back(env.compile(programs, layer.weights, 0, 1));
    // One sequence's step; `segments` empty: several, in that order.
    const auto step = [&](std::vector<Segment> segs) {
        CAPTURE(segs.size());
        std::vector<TensorMap> parts;
        TensorMap want_all;
        for (const Segment& s : segs) {
            parts.push_back(Layer::inputs(rng, s.tokens, 64, d));
            TensorMap want;
            alone[static_cast<size_t>(s.sequence)]->run(parts.back(), want);
            for (const char* name : Layer::kOutputs) {
                want_all[name] = want_all.count(name) == 0 ? want.at(name)
                                                           : concat_rows(std::vector{want_all.at(name), want.at(name)});
            }
        }
        TensorMap in, got;
        for (const auto& [name, t] : parts[0]) {
            std::vector<HostTensor> rows;
            for (const TensorMap& p : parts) rows.push_back(p.at(name));
            in[name] = concat_rows(rows);
        }
        if (segs.size() == 1) {
            shared->use(segs[0].sequence);
            shared->run(in, got);
        } else {
            const int64_t current = shared->current_sequence();
            shared->run_segments(0, segs, in, got, {});
            CHECK(shared->current_sequence() == current);
        }
        CHECK(outputs_close(got, want_all, env));
        for (const Segment& s : segs) {
            shared->use(s.sequence);
            CHECK(shared->num_cached() == alone[static_cast<size_t>(s.sequence)]->num_cached());
        }
    };
    step({{0, 5}});
    step({{1, 3}});
    step({{2, 9}});
    shared->use(1);
    step({{0, 1}, {2, 1}, {1, 1}});
    step({{2, 1}, {0, 2}});
    step({{1, 4}});
    for (int k = 0; k < 4; ++k) step({{1, 1}, {0, 1}, {2, 1}});

    // A step whose second segment fails: the first one's sequence is as it was, the next step agrees.
    shared->use(0);
    const TensorMap in = Layer::inputs(rng, 2, 64, d);
    TensorMap got;
    const Segment bad[] = {{2, 1}, {7, 1}};
    CHECK_THROWS_AS(shared->run_segments(0, bad, in, got, {}), xs::Error);
    CHECK(shared->current_sequence() == 0);
    step({{2, 1}, {1, 1}});
    const Segment twice[] = {{1, 1}, {1, 1}};
    CHECK_THROWS_AS(shared->run_segments(0, twice, in, got, {}), xs::Error);

    const Layer plain(6, false, 64, d);
    const Graph* plain_programs[] = {&plain.graph};
    const auto refused = env.compile(plain_programs, plain.weights, 0, 2);
    const Segment two[] = {{0, 1}, {1, 1}};
    CHECK_THROWS_AS(refused->run_segments(0, two, in, got, {}), xs::Error);
}

// A run's inputs and outputs on their way between the host and a device, whatever their size (the SYCL backend stages
// small ones through pinned host memory it reuses run after run, and copies large ones directly): runs of a stateful
// program over two sequences in turns and as one step of both, and of a wide stateless one, of sizes on both sides of
// that, between runs of a program whose step fails at an op after its inputs went up. Every run gives what a session
// of its own gives over the same steps, and each run's outputs are its own, unchanged by the runs after it.
inline void staging(const Env& env) {
    const HybridLayer layer(0, true, 64);
    Graph wide;  // y = 2x over 4096 columns: 16 KiB a row, a few rows small and hundreds of them large
    wide.output("y", wide.scale(wide.input("x", DType::F32, {kT, 4096}), 2.0f));
    Graph writer, failing;  // a buffer, and a program that reads it at another shape: it fails at that op
    writer.output("written", writer.buffer_write("map", {2, 10, 6}, 1, writer.input("x", DType::F32, {2, 4, 6}),
                                                 writer.input("place", DType::I32, {3})));
    failing.output("rows", failing.buffer_read("map", {2, 12, 6}, 1, 5, failing.input("at", DType::I32, {1})));
    const Graph* programs[] = {&layer.graph, &wide, &writer, &failing};
    const auto shared = env.compile(programs, layer.weights, 0, 2);
    const Graph* one[] = {&layer.graph};
    std::vector<std::unique_ptr<Session>> alone;
    for (int s = 0; s < 2; ++s)
        alone.push_back(env.compile(one, layer.weights, 0, 1));
    TensorRng rng(17);
    const auto ints = [](std::vector<int32_t> v) {
        const auto n = static_cast<int64_t>(v.size());
        return HostTensor::from_vector(DType::I32, {n}, std::move(v));
    };
    // One sequence's step, or several as one (run_segments), against the sessions of their own.
    const auto step = [&](std::vector<Segment> segs) {
        CAPTURE(segs.size());
        CAPTURE(segs[0].tokens);
        std::vector<TensorMap> parts;
        TensorMap want_all;
        for (const Segment& s : segs) {
            parts.push_back(HybridLayer::inputs(rng, s.tokens, 64));
            TensorMap want;
            alone[static_cast<size_t>(s.sequence)]->run(parts.back(), want);
            for (const char* name : HybridLayer::kOutputs) {
                want_all[name] = want_all.count(name) == 0 ? want.at(name)
                                                           : concat_rows(std::vector{want_all.at(name), want.at(name)});
            }
        }
        TensorMap in, got;
        for (const auto& [name, t] : parts[0]) {
            std::vector<HostTensor> rows;
            for (const TensorMap& p : parts)
                rows.push_back(p.at(name));
            in[name] = concat_rows(rows);
        }
        if (segs.size() == 1) {
            shared->use(segs[0].sequence);
            shared->run(0, in, got, {});
        } else {
            shared->run_segments(0, segs, in, got, {});
        }
        CHECK(outputs_close(got, want_all, env));
        return got;
    };
    const auto twice = [&](int64_t rows) {
        CAPTURE(rows);
        const HostTensor x = rng.uniform(DType::F32, {rows, 4096});
        TensorMap out;
        shared->run(1, {{"x", x}}, out, {});
        Tensor64 want = to_f64(x);
        for (double& v : want.data)
            v *= 2;
        CHECK(all_close(out.at("y"), want, 0, 0));
    };
    const auto fails = [&] {  // the buffer written, then read at another shape
        TensorMap out;
        shared->run(2, {{"x", rng.uniform(DType::F32, {2, 4, 6})}, {"place", ints({0, 4, 3})}}, out, {});
        CHECK_THROWS_AS(shared->run(3, {{"at", ints({0})}}, out, {}), xs::Error);
    };

    const TensorMap first = step({{0, 5}});
    TensorMap kept;
    for (const auto& [name, t] : first)
        kept[name] = t.clone();
    twice(300);
    step({{1, 1}});
    fails();
    step({{1, 3}});
    twice(1);
    twice(3);
    step({{0, 700}});
    step({{0, 2}, {1, 1}});
    fails();
    twice(2);
    step({{0, 1}});
    step({{1, 1}, {0, 1}});
    step({{1, 1}});
    for (const auto& [name, t] : kept) {
        CAPTURE(name);
        CHECK(std::memcmp(first.at(name).raw(), t.raw(), t.nbytes()) == 0);
    }
}

// A snapshot of a sequence's state (Session::save_state) taken past the sliding window, and restored after steps that
// went far past it again (one of them cut back): what follows is what a session that never ran those steps gives, and
// a second restore after more steps too. With a KV slot that keeps every key, restoring a snapshot whose tokens the
// slot no longer holds is refused and changes nothing.
template <class Layer = HybridLayer>
inline void state_snapshot(const Env& env, int64_t d = HybridLayer::kD) {
    const Layer layer(6, false, 64, d);
    const Graph* programs[] = {&layer.graph};
    const auto session = env.compile(programs, layer.weights, 4, 1);
    TensorRng rng(5);
    const TensorMap prefix = Layer::inputs(rng, 9, 64, d);
    TensorMap out;
    session->run(prefix, out);
    const StateSnapshot snapshot = session->save_state(0);
    CHECK(snapshot.tokens == 9);
    for (int restore = 0; restore < 2; ++restore) {
        CAPTURE(restore);
        for (const int64_t t : {5, 8, 3}) session->run(Layer::inputs(rng, t, 64, d), out);
        session->truncate(session->num_cached() - 2);
        session->restore_state(0, snapshot);
        CHECK(session->num_cached() == 9);
        const auto plain = env.compile(programs, layer.weights, 0, 1);
        TensorMap want;
        plain->run(prefix, want);
        for (const int64_t t : {2, 7, 1}) {
            const TensorMap next = Layer::inputs(rng, t, 64, d);
            session->run(next, out);
            plain->run(next, want);
            CHECK(outputs_close(out, want, env));
        }
    }

    const Layer full(0, false, 64, d);  // its KV slot keeps every key
    const Graph* full_programs[] = {&full.graph};
    const auto cut = env.compile(full_programs, full.weights, 0, 1);
    cut->run(prefix, out);
    const StateSnapshot early = cut->save_state(0);
    cut->run(Layer::inputs(rng, 4, 64, d), out);
    cut->truncate(0);
    CHECK_THROWS_AS(cut->restore_state(0, early), xs::Error);
    CHECK(cut->num_cached() == 0);
}

// A sequence that takes another's prefix (Session::copy_prefix, then restore_state of the snapshot the other took
// there) goes on as a session that ran that prefix itself, whatever it held before; the other goes on unchanged, past
// the snapshot. With a sliding window (`window`) shorter than the prefix and without one. Copying from the current
// sequence, or more tokens than the source holds, is refused.
template <class Layer = HybridLayer>
inline void copy_prefix(const Env& env, int64_t window, int64_t d = HybridLayer::kD) {
    const Layer layer(window, false, 64, d);
    const Graph* programs[] = {&layer.graph};
    const auto session = env.compile(programs, layer.weights, 0, 2);
    TensorRng rng(17);
    const TensorMap prefix = Layer::inputs(rng, 9, 64, d), more = Layer::inputs(rng, 4, 64, d);
    TensorMap out;
    session->use(0);
    session->run(prefix, out);
    const StateSnapshot snapshot = session->save_state(0);
    session->run(more, out);
    session->use(1);
    session->run(Layer::inputs(rng, 3, 64, d), out);
    CHECK_THROWS_AS(session->copy_prefix(0, 1, 2), xs::Error);
    CHECK_THROWS_AS(session->copy_prefix(0, 0, 14), xs::Error);
    session->copy_prefix(0, 0, 9);
    session->restore_state(0, snapshot);
    CHECK(session->num_cached() == 9);
    const auto own = env.compile(programs, layer.weights, 0, 1);
    const auto source = env.compile(programs, layer.weights, 0, 1);
    TensorMap want;
    own->run(prefix, want);
    source->run(prefix, want);
    source->run(more, want);
    for (const int64_t t : {2, 7, 1}) {
        const TensorMap next = Layer::inputs(rng, t, 64, d), other = Layer::inputs(rng, t, 64, d);
        session->use(1);
        session->run(next, out);
        own->run(next, want);
        CHECK(outputs_close(out, want, env));
        session->use(0);
        session->run(other, out);
        source->run(other, want);
        CHECK(outputs_close(out, want, env));
    }
}

// Speculative rounds of several sequences at once: a step of segments of up to rewind_tokens tokens each, then each
// sequence cut back inside its own segment (truncate with it selected), gives each sequence what a session of its own
// gives over the same steps and cuts; a cut that keeps nothing of the step and one that keeps all of it included.
template <class Layer = HybridLayer>
inline void segments_truncate(const Env& env, int64_t d = HybridLayer::kD) {
    const Layer layer(6, true, 64, d);
    const Graph* programs[] = {&layer.graph};
    const auto shared = env.compile(programs, layer.weights, 4, 3);
    std::vector<std::unique_ptr<Session>> alone;
    for (int s = 0; s < 3; ++s) alone.push_back(env.compile(programs, layer.weights, 4, 1));
    TensorRng rng(29);
    for (int s = 0; s < 3; ++s) {
        const TensorMap in = Layer::inputs(rng, 2 + 3 * s, 64, d);
        TensorMap got, want;
        shared->use(s);
        shared->run(in, got);
        alone[static_cast<size_t>(s)]->run(in, want);
    }
    // One step of `segs`, then each sequence keeps the first `keep` tokens of its segment.
    const auto round = [&](std::vector<Segment> segs, std::vector<int64_t> keep) {
        CAPTURE(segs.size());
        std::vector<TensorMap> parts;
        for (const Segment& s : segs) parts.push_back(Layer::inputs(rng, s.tokens, 64, d));
        TensorMap in, got;
        for (const auto& [name, t] : parts[0]) {
            std::vector<HostTensor> rows;
            for (const TensorMap& p : parts) rows.push_back(p.at(name));
            in[name] = concat_rows(rows);
        }
        shared->run_segments(0, segs, in, got, {});
        int64_t row = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            CAPTURE(i);
            Session& own = *alone[static_cast<size_t>(segs[i].sequence)];
            TensorMap want, mine;
            own.run(parts[i], want);
            for (const char* name : Layer::kOutputs) mine[name] = rows_of(got.at(name), row, segs[i].tokens);
            CHECK(outputs_close(mine, want, env));
            row += segs[i].tokens;
            shared->use(segs[i].sequence);
            const int64_t start = shared->num_cached() - segs[i].tokens;
            shared->truncate(start + keep[i]);
            own.truncate(start + keep[i]);
            CHECK(shared->num_cached() == own.num_cached());
        }
    };
    round({{0, 3}, {1, 1}, {2, 4}}, {1, 1, 2});
    round({{2, 2}, {0, 4}, {1, 3}}, {2, 0, 3});
    round({{1, 4}, {2, 1}}, {4, 1});
    for (int k = 0; k < 3; ++k) round({{1, 1}, {0, 1}, {2, 1}}, {1, 1, 1});
}

}  // namespace xs::test::session

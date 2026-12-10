#include <doctest/doctest.h>

#include <functional>

#include "graph/graph.h"
#include "util/error.h"

using namespace xs;
using namespace xs::graph;

namespace {
class FakeWeights final : public WeightStore {
public:
    void add(const std::string& name, DType dtype, Dims shape) { views_[name] = TensorView{dtype, std::move(shape), nullptr}; }
    const TensorView* find(const std::string& name) const override {
        auto it = views_.find(name);
        return it == views_.end() ? nullptr : &it->second;
    }
    std::vector<std::string> names() const override { return {}; }

private:
    std::map<std::string, TensorView> views_;
};
}  // namespace

TEST_CASE("shape inference through a small attention block") {
    FakeWeights w;
    w.add("embed", DType::BF16, {100, 16});
    w.add("q", DType::BF16, {32, 16});
    w.add("k", DType::BF16, {8, 16});
    Graph g;
    Graph::Scope layer(g, "layers.0");
    const Value ids = g.input("token_ids", DType::I32, {kT});
    const Value pos = g.input("positions", DType::I32, {kT});
    const Value h = g.gather(g.weight(w, "embed"), ids);
    CHECK(g.type(h).shape == Dims{kT, 16});
    const Value q = g.reshape(g.matmul(h, g.weight(w, "q")), {kT, 4, 8});
    const Value k = g.reshape(g.matmul(h, g.weight(w, "k")), {kT, 1, 8});
    const Value inv = g.constant(HostTensor(DType::F32, {4}));
    const Value qr = g.rope(q, pos, inv);
    const int slot = g.add_kv_slot(1, 8, 0, "layers.0");
    const auto [ka, va] = g.kv_cache(slot, g.rope(k, pos, inv), k);
    CHECK(g.type(ka).shape == Dims{kL, 1, 8});
    const Value o = g.attention(qr, ka, va, AttentionAttrs{});
    CHECK(g.type(o).shape == Dims{kT, 4, 8});
    const Value last = g.slice(g.reshape(o, {kT, 32}), 0, -1);
    CHECK(g.type(last).shape == Dims{1, 32});
    g.output("out", last);
    CHECK_NOTHROW(g.validate());
    CHECK(g.node(q).label.rfind("layers.0.", 0) == 0);
    CHECK(g.weight(w, "embed") == Value{2, 0});  // weights are deduplicated
}

TEST_CASE("misuse is refused with a named error") {
    FakeWeights w;
    w.add("q", DType::BF16, {32, 16});
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 12});
    CHECK_THROWS_AS(g.matmul(x, g.weight(w, "q")), xs::Error);
    CHECK_THROWS_AS(g.reshape(x, {kT, 5}), xs::Error);
    CHECK_THROWS_AS(g.slice(x, 0, 0, 2), xs::Error);  // symbolic axis: only "last n"
    CHECK_THROWS_AS(g.input("x", DType::F32, {kT}), xs::Error);
    CHECK_THROWS_AS(g.weight(w, "missing"), xs::Error);
    const int slot = g.add_kv_slot(1, 12, 0, "s");
    (void)slot;
    g.output("x", x);
    CHECK_THROWS_AS(g.validate(), xs::Error);  // slot never appended
}

TEST_CASE("mixture-of-experts ops: shapes and refusals") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 16});
    const Value probs = g.softmax(x);
    CHECK(g.type(probs).shape == (xs::Dims{kT, 16}));
    const auto [values, indices] = g.topk(probs, 4);
    CHECK(g.type(values).shape == (xs::Dims{kT, 4}));
    CHECK(g.type(indices).dtype == DType::I32);
    CHECK(g.type(g.reduce_sum(values, 1)).shape == (xs::Dims{kT}));
    CHECK(g.type(g.div(values, g.reshape(g.reduce_sum(values, 1), {kT, 1}))).shape == (xs::Dims{kT, 4}));
    FakeWeights w;
    w.add("experts", DType::F32, {6, 24, 16});
    const Value up = g.expert_matmul(x, g.weight(w, "experts"), indices);
    CHECK(g.type(up).shape == (xs::Dims{kT, 4, 24}));
    CHECK_THROWS_AS(g.topk(probs, 17), xs::Error);                    // k larger than the axis
    CHECK_THROWS_AS(g.reduce_sum(x, 2), xs::Error);                   // no such axis
    CHECK_THROWS_AS(g.expert_matmul(up, g.weight(w, "experts"), indices), xs::Error);  // inner dims 24 vs 16
}

TEST_CASE("attention that is not causal takes a window only over a step's rows: its own, or a cache") {
    Graph g;
    const Value q = g.input("q", DType::F32, {kT, 4, 8});
    const Value k = g.input("k", DType::F32, {kT, 1, 8});
    const AttentionAttrs window{1.0f, 16, 0.0f, false};
    const auto [ka, va] = g.kv_cache(g.add_kv_slot(1, 8, 16, "block"), k, k);
    CHECK(g.type(g.attention(q, ka, va, window)).shape == (xs::Dims{kT, 4, 8}));
    CHECK(g.type(g.attention(q, k, k, window)).shape == (xs::Dims{kT, 4, 8}));
    const Value fixed = g.input("fixed", DType::F32, {3, 4, 8});
    CHECK_THROWS_AS(g.attention(fixed, ka, va, window), xs::Error);
    CHECK_THROWS_AS(g.attention(q, g.input("kf", DType::F32, {3, 1, 8}), g.input("vf", DType::F32, {3, 1, 8}), window),
                    xs::Error);
}

TEST_CASE("attention within blocks takes non-causal operands of one static length, a multiple of the block") {
    Graph g;
    AttentionAttrs attrs;
    attrs.causal = false;
    attrs.block = 16;
    const Value q = g.input("q", DType::F32, {48, 4, 8});
    const Value k = g.input("k", DType::F32, {48, 2, 8});
    CHECK(g.type(g.attention(q, k, k, attrs)).shape == (xs::Dims{48, 4, 8}));
    const Value longer = g.input("longer", DType::F32, {64, 2, 8});
    CHECK_THROWS_AS(g.attention(q, longer, longer, attrs), xs::Error);  // as many keys as queries
    attrs.block = 20;
    CHECK_THROWS_AS(g.attention(q, k, k, attrs), xs::Error);  // 48 tokens are no whole number of blocks
    attrs.block = 16;
    attrs.causal = true;
    CHECK_THROWS_AS(g.attention(q, k, k, attrs), xs::Error);
}

TEST_CASE("attention in groups takes the step's own q, k and v and an i32 group per token") {
    Graph g;
    AttentionAttrs attrs;
    attrs.causal = false;
    attrs.grouped = true;
    const Value q = g.input("q", DType::F32, {kT, 4, 8});
    const Value k = g.input("k", DType::F32, {kT, 2, 8});
    const Value groups = g.input("groups", DType::I32, {kT});
    const Value out = g.attention_in_groups(q, k, k, groups, attrs);
    CHECK(g.type(out).shape == (xs::Dims{kT, 4, 8}));
    CHECK(g.node(out).inputs.size() == 4);
    CHECK(std::get<AttentionAttrs>(g.node(out).attrs).grouped);
    CHECK_THROWS_AS(g.attention(q, k, k, attrs), xs::Error);  // groups only through attention_in_groups
    CHECK_THROWS_AS(g.attention(q, k, k, g.input("bias", DType::F32, {kT}), attrs), xs::Error);
    CHECK_THROWS_AS(g.attention_in_groups(q, k, k, g.input("f", DType::F32, {kT}), attrs), xs::Error);
    CHECK_THROWS_AS(g.attention_in_groups(q, k, k, g.input("g2", DType::I32, {kT, 1}), attrs), xs::Error);
    const auto [ka, va] = g.kv_cache(g.add_kv_slot(2, 8, 0, "cache"), k, k);
    CHECK_THROWS_AS(g.attention_in_groups(q, ka, va, groups, attrs), xs::Error);  // keys of a cache
    AttentionAttrs other = attrs;
    other.sliding_window = 4;
    CHECK_THROWS_AS(g.attention_in_groups(q, k, k, groups, other), xs::Error);
    other = attrs;
    other.causal = true;
    CHECK_THROWS_AS(g.attention_in_groups(q, k, k, groups, other), xs::Error);
    other = attrs;
    other.grouped = false;
    CHECK_THROWS_AS(g.attention_in_groups(q, k, k, groups, other), xs::Error);
}

TEST_CASE("prev_row keeps the shape; float rows only") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 3, 5});
    CHECK(g.type(g.prev_row(x)).shape == (xs::Dims{kT, 3, 5}));
    CHECK_THROWS_AS(g.prev_row(g.input("ids", DType::I32, {kT})), xs::Error);
}

TEST_CASE("mhc_route: pre, post [T, S] and mix [T, S, S] from [T, 2S + S^2]; stream_mix mixes [P, S] by [S, D]") {
    Graph g;
    const Value z = g.input("z", DType::F32, {kT, 8});
    const xs::graph::MhcMaps maps = g.mhc_route(z, g.input("b", DType::F32, {8}), 2, 20);
    CHECK(g.type(maps.pre).shape == (xs::Dims{kT, 2}));
    CHECK(g.type(maps.post).shape == (xs::Dims{kT, 2}));
    CHECK(g.type(maps.mix).shape == (xs::Dims{kT, 2, 2}));
    CHECK(g.type(g.mhc_route(g.input("z4", DType::F32, {kT, 24}), Value{}, 4, 1).mix).shape == (xs::Dims{kT, 4, 4}));
    CHECK_THROWS_AS(g.mhc_route(z, Value{}, 3, 20), xs::Error);                             // 3 streams take 15
    CHECK_THROWS_AS(g.mhc_route(z, Value{}, 2, 0), xs::Error);                              // no iteration
    CHECK_THROWS_AS(g.mhc_route(z, g.input("b6", DType::F32, {6}), 2, 20), xs::Error);      // a bias of another width
    const Value m = g.input("m", DType::F32, {kT, 2, 2});
    const Value x = g.input("x", DType::F32, {kT, 2, 16});
    CHECK(g.type(g.stream_mix(m, x)).shape == (xs::Dims{kT, 2, 16}));
    const Value pre = g.input("pre", DType::F32, {kT, 1, 2});
    CHECK(g.type(g.stream_mix(pre, x)).shape == (xs::Dims{kT, 1, 16}));
    const Value a = g.input("a", DType::F32, {kT, 2});
    const Value y = g.input("y", DType::F32, {kT, 16});
    CHECK(g.type(g.stream_mix(m, x, a, y)).shape == (xs::Dims{kT, 2, 16}));
    CHECK_THROWS_AS(g.stream_mix(g.input("m3", DType::F32, {kT, 2, 3}), x), xs::Error);   // S differs
    CHECK_THROWS_AS(g.stream_mix(g.input("m4", DType::F32, {4, 2, 2}), x), xs::Error);    // leading dims differ
    CHECK_THROWS_AS(g.stream_mix(m, x, a, g.input("y8", DType::F32, {kT, 8})), xs::Error);  // y of another width
    CHECK_THROWS_AS(g.stream_mix(pre, x, a, y), xs::Error);                                  // a of another P
}

TEST_CASE("conv2d output size: stride, padding per side, dilation; groups must divide both channel counts") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 1, 128, 100});
    xs::graph::Conv2dAttrs s2;
    s2.stride_h = s2.stride_w = 2;
    s2.pad_top = s2.pad_bottom = s2.pad_left = s2.pad_right = 1;
    const Value w = g.constant(xs::HostTensor(DType::F32, {480, 1, 3, 3}));
    CHECK(g.type(g.conv2d(x, w, Value{}, s2)).shape == (xs::Dims{kT, 480, 64, 50}));
    xs::graph::Conv2dAttrs causal;
    causal.dilation_w = 3;
    causal.pad_left = 18;
    const Value line = g.input("line", DType::F32, {2, 6, 1, 50});
    CHECK(g.type(g.conv2d(line, g.constant(xs::HostTensor(DType::F32, {4, 6, 1, 7})), Value{}, causal)).shape ==
          (xs::Dims{2, 4, 1, 50}));
    xs::graph::Conv2dAttrs grouped;
    grouped.groups = 4;
    CHECK_THROWS_AS(g.conv2d(line, g.constant(xs::HostTensor(DType::F32, {4, 6, 1, 7})), Value{}, grouped), xs::Error);
    CHECK_THROWS_AS(g.conv2d(x, w, g.constant(xs::HostTensor(DType::F32, {3})), s2), xs::Error);  // bias of 3
}

TEST_CASE("sign matmul: one word of signs per 32 columns, a scale per row") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 64});
    const Value signs = g.constant(xs::HostTensor(DType::I32, {10, 2}));
    const Value scales = g.constant(xs::HostTensor(DType::F32, {10}));
    CHECK(g.type(g.sign_matmul(x, signs, scales)).shape == (xs::Dims{kT, 10}));
    CHECK_THROWS_AS(g.sign_matmul(x, g.constant(xs::HostTensor(DType::I32, {10, 3})), scales), xs::Error);  // 96 columns
    CHECK_THROWS_AS(g.sign_matmul(x, signs, g.constant(xs::HostTensor(DType::F32, {9}))), xs::Error);       // 9 scales
    CHECK_THROWS_AS(g.sign_matmul(x, g.constant(xs::HostTensor(DType::F32, {10, 2})), scales), xs::Error);  // float signs
}

TEST_CASE("causal attention with a relative bias takes a bias per head by distance and a sink per head") {
    Graph g;
    const int slot = g.add_kv_slot(2, 32, 0, "kv");
    const Value k = g.input("k", DType::F32, {kT, 2, 32});
    const auto [ka, va] = g.kv_cache(slot, k, k);
    const Value q = g.input("q", DType::F32, {kT, 4, 32});
    const Value rel = g.input("rel", DType::F32, {kT, 4, 16});
    const Value sink = g.input("sink", DType::F32, {kT, 4});
    graph::AttentionAttrs attrs;
    attrs.rel_extent = 16;
    const Value out = g.attention_relative(q, ka, va, rel, sink, attrs);
    CHECK(g.type(out).shape == (Dims{kT, 4, 32}));
    CHECK(g.node(out).inputs.size() == 5);
    CHECK(std::get<graph::AttentionAttrs>(g.node(out).attrs).rel_extent == 16);
    CHECK_THROWS_AS(g.attention(q, ka, va, attrs), xs::Error);  // the bias only through attention_relative
    CHECK_THROWS_AS(g.attention_relative(q, ka, va, g.input("r2", DType::F32, {kT, 4, 8}), sink, attrs), xs::Error);
    CHECK_THROWS_AS(g.attention_relative(q, ka, va, rel, g.input("s2", DType::F32, {kT, 2}), attrs), xs::Error);
    graph::AttentionAttrs other = attrs;
    other.causal = false;
    CHECK_THROWS_AS(g.attention_relative(q, ka, va, rel, sink, other), xs::Error);
    other = attrs;
    other.softcap = 30.0f;
    CHECK_THROWS_AS(g.attention_relative(q, ka, va, rel, sink, other), xs::Error);
    other = attrs;
    other.rel_extent = 0;
    CHECK_THROWS_AS(g.attention_relative(q, ka, va, rel, sink, other), xs::Error);
}

TEST_CASE("snake keeps the shape and takes one alpha and beta per channel of a static axis") {
    FakeWeights w;
    w.add("a", DType::F32, {4});
    w.add("b", DType::F32, {4});
    w.add("a5", DType::F32, {5});
    Graph g;
    const Value x = g.input("x", DType::F32, {1, 4, 1, kT});
    CHECK(g.type(g.snake(x, g.weight(w, "a"), g.weight(w, "b"), 1)).shape == (Dims{1, 4, 1, kT}));
    CHECK_THROWS_AS(g.snake(x, g.weight(w, "a5"), g.weight(w, "b"), 1), xs::Error);
    CHECK_THROWS_AS(g.snake(x, g.weight(w, "a"), g.weight(w, "b"), 3), xs::Error);  // a symbolic axis
    CHECK_THROWS_AS(g.snake(x, g.weight(w, "a"), g.weight(w, "b"), 4), xs::Error);
}

TEST_CASE("l2_clip keeps the shape; dynamic_conv takes taps per token and group over a conv slot") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 3, 16});
    CHECK(g.type(g.l2_clip(x, 2.0f)).shape == (Dims{kT, 3, 16}));
    CHECK_THROWS_AS(g.l2_clip(x, 0.0f), xs::Error);

    const int slot = g.add_conv_slot(48, 4, "conv");
    const Value c = g.input("c", DType::F32, {kT, 48});
    const Value w = g.input("w", DType::F32, {4, 48});
    const Value taps = g.input("taps", DType::F32, {kT, 6, 4});
    CHECK(g.type(g.dynamic_conv(slot, c, w, taps)).shape == (Dims{kT, 48}));
    g.output("out", g.dynamic_conv(slot, c, w, taps));
    CHECK_THROWS_AS(g.validate(), xs::Error);  // the slot is used twice
    const int other = g.add_conv_slot(48, 4, "other");
    CHECK_THROWS_AS(g.dynamic_conv(other, c, g.input("w2", DType::F32, {48, 4}), taps), xs::Error);  // w is [K, C]
    CHECK_THROWS_AS(g.dynamic_conv(other, c, w, g.input("t2", DType::F32, {kT, 5, 4})), xs::Error);  // 5 groups of 48
    CHECK_THROWS_AS(g.dynamic_conv(other, c, w, g.input("t3", DType::F32, {kT, 6, 3})), xs::Error);
}

TEST_CASE("an anchored window is for attention that is not causal, over a cache") {
    Graph g;
    const int slot = g.add_kv_slot(2, 32, 0, "kv");
    const Value k = g.input("k", DType::F32, {kT, 2, 32});
    const auto [ka, va] = g.kv_cache(slot, k, k);
    const Value q = g.input("q", DType::F32, {kT, 4, 32});
    graph::AttentionAttrs attrs;
    attrs.causal = false;
    attrs.sliding_window = 8;
    attrs.anchored = true;
    CHECK(g.type(g.attention(q, ka, va, attrs)).shape == (Dims{kT, 4, 32}));
    graph::AttentionAttrs other = attrs;
    other.causal = true;
    CHECK_THROWS_AS(g.attention(q, ka, va, other), xs::Error);
    other = attrs;
    other.sliding_window = 0;
    CHECK_THROWS_AS(g.attention(q, ka, va, other), xs::Error);
    CHECK_THROWS_AS(g.attention(q, k, k, attrs), xs::Error);  // the step's own keys: no cache to anchor in
}

TEST_CASE("sparse attention takes the rows' positions on several axes from a cache, with an axis a frequency") {
    const auto build = [](Graph& g) {
        const auto [k, v] = g.kv_cache(g.add_kv_slot(2, 16, 0, "kv"), g.input("k", DType::F32, {kT, 2, 16}),
                                       g.input("v", DType::F32, {kT, 2, 16}));
        const auto [ik, iv] = g.kv_cache(g.add_kv_slot(1, 8, 0, "kv.indexer"), g.input("ik", DType::F32, {kT, 1, 8}),
                                         g.input("iv", DType::F32, {kT, 1, 8}));
        const Value rows = g.input("at", DType::F32, {kT, 1, 3});
        const Value at = g.kv_cache(g.add_kv_slot(1, 3, 0, "kv.indexer_at"), rows, rows).first;
        struct Parts {
            Value q, k, v, iq, ik, iv, norm, freq, at;
        };
        return Parts{g.input("q", DType::F32, {kT, 4, 16}),
                     k,
                     v,
                     g.input("iq", DType::F32, {kT, 2, 16}),
                     ik,
                     iv,
                     g.constant(HostTensor::from_vector(DType::F32, {16}, std::vector<float>(16, 1.0f))),
                     g.constant(HostTensor::from_vector(DType::F32, {4}, std::vector<float>(4, 0.5f))),
                     at};
    };
    SparseAttentionAttrs a;
    a.budget = 8;
    a.group = 4;
    a.rotary_dim = 8;
    const auto axes = [](Graph& g, std::vector<int32_t> v) {
        return g.constant(HostTensor::from_vector(DType::I32, {static_cast<int64_t>(v.size())}, v));
    };
    Graph g;
    g.allow_segments();
    const auto p = build(g);
    const Value out =
        g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a, p.at, axes(g, {0, 1, 2, 1}));
    CHECK(g.type(out).shape == (Dims{kT, 4, 16}));
    CHECK(g.node(out).inputs.size() == 10);
    g.output("out", out);
    g.validate();
    // Positions and their axes together; f32 [L, 1, axes]; every axis one of them.
    CHECK_THROWS_WITH_AS(g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a, p.at),
                         doctest::Contains("together"), xs::Error);
    CHECK_THROWS_WITH_AS(
        g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a, p.at, axes(g, {0, 1, 3, 1})),
        doctest::Contains("pair_axes[2] = 3 is not one of the 3 position axes"), xs::Error);
    CHECK_THROWS_AS(g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a, p.at, axes(g, {0, 1})),
                    xs::Error);
    CHECK_THROWS_AS(
        g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a, p.at, g.input("axes", DType::F32, {4})),
        xs::Error);
    CHECK_THROWS_AS(g.sparse_attention(p.q, p.k, p.v, p.iq, p.ik, p.iv, p.norm, p.freq, a,
                                       g.input("rows", DType::F32, {kT, 1, 3}), axes(g, {0, 1, 2, 1})),
                    xs::Error);  // the step's positions alone: a group's first row may be before the step
}

TEST_CASE("a graph that allows segments keeps its rows independent: what reads across them is refused by name") {
    FakeWeights w;
    w.add("embed", DType::BF16, {100, 16});
    w.add("q", DType::BF16, {32, 16});
    w.add("k", DType::BF16, {8, 16});
    w.add("out", DType::BF16, {100, 32});
    // A decode layer: embedding, causal attention over the cache it appends to, a conv, logits of every row. `bend`
    // changes one thing.
    const auto layer = [&](const std::function<Value(Graph&, Value h, Value ka, Value va)>& bend = {}) {
        Graph g;
        g.allow_segments();
        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value h = g.gather(g.weight(w, "embed"), ids);
        const Value q = g.reshape(g.matmul(h, g.weight(w, "q")), {kT, 4, 8});
        const Value k = g.reshape(g.matmul(h, g.weight(w, "k")), {kT, 1, 8});
        const auto [ka, va] = g.kv_cache(g.add_kv_slot(1, 8, 0, "attn"), k, k);
        const Value a = g.reshape(g.attention(q, ka, va, AttentionAttrs{0.5f}), {kT, 32});
        const Value c = g.causal_conv(g.add_conv_slot(32, 3, "conv"), a, g.constant(HostTensor(DType::F32, {32, 3})));
        g.output("logits", bend ? bend(g, h, ka, va) : g.matmul(c, g.weight(w, "out")));
        return g;
    };
    CHECK_NOTHROW(layer().validate());
    const auto refused = [&](const std::function<Value(Graph&, Value, Value, Value)>& bend, const char* why) {
        CAPTURE(why);
        CHECK_THROWS_WITH_AS(layer(bend).validate(), doctest::Contains(why), xs::Error);
    };
    refused([](Graph& g, Value h, Value, Value) { return g.prev_row(h); }, "it reads across the step's rows");
    refused([](Graph& g, Value h, Value, Value) { return g.slice(h, 0, -1); }, "along the token axis");
    refused([](Graph& g, Value h, Value, Value) { return g.reshape(g.reduce_sum(h, 0), {1, 16}); },
            "along the token axis");
    refused([](Graph& g, Value h, Value, Value) { return g.softmax(g.reshape(g.slice(h, 1, 0, 1), {kT})); },
            "does not reduce over the token axis");
    refused([](Graph& g, Value h, Value, Value) { return g.matmul(h, h); }, "token axis first");
    refused([](Graph& g, Value h, Value, Value) { return g.gather(h, g.input("rows", DType::I32, {kT})); },
            "no table of the step's rows");
    refused([](Graph& g, Value h, Value, Value) { return g.transpose(h, {1, 0}); }, "token axis first");
    refused(
        [](Graph& g, Value h, Value ka, Value) {
            (void)g.reshape(ka, {kL, 8});
            return h;
        },
        "only through attention");
    refused([](Graph& g, Value h, Value, Value) { return g.add(h, g.input("bias", DType::F32, {16})); },
            "inputs of a row a token");
    refused(
        [](Graph& g, Value h, Value ka, Value va) {
            AttentionAttrs a{0.5f};
            a.causal = false;
            return g.reshape(g.attention(g.reshape(h, {kT, 2, 8}), ka, va, a), {kT, 16});
        },
        "attends only causally");
    refused([](Graph& g, Value h, Value, Value) { return g.constant(HostTensor(DType::F32, {1, 16})); },
            "outputs of a row a token");
    // The same graphs without segments are fine.
    Graph g = layer([](Graph& g, Value h, Value, Value) { return g.slice(h, 0, -1); });
    CHECK(g.segmented());
    CHECK(g.rewritten([](Graph&, const Node&, Value v) { return v; }).segmented());
}

TEST_CASE("buffers: a static shape and axis a label, the rows read inside it; no buffer in a graph of segments") {
    const Dims shape{1, 8, 10, 4};
    Graph g;
    const Value at = g.input("at", DType::I32, {1});
    const Value place = g.input("place", DType::I32, {3});
    const Value rows = g.buffer_read("a", shape, 2, 6, at);
    CHECK(g.type(rows).shape == Dims{1, 8, 6, 4});
    CHECK(g.type(g.buffer_write("b", {1, 8, 20, 4}, 2, rows, place)).dtype == DType::I32);
    CHECK_THROWS_AS(g.buffer_read("a", shape, 2, 11, at), xs::Error);                // more rows than it has
    CHECK_THROWS_AS(g.buffer_read("a", {1, 8, kT, 4}, 2, 6, at), xs::Error);         // a symbolic dim
    CHECK_THROWS_AS(g.buffer_write("b", {1, 4, 20, 4}, 2, rows, place), xs::Error);  // x's channels differ
    CHECK_THROWS_AS(g.buffer_write("b", {1, 8, 20, 4}, 2, rows, at), xs::Error);     // place is [3] i32
    g.output("rows", rows);
    g.validate();
    g.output("other", g.buffer_read("a", {1, 8, 12, 4}, 2, 6, at));  // the label with another shape
    CHECK_THROWS_WITH_AS(g.validate(), doctest::Contains("buffer 'a'"), xs::Error);

    Graph seg;
    seg.allow_segments();
    const Value zero = seg.constant(HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{0}));
    seg.output("rows", seg.buffer_read("a", {4, 8}, 0, 2, zero));
    CHECK_THROWS_WITH_AS(seg.validate(), doctest::Contains("keeps no buffer"), xs::Error);
}

TEST_CASE("row-indexed buffers: scatter and gather with static or kT rows, allowed in segments when kT") {
    const Dims shape{16, 8};
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 8});
    const Value rows = g.input("rows", DType::I32, {kT});
    const Value one = g.input("one", DType::I32, {1});
    const Value gathered = g.buffer_gather("mtp.rows", shape, rows);
    CHECK(g.type(gathered).shape == Dims{kT, 8});
    CHECK(g.type(g.buffer_scatter("mtp.rows", shape, x, rows)).dtype == DType::I32);
    CHECK(g.type(g.buffer_gather("mtp.rows", shape, one)).shape == Dims{1, 8});
    CHECK_THROWS_AS(g.buffer_scatter("mtp.rows", shape, x, one), xs::Error);        // R mismatch
    CHECK_THROWS_AS(g.buffer_scatter("mtp.rows", {16, 4}, x, rows), xs::Error);     // width mismatch
    CHECK_THROWS_AS(g.buffer_gather("mtp.rows", {kT, 8}, rows), xs::Error);         // symbolic buffer shape
    CHECK_THROWS_AS(g.buffer_gather("mtp.rows", shape, x), xs::Error);              // non-i32 rows
    g.output("y", gathered);
    g.validate();

    // Mixing slice-addressed and row-indexed ops on one label is refused.
    g.output("bad", g.buffer_read("mtp.rows", shape, 0, 2, one));
    CHECK_THROWS_WITH_AS(g.validate(), doctest::Contains("buffer 'mtp.rows'"), xs::Error);

    // Allowed in segmented graphs when R is kT.
    Graph seg;
    seg.allow_segments();
    const Value sx = seg.input("x", DType::F32, {kT, 8});
    const Value srows = seg.input("rows", DType::I32, {kT});
    seg.buffer_scatter("ring", shape, sx, srows);
    seg.output("y", seg.buffer_gather("ring", shape, srows));
    seg.validate();

    // Static R in a segmented graph is refused.
    Graph bad_seg;
    bad_seg.allow_segments();
    const Value fixed = bad_seg.constant(HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{0}));
    bad_seg.output("y", bad_seg.buffer_gather("ring", shape, fixed));
    CHECK_THROWS_WITH_AS(bad_seg.validate(), doctest::Contains("one row per token"), xs::Error);
}

TEST_CASE("min_tokens: at least 1, kept by rewritten and extracted") {
    Graph g;
    const Value x = g.input("x", DType::F32, {kT, 4});
    g.output("y", g.silu(x));
    CHECK(g.min_tokens() == 1);
    CHECK_THROWS_AS(g.set_min_tokens(0), xs::Error);
    g.set_min_tokens(16);
    CHECK(g.rewritten([](Graph&, const Node&, Value v) { return v; }).min_tokens() == 16);
    CHECK(g.extracted(g.outputs()).min_tokens() == 16);
}

TEST_CASE("extracted: only what the outputs read, slots renumbered, weights retyped from a store") {
    FakeWeights w;
    w.add("embed", DType::BF16, {100, 16});
    w.add("a.q", DType::BF16, {16, 16});
    w.add("b.q", DType::BF16, {16, 16});
    Graph g;
    const Value ids = g.input("token_ids", DType::I32, {kT});
    const Value h = g.gather(g.weight(w, "embed"), ids);
    // Two layers, each a matmul and a KV slot; then an output past both.
    Value x = h;
    Value first_input;
    for (const char* layer : {"a", "b"}) {
        if (std::string(layer) == "b") first_input = x;
        const Value q = g.matmul(x, g.weight(w, std::string(layer) + ".q"));
        const int slot = g.add_kv_slot(2, 8, 0, layer);
        const auto [k, v] = g.kv_cache(slot, g.reshape(q, {kT, 2, 8}), g.reshape(q, {kT, 2, 8}));
        x = g.reshape(g.attention(g.reshape(q, {kT, 2, 8}), k, v, AttentionAttrs{}), {kT, 16});
    }
    g.output("out", x);

    // The input of layer b's matmul needs layer a alone: one slot, the first.
    FakeWeights packed;
    packed.add("embed", DType::BF16, {100, 16});
    packed.add("a.q", DType::Q4, {16, 16});
    const Graph cut = g.extracted({{"tap", first_input}}, &packed);
    CHECK_NOTHROW(cut.validate());
    REQUIRE(cut.kv_slots().size() == 1);
    CHECK(cut.kv_slots()[0].label == "a");
    CHECK(cut.outputs().size() == 1);
    CHECK(cut.outputs()[0].name == "tap");
    int weights = 0;
    for (const Node& n : cut.nodes()) {
        if (n.kind != OpKind::Weight) continue;
        ++weights;
        const std::string& name = std::get<WeightAttrs>(n.attrs).name;
        CHECK(name != "b.q");
        if (name == "a.q") CHECK(n.outputs[0].dtype == DType::Q4);
    }
    CHECK(weights == 2);
    CHECK(cut.nodes().size() < g.nodes().size());
    // The whole graph, as it was, without a store.
    const Graph whole = g.extracted({{"out", x}});
    CHECK(whole.nodes().size() == g.nodes().size());
    CHECK(whole.kv_slots().size() == 2);
    FakeWeights wrong;
    wrong.add("embed", DType::BF16, {100, 8});
    wrong.add("a.q", DType::BF16, {16, 16});
    CHECK_THROWS_WITH_AS(g.extracted({{"tap", first_input}}, &wrong), doctest::Contains("'embed' is stored as"), Error);
}

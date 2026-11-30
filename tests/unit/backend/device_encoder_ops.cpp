// Kernel contract for the ops vision encoders add (clamp, transpose, axial rope, non-causal attention) and for
// stateless sessions, on the GPU backend under test (XS_DEVICE_TEST_DEVICE).
#include <doctest/doctest.h>

#include <cmath>
#include <limits>
#include <string>

#include "device_test_support.h"
#include "mrope_cases.h"
#include "rows_cases.h"
#include "reference_ops.h"

using namespace xs;
using namespace xs::graph;
using xs::test::Tensor64;
using xs::test::to_f64;
namespace dev = xs::test::device;

namespace {

HostTensor run_out(const Graph& g, const TensorMap& inputs) {
    return dev::run(g, test::MemoryWeights{}, inputs).at("out");
}

std::vector<std::vector<int64_t>> pairs_of(const HostTensor& positions) {
    std::vector<std::vector<int64_t>> out;
    const std::vector<int64_t> flat = test::to_ints(positions);
    for (size_t i = 0; i < flat.size(); i += 2)
        out.push_back({flat[i], flat[i + 1]});
    return out;
}

}  // namespace

TEST_SUITE("device encoder ops" * doctest::skip(!dev::enabled())) {
    TEST_CASE("clamp with finite and infinite bounds") {
        test::TensorRng rng(11);
        const HostTensor x = rng.uniform(DType::F32, {4, 33}, 10.0f);
        constexpr float kInf = std::numeric_limits<float>::infinity();
        for (const auto& [lo, hi] : {std::pair{-2.5f, 3.0f}, std::pair{-kInf, 1.0f}, std::pair{-kInf, kInf}}) {
            CAPTURE(lo);
            CAPTURE(hi);
            Graph g;
            g.output("out", g.clamp(g.input("x", DType::F32, {kT, 33}), lo, hi));
            const HostTensor out = run_out(g, {{"x", x}});
            const Tensor64 expected =
                test::ref::map(to_f64(x), [lo, hi](double v) { return std::min<double>(std::max<double>(v, lo), hi); });
            CHECK(dev::close("clamp", out, expected, dev::tolerance({0, 0}, {0, 4.9e-4})));
        }
    }

    TEST_CASE("transpose with T moving, and a matmul against a transposed activation") {
        test::TensorRng rng(12);
        const HostTensor x = rng.uniform(DType::F32, {5, 3, 4});
        for (const std::vector<int>& perm : {std::vector<int>{1, 0, 2}, {2, 0, 1}, {0, 2, 1}}) {
            Graph g;
            g.output("out", g.transpose(g.input("x", DType::F32, {kT, 3, 4}), perm));
            CHECK(dev::close("transpose", run_out(g, {{"x", x}}), test::ref::transpose(to_f64(x), perm),
                             dev::tolerance({0, 0}, {0, 4.9e-4})));
        }
        // The pooling pattern of a vision encoder: out [P, D] = pool [P, T] @ h [T, D], spelled matmul(pool, h^T).
        const HostTensor pool = rng.uniform(DType::F32, {6, 9});
        const HostTensor h = rng.uniform(DType::F32, {9, 16});
        Graph g;
        const Value hv = g.input("h", DType::F32, {kT, 16});
        g.output("out", g.matmul(g.input("pool", DType::F32, {6, kT}), g.transpose(hv, {1, 0})));
        const HostTensor out = run_out(g, {{"pool", pool}, {"h", h}});
        const Tensor64 expected = test::ref::matmul(to_f64(pool), test::ref::transpose(to_f64(h), {1, 0}));
        CHECK(dev::close("pool_matmul", out, expected, dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3})));
    }

    TEST_CASE("axial rope rotates each section by its own positions") {
        test::TensorRng rng(13);
        const int64_t heads = 3, dim = 64;
        const HostTensor x = rng.uniform(DType::F32, {7, heads, dim});
        const HostTensor positions = rng.ints(DType::I32, {7, 2}, 0, 47);
        std::vector<float> inv_freq(dim / 4);
        for (size_t i = 0; i < inv_freq.size(); ++i)
            inv_freq[i] = std::pow(100.0f, -2.0f * static_cast<float>(i) / (dim / 2));
        Graph g;
        const Value freq = g.constant(test::make_tensor(DType::F32, {dim / 4}, inv_freq));
        g.output("out", g.rope(g.input("x", DType::F32, {kT, heads, dim}), g.input("pos", DType::I32, {kT, 2}), freq));
        const HostTensor out = run_out(g, {{"x", x}, {"pos", positions}});
        const std::vector<double> freq64(inv_freq.begin(), inv_freq.end());
        const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
        CHECK(dev::close("axial_rope", out, test::ref::axial_rope(to_f64(x), pairs_of(positions), freq64), tol));
        std::vector<std::vector<int64_t>> swapped = pairs_of(positions);
        for (auto& p : swapped)
            std::swap(p[0], p[1]);
        CHECK_FALSE(test::all_close(out, test::ref::axial_rope(to_f64(x), swapped, freq64), tol.atol, tol.rtol));
    }

    TEST_CASE("rows of several a token: attention and rope over [T, R, H, D] are over the T * R rows") {
        using namespace test::token_rows;
        test::TensorRng rng(16);
        const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
        const HostTensor q = rng.uniform(DType::F32, {kTokens, kRows, kHeads, kDim});
        const HostTensor k = rng.uniform(DType::F32, {kTokens, kRows, kKvHeads, kDim});
        const HostTensor v = rng.uniform(DType::F32, {kTokens, kRows, kKvHeads, kDim});
        const HostTensor out = run_out(attention_graph(0.6f), {{"q", q}, {"k", k}, {"v", v}});
        test::ref::AttentionSpec spec;
        spec.scale = 0.6;
        spec.causal = false;
        const Tensor64 expected = test::ref::attention(flat(to_f64(q)), flat(to_f64(k)), flat(to_f64(v)), spec);
        CHECK(dev::close("rows_attention", out.reshaped({kTokens * kRows, kHeads, kDim}), expected, tol));
        CHECK_FALSE(test::all_close(out, per_token(to_f64(q), to_f64(k), to_f64(v), spec), tol.atol, tol.rtol));

        // A bias a key: a row at -inf is as if it were not there; planted: the bias left out.
        const HostTensor bias = row_bias();
        const HostTensor biased = run_out(attention_graph(0.6f, true), {{"q", q}, {"k", k}, {"v", v}, {"bias", bias}});
        const Tensor64 bias64 = to_f64(bias);
        spec.key_bias.assign(bias64.data.begin(), bias64.data.end());
        const Tensor64 masked = test::ref::attention(flat(to_f64(q)), flat(to_f64(k)), flat(to_f64(v)), spec);
        CHECK(dev::close("rows_attention_bias", biased.reshaped({kTokens * kRows, kHeads, kDim}), masked, tol));
        CHECK_FALSE(test::all_close(biased.reshaped({kTokens * kRows, kHeads, kDim}), expected, 1e-3, 1e-3));

        const std::vector<float> freq{1.0f, 0.3f, 0.1f, 0.03f, 0.01f, 0.003f, 0.001f, 0.0003f};
        const HostTensor x = rng.uniform(DType::F32, {kTokens, kRows, kHeads, kDim});
        const HostTensor pos = rng.ints(DType::I32, {kTokens, kRows}, 0, 50);
        const HostTensor rotated = run_out(rope_graph(freq, false), {{"x", x}, {"pos", pos}});
        const std::vector<double> freq64(freq.begin(), freq.end());
        CHECK(dev::close("rows_rope", rotated.reshaped({kTokens * kRows, kHeads, kDim}),
                         test::ref::rope(flat(to_f64(x)), test::to_ints(pos), freq64), tol));
    }

    TEST_CASE("multimodal rope: each frequency rotates by the position of its axis") {
        test::TensorRng rng(15);
        const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
        for (const test::mrope::Case& c : test::mrope::cases()) {
            CAPTURE(c.name);
            const HostTensor x = rng.uniform(DType::F32, {9, c.heads, c.dim});
            const HostTensor pos = test::mrope::positions(rng, c, 9);
            const HostTensor out = run_out(test::mrope::graph_of(c), {{"x", x}, {"pos", pos}});
            const std::vector<double> freq64(c.inv_freq.begin(), c.inv_freq.end());
            const auto rows = test::mrope::rows(pos);
            CHECK(dev::close("mrope", out, test::ref::multimodal_rope(to_f64(x), rows, freq64, c.axes, c.layout()), tol));
            if (c.interleaved) {  // planted bug: the rotate-half pairs
                CHECK_FALSE(test::all_close(out, test::ref::multimodal_rope(to_f64(x), rows, freq64, c.axes), tol.atol,
                                            tol.rtol));
            }
            if (!c.equal_positions) {
                const std::vector<int> first_axis(c.axes.size(), 0);
                CHECK_FALSE(test::all_close(out, test::ref::multimodal_rope(to_f64(x), rows, freq64, first_axis, c.layout()),
                                            tol.atol, tol.rtol));
            }
        }
    }

    TEST_CASE("non-causal attention over the step's own tokens, both attention paths, with GQA") {
        test::TensorRng rng(14);
        for (const auto& [q_heads, kv_heads] : {std::pair<int64_t, int64_t>{4, 4}, {6, 2}}) {
            for (const bool matmul : {false, true}) {
                CAPTURE(q_heads);
                CAPTURE(kv_heads);
                CAPTURE(matmul);
                const int64_t dim = 64;
                const HostTensor q = rng.uniform(DType::F32, {37, q_heads, dim});
                const HostTensor k = rng.uniform(DType::F32, {37, kv_heads, dim});
                const HostTensor v = rng.uniform(DType::F32, {37, kv_heads, dim});
                AttentionAttrs attrs;
                attrs.causal = false;
                attrs.scale = 0.125f;
                Graph g;
                g.output("out", g.attention(g.input("q", DType::F32, {kT, q_heads, dim}),
                                            g.input("k", DType::F32, {kT, kv_heads, dim}),
                                            g.input("v", DType::F32, {kT, kv_heads, dim}), attrs));
                SessionOptions options = dev::options();
                options.extra["attention"] = dev::attention_impls()[matmul ? 1 : 0];
                const HostTensor out = dev::run(g, test::MemoryWeights{}, {{"q", q}, {"k", k}, {"v", v}}, options)
                                           .at("out");
                test::ref::AttentionSpec spec;
                spec.scale = 0.125;
                spec.causal = false;
                const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
                CHECK(dev::close("attention_bidirectional", out,
                                 test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec), tol));
                spec.causal = true;
                CHECK_FALSE(test::all_close(out, test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec), tol.atol,
                                            tol.rtol));
            }
        }
    }

    TEST_CASE("non-causal attention with a window over the step's own tokens, every lowering, head dims 32 and 64") {
        test::TensorRng rng(16);
        for (const int64_t dim : {32, 64}) {
            for (const auto& [q_heads, kv_heads] : {std::pair<int64_t, int64_t>{4, 4}, {6, 2}}) {
                for (const auto& [tokens, window] : {std::pair<int64_t, int64_t>{5, 2}, {200, 65}, {301, 4}}) {
                    for (const std::string& impl : dev::attention_impls()) {
                        CAPTURE(dim);
                        CAPTURE(q_heads);
                        CAPTURE(tokens);
                        CAPTURE(window);
                        CAPTURE(impl);
                        const HostTensor q = rng.uniform(DType::F32, {tokens, q_heads, dim});
                        const HostTensor k = rng.uniform(DType::F32, {tokens, kv_heads, dim});
                        const HostTensor v = rng.uniform(DType::F32, {tokens, kv_heads, dim});
                        AttentionAttrs attrs;
                        attrs.causal = false;
                        attrs.scale = 1.0f / std::sqrt(static_cast<float>(dim));
                        attrs.sliding_window = window;
                        Graph g;
                        g.output("out", g.attention(g.input("q", DType::F32, {kT, q_heads, dim}),
                                                    g.input("k", DType::F32, {kT, kv_heads, dim}),
                                                    g.input("v", DType::F32, {kT, kv_heads, dim}), attrs));
                        SessionOptions options = dev::options();
                        options.extra["attention"] = impl;
                        const HostTensor out =
                            dev::run(g, test::MemoryWeights{}, {{"q", q}, {"k", k}, {"v", v}}, options).at("out");
                        test::ref::AttentionSpec spec;
                        spec.scale = attrs.scale;
                        spec.sliding_window = window;
                        spec.causal = false;
                        const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
                        CHECK(dev::close("attention_local", out,
                                         test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec), tol));
                        test::ref::AttentionSpec planted = spec;  // the keys after a query left unbounded
                        planted.one_sided = true;
                        CHECK_FALSE(test::all_close(
                            out, test::ref::attention(to_f64(q), to_f64(k), to_f64(v), planted), tol.atol, tol.rtol));
                    }
                }
            }
        }
    }

    TEST_CASE("attention in groups, every lowering, head dims 64 and 128, GQA 4/4 and 16/4") {
        test::TensorRng rng(18);
        // Few tokens; a state and 16 questions after it (several key blocks and row tiles); ids in no order at all.
        std::vector<int64_t> sixteen{150};
        for (int64_t i = 0; i < 16; ++i)
            sixteen.push_back(9 + i % 7);
        std::vector<int32_t> scattered;
        for (int i = 0; i < 301; ++i)
            scattered.push_back(static_cast<int32_t>((i * 7 + i / 13) % 5));
        const std::vector<std::vector<int32_t>> layouts = {test::ref::run_groups({3, 2, 1}),
                                                           test::ref::run_groups(sixteen), scattered};
        for (const int64_t dim : {64, 128}) {
            for (const auto& [q_heads, kv_heads] : {std::pair<int64_t, int64_t>{4, 4}, {16, 4}}) {
                for (size_t l = 0; l < layouts.size(); ++l) {
                    for (const std::string& impl : dev::attention_impls()) {
                        CAPTURE(dim);
                        CAPTURE(q_heads);
                        CAPTURE(l);
                        CAPTURE(impl);
                        const std::vector<int32_t>& groups = layouts[l];
                        const auto tokens = static_cast<int64_t>(groups.size());
                        const HostTensor q = rng.uniform(DType::F32, {tokens, q_heads, dim}, 2.0f);
                        const HostTensor k = rng.uniform(DType::F32, {tokens, kv_heads, dim}, 2.0f);
                        const HostTensor v = rng.uniform(DType::F32, {tokens, kv_heads, dim});
                        AttentionAttrs attrs;
                        attrs.causal = false;
                        attrs.grouped = true;
                        attrs.scale = 1.0f / std::sqrt(static_cast<float>(dim));
                        Graph g;
                        g.output("out", g.attention_in_groups(g.input("q", DType::F32, {kT, q_heads, dim}),
                                                              g.input("k", DType::F32, {kT, kv_heads, dim}),
                                                              g.input("v", DType::F32, {kT, kv_heads, dim}),
                                                              g.input("groups", DType::I32, {kT}), attrs));
                        SessionOptions options = dev::options();
                        options.extra["attention"] = impl;
                        const HostTensor ids = test::make_tensor(DType::I32, {tokens}, groups);
                        const HostTensor out =
                            dev::run(g, test::MemoryWeights{}, {{"q", q}, {"k", k}, {"v", v}, {"groups", ids}}, options)
                                .at("out");
                        test::ref::AttentionSpec spec;
                        spec.scale = attrs.scale;
                        spec.causal = false;
                        spec.groups = groups;
                        const dev::Tolerance tol = dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
                        CHECK(dev::close("attention_groups", out,
                                         test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec), tol));
                        for (const int planted : {0, 1, 2}) {  // no groups, or a mask one way only
                            test::ref::AttentionSpec p = spec;
                            if (planted == 0) p.groups.clear();
                            p.state_sees_itself_only = planted == 1;
                            p.questions_without_state = planted == 2;
                            CHECK_FALSE(test::all_close(out, test::ref::attention(to_f64(q), to_f64(k), to_f64(v), p),
                                                        tol.atol, tol.rtol));
                        }
                    }
                }
            }
        }
    }

    TEST_CASE("a graph without KV slots is stateless: runs do not accumulate tokens") {
        Graph g;
        g.output("out", g.scale(g.input("x", DType::F32, {kT, 4}), 2.0f));
        const auto session = dev::backend().compile(g, test::MemoryWeights{}, dev::options(8));
        test::TensorRng rng(15);
        for (int run = 0; run < 3; ++run) {  // 3 x 6 tokens would overflow max_context 8 if they accumulated
            TensorMap out;
            session->run({{"x", rng.uniform(DType::F32, {6, 4})}}, out);
            CHECK(session->num_cached() == 0);
        }
    }
}

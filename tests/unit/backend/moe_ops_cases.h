#pragma once

// Backend-agnostic cases for the mixture-of-experts ops (Div, Softmax, TopK, ReduceSum, ExpertMatMul) and the shared
// MoE block (models/common/blocks.h), against fp64 references. Each backend's test file runs them with its own
// tolerance.

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "backend_test_util.h"
#include "models/common/blocks.h"
#include "quant/quant.h"
#include "reference_ops.h"
#include "util/error.h"

namespace xs::test::moe {

using graph::Graph;
using graph::kT;
using graph::Value;

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
    double atol = 1e-5;  // elementwise ops
    double rtol = 1e-5;
    double mm_atol = 1e-5;  // ops with an inner product over weights (expert matmuls, the block)
    double mm_rtol = 1e-4;
    // moe_block_fused: the error allowed (max |a - e| / max |e|); and, where the backend runs the block as one op,
    // a compile that runs the graph's ops instead (it must match the reference too)
    double block_rel = 2e-5;
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile_ops;
};

inline TensorMap run(const Env& env, const Graph& g, const WeightStore& w, const TensorMap& inputs) {
    TensorMap out;
    env.compile(g, w)->run(inputs, out);
    return out;
}

inline HostTensor ids_i32(Dims shape, const std::vector<int32_t>& v) {
    return HostTensor::from_vector(DType::I32, std::move(shape), v);
}

inline void div_softmax_reduce(const Env& env) {
    TensorRng rng(31);
    const HostTensor a = rng.uniform(DType::F32, {6, 4}, 3.0f);
    HostTensor b = rng.uniform(DType::F32, {6, 1}, 1.0f);
    for (float& v : b.span<float>())
        v = 1.5f + v;  // keep away from zero
    HostTensor big = rng.uniform(DType::F32, {6, 9}, 40.0f);  // softmax must subtract the row max
    const HostTensor r3 = rng.uniform(DType::F32, {6, 3, 5});
    Graph g;
    g.output("div", g.div(g.input("a", DType::F32, {kT, 4}), g.input("b", DType::F32, {kT, 1})));
    g.output("softmax", g.softmax(g.input("big", DType::F32, {kT, 9})));
    const Value r = g.input("r3", DType::F32, {kT, 3, 5});
    g.output("sum1", g.reduce_sum(r, 1));
    g.output("sum2", g.reduce_sum(r, 2));
    // a long axis (a row's width; the GPU sums it by lanes), last and in the middle, its length no multiple of a lane count
    HostTensor wide = rng.uniform(DType::F32, {6, 300, 1001}, 0.5f);
    for (float& v : wide.span<float>())
        v = 1.0f + v;  // sums far from zero, so the comparison is relative
    const Value w = g.input("wide", DType::F32, {kT, 300, 1001});
    g.output("sum_wide1", g.reduce_sum(w, 1));
    g.output("sum_wide2", g.reduce_sum(w, 2));
    const TensorMap out =
        run(env, g, MemoryWeights{}, {{"a", a}, {"b", b}, {"big", big}, {"r3", r3}, {"wide", wide}});
    CHECK(all_close(out.at("sum_wide1"), ref::reduce_sum(to_f64(wide), 1), env.atol, 10 * env.rtol));
    CHECK(all_close(out.at("sum_wide2"), ref::reduce_sum(to_f64(wide), 2), env.atol, 10 * env.rtol));
    CHECK(all_close(out.at("div"), ref::broadcast(to_f64(a), to_f64(b), [](double x, double y) { return x / y; }),
                    env.atol, env.rtol));
    CHECK(all_close(out.at("softmax"), ref::softmax(to_f64(big)), env.atol, env.rtol));
    CHECK(all_close(out.at("sum1"), ref::reduce_sum(to_f64(r3), 1), env.atol, env.rtol));
    CHECK(all_close(out.at("sum2"), ref::reduce_sum(to_f64(r3), 2), env.atol, env.rtol));
}

inline void topk_rows(const Env& env) {
    TensorRng rng(32);
    HostTensor x = rng.uniform(DType::F32, {5, 16});
    x.data<float>()[3] = x.data<float>()[11] = 2.0f;  // a tie in row 0: index 3 before 11
    Graph g;
    const auto [values, indices] = g.topk(g.input("x", DType::F32, {kT, 16}), 4);
    g.output("values", values);
    g.output("indices", indices);
    const TensorMap out = run(env, g, MemoryWeights{}, {{"x", x}});
    const auto [ref_values, ref_indices] = ref::topk(to_f64(x), 4);
    CHECK(all_close(out.at("values"), ref_values, 0, 0));  // selection copies values exactly
    CHECK(to_ints(out.at("indices")) == ref_indices);
    CHECK(to_ints(out.at("indices"))[0] == 3);
    CHECK(to_ints(out.at("indices"))[1] == 11);

    // Narrow rows by the count: a decode step's router, rows no whole load divides, and a prefill's routers (more
    // than a backend may rank element by element), each with ties and a pick past them.
    for (const auto& [rows, width, k] : {std::array<int64_t, 3>{1, 128, 8}, std::array<int64_t, 3>{3, 60, 5},
                                         std::array<int64_t, 3>{300, 128, 8}}) {
        CAPTURE(rows);
        CAPTURE(width);
        HostTensor narrow = rng.uniform(DType::F32, {rows, width});
        for (int64_t r = 0; r < rows; r += 2) {
            float* row = narrow.data<float>() + r * width;
            row[width - 1] = row[7] = row[width / 2] = 2.0f + static_cast<float>(r % 3);
        }
        Graph gn;
        const auto [nv, ni] = gn.topk(gn.input("x", DType::F32, {kT, width}), k);
        gn.output("values", nv);
        gn.output("indices", ni);
        const TensorMap nout = run(env, gn, MemoryWeights{}, {{"x", narrow}});
        const auto [nref_values, nref_indices] = ref::topk(to_f64(narrow), k);
        CHECK(all_close(nout.at("values"), nref_values, 0, 0));
        const std::vector<int64_t> narrow_idx = to_ints(nout.at("indices"));
        CHECK(narrow_idx == nref_indices);
        CHECK(std::vector<int64_t>(narrow_idx.begin(), narrow_idx.begin() + 3) ==
              std::vector<int64_t>{7, width / 2, width - 1});
    }

    // Few wide rows (a drafter's 32 of 2048 centroids), ties included.
    HostTensor wide = rng.uniform(DType::F32, {2, 2048});
    wide.data<float>()[100] = wide.data<float>()[1900] = wide.data<float>()[700] = 3.0f;
    Graph gw;
    const auto [wv, wi] = gw.topk(gw.input("x", DType::F32, {kT, 2048}), 32);
    gw.output("values", wv);
    gw.output("indices", wi);
    const TensorMap wout = run(env, gw, MemoryWeights{}, {{"x", wide}});
    const auto [wref_values, wref_indices] = ref::topk(to_f64(wide), 32);
    CHECK(all_close(wout.at("values"), wref_values, 0, 0));
    const std::vector<int64_t> wide_idx = to_ints(wout.at("indices"));
    CHECK(wide_idx == wref_indices);
    CHECK(std::vector<int64_t>(wide_idx.begin(), wide_idx.begin() + 3) == std::vector<int64_t>{100, 700, 1900});

    // Very wide rows (a shortlist of a vocabulary): ties in one block and across blocks, more picks than one block
    // holds of the largest, a row whose largest all sit in its last, partial block.
    const int64_t vocab = 40000;
    HostTensor huge = rng.uniform(DType::F32, {2, vocab});
    for (const int64_t at : {5, 6, 300, 39999, 20000}) huge.data<float>()[at] = 4.0f;
    for (int64_t at = 1024; at < 1024 + 90; ++at) huge.data<float>()[at] = 3.0f - 0.001f * static_cast<float>(at % 7);
    for (int64_t at = vocab - 30; at < vocab; ++at) huge.data<float>()[vocab + at] = 5.0f + static_cast<float>(at % 3);
    Graph gh;
    const auto [hv, hi] = gh.topk(gh.input("x", DType::F32, {kT, vocab}), 64);
    gh.output("values", hv);
    gh.output("indices", hi);
    const TensorMap hout = run(env, gh, MemoryWeights{}, {{"x", huge}});
    const auto [href_values, href_indices] = ref::topk(to_f64(huge), 64);
    CHECK(all_close(hout.at("values"), href_values, 0, 0));
    const std::vector<int64_t> huge_idx = to_ints(hout.at("indices"));
    CHECK(huge_idx == href_indices);
    CHECK(std::vector<int64_t>(huge_idx.begin(), huge_idx.begin() + 5) == std::vector<int64_t>{5, 6, 300, 20000, 39999});
}

// A float bank: few (token, slot) pairs and, from 150 tokens, more than a grouped GEMM takes on SYCL (450 pairs); an
// expert no pair picks between the others.
inline void expert_matmul_shared_and_per_slot(const Env& env) {
    TensorRng rng(33);
    const int64_t experts = 6, n = 40, k = 64, slots = 3;
    MemoryWeights w;
    w.add("w", rng.uniform(DType::BF16, {experts, n, k}, 1.0f / std::sqrt(static_cast<float>(k))));
    for (const int64_t tokens : {1, 5, 150}) {
        CAPTURE(tokens);
        std::vector<int32_t> idx;
        for (int64_t i = 0; i < tokens * slots; ++i) {
            const int32_t e = static_cast<int32_t>((i * 5 + 2 + i / 7) % (experts - 1));  // repeats across tokens
            idx.push_back(e < 3 ? e : e + 1);                                               // expert 3 never
        }
        const HostTensor ids = ids_i32({tokens, slots}, idx);
        const HostTensor x2 = rng.uniform(DType::F32, {tokens, k});
        const HostTensor x3 = rng.uniform(DType::F32, {tokens, slots, k});
        Graph g;
        const Value i = g.input("idx", DType::I32, {kT, slots});
        g.output("shared", g.expert_matmul(g.input("x2", DType::F32, {kT, k}), g.weight(w, "w"), i));
        g.output("per_slot", g.expert_matmul(g.input("x3", DType::F32, {kT, slots, k}), g.weight(w, "w"), i));
        const TensorMap out = run(env, g, w, {{"idx", ids}, {"x2", x2}, {"x3", x3}});
        const std::vector<int64_t> idx64(idx.begin(), idx.end());
        CHECK(all_close(out.at("shared"), ref::expert_matmul(to_f64(x2), to_f64(w.tensor("w")), idx64, slots),
                        env.mm_atol, env.mm_rtol));
        CHECK(all_close(out.at("per_slot"), ref::expert_matmul(to_f64(x3), to_f64(w.tensor("w")), idx64, slots),
                        env.mm_atol, env.mm_rtol));
    }
}

// Q8 / Q4 expert banks against the dequantized bank: few (token, slot) pairs (one GEMV each on SYCL), more (grouped by
// expert) and many (grouped GEMMs), shared and per-slot inputs, experts repeated across tokens, N not a multiple of
// the row blocks.
struct BankShape {
    int64_t experts, n, k, slots;
};

inline void expert_matmul_quantized(const Env& env) {
    TensorRng rng(36);
    for (const BankShape s : {BankShape{6, 40, 128, 3}, BankShape{8, 128, 64, 2}}) {
    const int64_t experts = s.experts, n = s.n, k = s.k, slots = s.slots;
    CAPTURE(experts);
    CAPTURE(k);
    const HostTensor dense = rng.uniform(DType::F32, {experts, n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
    for (const DType format : {DType::Q8, DType::Q4}) {
        for (const int64_t group : {32, 64}) {
            if (k % group != 0) continue;
            CAPTURE(dtype_name(format));
            CAPTURE(group);
            MemoryWeights w;
            w.add_quantized("w", quant::quantize(dense.view(), format, group));
            for (const int64_t tokens : {1, 5, 13, 40, 150}) {  // up to 450 pairs
                CAPTURE(tokens);
                std::vector<int32_t> idx;
                for (int64_t i = 0; i < tokens * slots; ++i)
                    idx.push_back(static_cast<int32_t>((i * 5 + 2 + i / 7) % experts));
                const HostTensor ids = ids_i32({tokens, slots}, idx);
                const HostTensor x2 = rng.uniform(DType::F32, {tokens, k});
                const HostTensor x3 = rng.uniform(DType::F32, {tokens, slots, k});
                Graph g;
                const Value i = g.input("idx", DType::I32, {kT, slots});
                g.output("shared", g.expert_matmul(g.input("x2", DType::F32, {kT, k}), g.weight(w, "w"), i));
                g.output("per_slot", g.expert_matmul(g.input("x3", DType::F32, {kT, slots, k}), g.weight(w, "w"), i));
                const TensorMap out = run(env, g, w, {{"idx", ids}, {"x2", x2}, {"x3", x3}});
                const std::vector<int64_t> idx64(idx.begin(), idx.end());
                CHECK(all_close(out.at("shared"), ref::expert_matmul(to_f64(x2), to_f64(w.tensor("w")), idx64, slots),
                                env.mm_atol, env.mm_rtol));
                CHECK(all_close(out.at("per_slot"),
                                ref::expert_matmul(to_f64(x3), to_f64(w.tensor("w")), idx64, slots), env.mm_atol,
                                env.mm_rtol));
            }
        }
    }
    }
}

// Q8 / Q4 banks over many pairs (on SYCL at f16, past kExpertPairsDirect: the grouped GEMM on the matrix engines in
// passes of up to 32 of an expert's pairs): experts with 5, 3, 12, 31, 33, 70 and 102 pairs, so passes of 1, 2 and 4
// row tiles and experts over several; groups 32, 64 and 128, AWQ
// input scales; K in whole steps of the codes and past them (2080: 65 groups; 96 at q8), a group over two steps (q8 at
// 128); N past a work-group's 256 features and short of a tile of 16. A second run of the same
// session gives the same bits (the pairs are grouped in no fixed order).
struct PassCase {
    DType format;
    int64_t group, n, k;
    bool awq;
};

inline void expert_matmul_quantized_passes(const Env& env) {
    TensorRng rng(37);
    const std::vector<int64_t> counts{5, 3, 12, 31, 33, 70, 102};
    const auto experts = static_cast<int64_t>(counts.size());
    const int64_t slots = 2;
    std::vector<int32_t> idx;
    for (int64_t e = 0; e < experts; ++e)
        idx.insert(idx.end(), static_cast<size_t>(counts[static_cast<size_t>(e)]), static_cast<int32_t>(e));
    for (size_t i = idx.size() - 1, state = 777; i > 0; --i) {  // any fixed order that mixes the experts
        state = state * 1103515245u + 12345u;
        std::swap(idx[i], idx[(state >> 8) % (i + 1)]);
    }
    const std::vector<int64_t> idx64(idx.begin(), idx.end());
    const auto tokens = static_cast<int64_t>(idx.size()) / slots;
    const HostTensor ids = ids_i32({tokens, slots}, idx);
    for (const PassCase c : {PassCase{DType::Q4, 32, 272, 2080, false}, PassCase{DType::Q4, 64, 40, 512, true},
                             PassCase{DType::Q4, 128, 24, 1024, true}, PassCase{DType::Q8, 32, 40, 512, false},
                             PassCase{DType::Q8, 128, 40, 1024, false}, PassCase{DType::Q8, 32, 300, 96, true}}) {
        CAPTURE(dtype_name(c.format));
        CAPTURE(c.group);
        CAPTURE(c.n);
        CAPTURE(c.k);
        CAPTURE(c.awq);
        const HostTensor dense =
            rng.uniform(DType::F32, {experts, c.n, c.k}, 1.0f / std::sqrt(static_cast<float>(c.k)));
        quant::Quantized q = quant::quantize(dense.view(), c.format, c.group);
        if (c.awq) {
            q.input_scales.resize(static_cast<size_t>(c.k));
            for (int64_t col = 0; col < c.k; ++col)
                q.input_scales[static_cast<size_t>(col)] = 0.5f + static_cast<float>((col * 37) % 101) / 100.0f;
        }
        MemoryWeights w;
        w.add_quantized("w", std::move(q));
        const HostTensor x2 = rng.uniform(DType::F32, {tokens, c.k});
        const HostTensor x3 = rng.uniform(DType::F32, {tokens, slots, c.k});
        Graph g;
        const Value i = g.input("idx", DType::I32, {kT, slots});
        g.output("shared", g.expert_matmul(g.input("x2", DType::F32, {kT, c.k}), g.weight(w, "w"), i));
        g.output("per_slot", g.expert_matmul(g.input("x3", DType::F32, {kT, slots, c.k}), g.weight(w, "w"), i));
        const std::unique_ptr<Session> s = env.compile(g, w);
        const TensorMap inputs{{"idx", ids}, {"x2", x2}, {"x3", x3}};
        TensorMap out, again;
        s->run(inputs, out);
        s->run(inputs, again);
        const Tensor64 w64 = to_f64(w.tensor("w"));
        CHECK(all_close(out.at("shared"), ref::expert_matmul(to_f64(x2), w64, idx64, slots), env.mm_atol,
                        env.mm_rtol));
        CHECK(all_close(out.at("per_slot"), ref::expert_matmul(to_f64(x3), w64, idx64, slots), env.mm_atol,
                        env.mm_rtol));
        for (const char* name : {"shared", "per_slot"}) {
            const HostTensor& a = out.at(name);
            const HostTensor& b = again.at(name);
            CHECK(std::memcmp(a.data<float>(), b.data<float>(), static_cast<size_t>(a.numel()) * sizeof(float)) == 0);
        }
    }
}

// The MoE block against an fp64 composition of the same math. Router weights are scaled so the chosen experts are
// clearly ahead of the rest (a near tie could pick differently at f16).
// `quantized`: q4 banks with gate and up fused into one [E, 2 I, hidden] bank (Qwen3.5 MoE's layout); `tokens` past
// 32 takes the grouped path for quantized banks on SYCL.
// gemma: Gemma 4's routing: the router reads its own input, each expert's weight is scaled after normalizing, and
// the experts use GeGLU.
inline void moe_block(const Env& env, blocks::Router router, bool shared, bool quantized = false, int64_t tokens = 7,
                      bool gemma = false) {
    TensorRng rng(router == blocks::Router::Softmax ? 34 : 35);
    const int64_t experts = 8, top_k = 2, hidden = 64, inter = quantized ? 64 : 48;
    MemoryWeights w;
    const float s_in = 1.0f / std::sqrt(static_cast<float>(hidden));
    w.add("router", rng.uniform(DType::F32, {experts, hidden}, (quantized ? 24.0f : 6.0f) * s_in));
    if (quantized) {
        const HostTensor gate_up = rng.uniform(DType::F32, {experts, 2 * inter, hidden}, s_in);
        const HostTensor down = rng.uniform(DType::F32, {experts, hidden, inter}, 1.0f / std::sqrt(static_cast<float>(inter)));
        w.add_quantized("gate_up", quant::quantize(gate_up.view(), DType::Q4, 32));
        w.add_quantized("down", quant::quantize(down.view(), DType::Q4, 32));
        // gate and up as separate dense banks, for the reference below.
        HostTensor gate(DType::F32, {experts, inter, hidden}), up(DType::F32, {experts, inter, hidden});
        const float* both = w.tensor("gate_up").data<float>();
        for (int64_t e = 0; e < experts; ++e) {
            std::copy(both + (e * 2 * inter) * hidden, both + (e * 2 * inter + inter) * hidden,
                      gate.data<float>() + e * inter * hidden);
            std::copy(both + (e * 2 * inter + inter) * hidden, both + (e * 2 * inter + 2 * inter) * hidden,
                      up.data<float>() + e * inter * hidden);
        }
        w.add("gate", std::move(gate));
        w.add("up", std::move(up));
    } else {
        w.add("gate", rng.uniform(DType::BF16, {experts, inter, hidden}, s_in));
        w.add("up", rng.uniform(DType::BF16, {experts, inter, hidden}, s_in));
        w.add("down", rng.uniform(DType::BF16, {experts, hidden, inter}, 1.0f / std::sqrt(static_cast<float>(inter))));
    }
    w.add("s_gate", rng.uniform(DType::BF16, {inter, hidden}, s_in));
    w.add("s_up", rng.uniform(DType::BF16, {inter, hidden}, s_in));
    w.add("s_down", rng.uniform(DType::BF16, {hidden, inter}, 1.0f / std::sqrt(static_cast<float>(inter))));
    w.add("s_gg", rng.uniform(DType::F32, {1, hidden}, s_in));
    HostTensor scale = rng.uniform(DType::F32, {experts}, 0.5f);
    for (int64_t e = 0; e < experts; ++e) scale.data<float>()[e] += 1.0f;
    w.add("expert_scale", std::move(scale));
    // Tokens whose k-th and (k+1)-th router logits are within 0.05 are drawn again: both routers rank by logit, and a
    // near tie could pick differently at f16 without a bug.
    HostTensor x = rng.uniform(DType::F32, {tokens, hidden});
    HostTensor rx = gemma ? rng.uniform(DType::F32, {tokens, hidden}) : x;
    const Tensor64 router_w = to_f64(w.tensor("router"));
    for (int64_t t = 0; t < tokens; ++t) {
        for (int attempt = 0;; ++attempt) {
            REQUIRE(attempt < 100);
            std::vector<double> row(static_cast<size_t>(experts), 0.0);
            for (int64_t e = 0; e < experts; ++e)
                for (int64_t c = 0; c < hidden; ++c)
                    row[static_cast<size_t>(e)] += router_w[e * hidden + c] * rx.data<float>()[t * hidden + c];
            std::sort(row.rbegin(), row.rend());
            if (row[static_cast<size_t>(top_k - 1)] - row[static_cast<size_t>(top_k)] > 0.05) break;
            const HostTensor redraw = rng.uniform(DType::F32, {1, hidden});
            std::copy(redraw.data<float>(), redraw.data<float>() + hidden, rx.data<float>() + t * hidden);
            if (!gemma) x = rx;
        }
    }

    Graph g;
    blocks::MoeSpec spec;
    spec.experts = experts;
    spec.top_k = top_k;
    spec.router = router;
    spec.routed_scale = router == blocks::Router::Sigmoid ? 2.5f : 1.0f;
    spec.act = gemma ? blocks::Act::GeluTanh : blocks::Act::Silu;
    blocks::MoeParts parts;
    parts.router = g.weight(w, "router");
    if (gemma) {
        parts.router_x = g.input("rx", DType::F32, {kT, hidden});
        parts.expert_scale = g.weight(w, "expert_scale");
    }
    if (quantized) {
        parts.gate_up = g.weight(w, "gate_up");
    } else {
        parts.gate = g.weight(w, "gate");
        parts.up = g.weight(w, "up");
    }
    parts.down = g.weight(w, "down");
    if (shared) {
        parts.shared_gate = blocks::matmul_by(g, g.weight(w, "s_gate"));
        parts.shared_up = blocks::matmul_by(g, g.weight(w, "s_up"));
        parts.shared_down = blocks::matmul_by(g, g.weight(w, "s_down"));
        parts.shared_expert_gate = g.weight(w, "s_gg");
    }
    g.output("out", blocks::moe(g, g.input("x", DType::F32, {kT, hidden}), spec, parts));
    TensorMap inputs{{"x", x}};
    if (gemma) inputs["rx"] = rx;
    const HostTensor out = run(env, g, w, inputs).at("out");

    // fp64: router, top-k, renormalize, scale, experts, weighted sum, shared expert.
    const Tensor64 x64 = to_f64(x);
    const Tensor64 logits = ref::matmul(to_f64(rx), router_w);
    const Tensor64 probs = router == blocks::Router::Softmax
                               ? ref::softmax(logits)
                               : ref::map(logits, [](double v) { return 1.0 / (1.0 + std::exp(-v)); });
    const auto [weights, idx] = ref::topk(probs, top_k);
    const auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    const auto gelu = [](double v) { return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))); };
    const Tensor64 gate = gemma ? ref::map(ref::expert_matmul(x64, to_f64(w.tensor("gate")), idx, top_k), gelu)
                                : ref::map(ref::expert_matmul(x64, to_f64(w.tensor("gate")), idx, top_k), silu);
    const Tensor64 up = ref::expert_matmul(x64, to_f64(w.tensor("up")), idx, top_k);
    const Tensor64 h = ref::broadcast(gate, up, [](double a, double b) { return a * b; });
    const Tensor64 y = ref::expert_matmul(h, to_f64(w.tensor("down")), idx, top_k);
    Tensor64 expected({tokens, hidden});
    for (int64_t t = 0; t < tokens; ++t) {
        double norm = 0;
        for (int64_t j = 0; j < top_k; ++j)
            norm += weights[t * top_k + j];
        for (int64_t j = 0; j < top_k; ++j) {
            const double per = gemma ? w.tensor("expert_scale").data<float>()[idx[static_cast<size_t>(t * top_k + j)]] : 1.0;
            const double wj = weights[t * top_k + j] / norm * spec.routed_scale * per;
            for (int64_t c = 0; c < hidden; ++c)
                expected[t * hidden + c] += wj * y[(t * top_k + j) * hidden + c];
        }
    }
    if (shared) {
        const Tensor64 sg = ref::map(ref::matmul(x64, to_f64(w.tensor("s_gate"))), silu);
        const Tensor64 su = ref::matmul(x64, to_f64(w.tensor("s_up")));
        const Tensor64 s = ref::matmul(ref::broadcast(sg, su, [](double a, double b) { return a * b; }),
                                       to_f64(w.tensor("s_down")));
        const Tensor64 gg = ref::matmul(x64, to_f64(w.tensor("s_gg")));
        for (int64_t t = 0; t < tokens; ++t) {
            const double gate_t = 1.0 / (1.0 + std::exp(-gg[t]));
            for (int64_t c = 0; c < hidden; ++c)
                expected[t * hidden + c] += gate_t * s[t * hidden + c];
        }
    }
    CHECK(all_close(out, expected, env.mm_atol, env.mm_rtol));
    // Planted bug: without the renormalization the block must not match.
    Tensor64 unnormalized = expected;
    for (double& v : unnormalized.data)
        v *= 1.7;
    CHECK_FALSE(all_close(out, unnormalized, env.mm_atol, env.mm_rtol));
}

// The block as Inkling 2 routes: a bias that chooses the experts without weighing them, a fused bank whose rows
// alternate gate and up, a hidden state the model computes itself (softcapped SwiGLU).
// `scaled`: the banks as a GGUF import of Inkling 2 holds them, gate rows then up rows and each stored without a factor
// of its expert's, which multiplies its output (MoeParts::gate_up_scale, expert_scale).
inline void moe_selection_bias(const Env& env, bool scaled = false) {
    TensorRng rng(36);
    const int64_t experts = 8, top_k = 2, hidden = 64, inter = 48, tokens = 9;
    const float s_in = 1.0f / std::sqrt(static_cast<float>(hidden));
    MemoryWeights w;
    w.add("router", rng.uniform(DType::F32, {experts, hidden}, 6.0f * s_in));
    w.add("bias", rng.uniform(DType::F32, {experts}, 0.6f));
    w.add("gate_up", rng.uniform(DType::BF16, {experts, 2 * inter, hidden}, 4.0f * s_in));
    w.add("down", rng.uniform(DType::BF16, {experts, hidden, inter}, 1.0f / std::sqrt(static_cast<float>(inter))));
    for (const char* name : {"gate_up_scale", "down_scale"}) {  // factors in [0.75, 1.75]
        HostTensor t = rng.uniform(DType::F32, {experts}, 0.5f);
        for (int64_t e = 0; e < experts; ++e) t.data<float>()[e] += 1.25f;
        w.add(name, std::move(t));
    }
    const Tensor64 router_w = to_f64(w.tensor("router")), bias = to_f64(w.tensor("bias"));
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    // The biased probabilities each token ranks its experts by; tokens with a near tie at the cut are drawn again.
    HostTensor x = rng.uniform(DType::F32, {tokens, hidden});
    const auto ranked = [&](int64_t t) {
        std::vector<std::pair<double, int64_t>> row;
        for (int64_t e = 0; e < experts; ++e) {
            double logit = 0;
            for (int64_t c = 0; c < hidden; ++c) logit += router_w[e * hidden + c] * x.data<float>()[t * hidden + c];
            row.emplace_back(sigmoid(logit) + bias[e], e);
        }
        std::sort(row.rbegin(), row.rend());
        return row;
    };
    int64_t moved_by_bias = 0;
    for (int64_t t = 0; t < tokens; ++t) {
        for (int attempt = 0;; ++attempt) {
            REQUIRE(attempt < 100);
            const auto row = ranked(t);
            if (row[static_cast<size_t>(top_k - 1)].first - row[static_cast<size_t>(top_k)].first > 0.02) break;
            const HostTensor redraw = rng.uniform(DType::F32, {1, hidden});
            std::copy(redraw.data<float>(), redraw.data<float>() + hidden, x.data<float>() + t * hidden);
        }
    }

    const float gate_cap = 1.5f, up_cap = 2.0f;
    Graph g;
    blocks::MoeSpec spec;
    spec.experts = experts;
    spec.top_k = top_k;
    spec.router = blocks::Router::Sigmoid;
    spec.routed_scale = 8.0f;
    blocks::MoeParts parts;
    parts.router = g.weight(w, "router");
    parts.select_bias = g.weight(w, "bias");
    parts.gate_up = g.weight(w, "gate_up");
    parts.interleaved = !scaled;
    parts.down = g.weight(w, "down");
    if (scaled) {
        parts.gate_up_scale = g.weight(w, "gate_up_scale");
        parts.expert_scale = g.weight(w, "down_scale");
    }
    parts.hidden = [&](Value gate, Value up) {
        return g.mul(g.mul(g.softcap(gate, gate_cap), g.sigmoid(gate)), g.softcap(up, up_cap));
    };
    g.output("out", blocks::moe(g, g.input("x", DType::F32, {kT, hidden}), spec, parts));
    const HostTensor out = run(env, g, w, {{"x", x}}).at("out");

    // fp64, with the bank's rows read as the model stores them (`interleaved`) or gate rows first, and the bias
    // choosing only (`weigh` false) or weighing too.
    const Tensor64 x64 = to_f64(x), bank = to_f64(w.tensor("gate_up")), down = to_f64(w.tensor("down"));
    const Tensor64 ones({experts}, std::vector<double>(static_cast<size_t>(experts), 1.0));
    const Tensor64 bank_scale = scaled ? to_f64(w.tensor("gate_up_scale")) : ones;
    const Tensor64 out_scale = scaled ? to_f64(w.tensor("down_scale")) : ones;
    const auto softcap = [](double v, double cap) { return cap * std::tanh(v / cap); };
    // `inner` and `outer`: each expert's factor on its gate and up outputs, and on its output.
    const auto expected_with = [&](bool use_bias, bool interleaved, bool weigh, const Tensor64& inner,
                                   const Tensor64& outer) {
        Tensor64 result({tokens, hidden});
        for (int64_t t = 0; t < tokens; ++t) {
            std::vector<std::pair<double, int64_t>> row;
            for (int64_t e = 0; e < experts; ++e) {
                double logit = 0;
                for (int64_t c = 0; c < hidden; ++c) logit += router_w[e * hidden + c] * x64[t * hidden + c];
                row.emplace_back(sigmoid(logit) + (use_bias ? bias[e] : 0.0), e);
            }
            std::sort(row.rbegin(), row.rend());
            double sum = 0;
            for (int64_t j = 0; j < top_k; ++j) {
                auto& [score, e] = row[static_cast<size_t>(j)];
                if (use_bias && !weigh) score -= bias[e];
                sum += score;
            }
            for (int64_t j = 0; j < top_k; ++j) {
                const auto [score, e] = row[static_cast<size_t>(j)];
                std::vector<double> h(static_cast<size_t>(inter));
                for (int64_t n = 0; n < inter; ++n) {
                    double gate = 0, up = 0;
                    const int64_t gate_row = interleaved ? 2 * n : n, up_row = interleaved ? 2 * n + 1 : inter + n;
                    for (int64_t c = 0; c < hidden; ++c) {
                        gate += bank[(e * 2 * inter + gate_row) * hidden + c] * x64[t * hidden + c];
                        up += bank[(e * 2 * inter + up_row) * hidden + c] * x64[t * hidden + c];
                    }
                    gate *= inner[e];
                    up *= inner[e];
                    h[static_cast<size_t>(n)] = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap);
                }
                for (int64_t c = 0; c < hidden; ++c) {
                    double y = 0;
                    for (int64_t n = 0; n < inter; ++n) {
                        y += down[(e * hidden + c) * inter + n] * h[static_cast<size_t>(n)];
                    }
                    result[t * hidden + c] += score / sum * spec.routed_scale * outer[e] * y;
                }
            }
        }
        return result;
    };
    const auto expected = [&](bool use_bias, bool interleaved, bool weigh) {
        return expected_with(use_bias, interleaved, weigh, bank_scale, out_scale);
    };
    for (int64_t t = 0; t < tokens; ++t) {  // the case must hold tokens whose experts the bias changes
        std::vector<std::pair<double, int64_t>> plain;
        for (const auto& [score, e] : ranked(t)) plain.emplace_back(score - bias[e], e);
        std::sort(plain.rbegin(), plain.rend());
        const auto biased = ranked(t);
        for (int64_t j = 0; j < top_k; ++j) {
            moved_by_bias += plain[static_cast<size_t>(j)].second != biased[static_cast<size_t>(j)].second ? 1 : 0;
        }
    }
    CHECK(moved_by_bias >= 3);
    CHECK(all_close(out, expected(true, !scaled, false), env.mm_atol, env.mm_rtol));
    // Planted bugs: no bias; the bias weighing the experts it chose; the bank's rows read in the other layout.
    CHECK_FALSE(all_close(out, expected(false, !scaled, false), env.mm_atol, env.mm_rtol));
    CHECK_FALSE(all_close(out, expected(true, !scaled, true), env.mm_atol, env.mm_rtol));
    CHECK_FALSE(all_close(out, expected(true, scaled, false), env.mm_atol, env.mm_rtol));
    if (scaled) {  // and: the bank's factor left out; the two factors exchanged
        CHECK_FALSE(all_close(out, expected_with(true, false, false, ones, out_scale), env.mm_atol, env.mm_rtol));
        CHECK_FALSE(all_close(out, expected_with(true, false, false, out_scale, bank_scale), env.mm_atol, env.mm_rtol));
    }
}

// The MoE block as Qwen4 and Qwen3.5's mixtures of experts build it: a softmax router renormalized over its top k,
// the gate and up banks fused (gate rows first), a shared expert weighed by sigmoid(x . w) (or none), every expert
// weight a pack's q4 / q8 of one format and group; decode rows, a verify's and prefill chunks in one session, against
// fp64 over the weights' values (what the SYCL session runs as moe_block), the same bits twice; with env.compile_ops,
// the graph's ops as well. Planted: the shared expert unweighed; the routed weights not renormalized.
struct FusedCase {
    DType format;
    int64_t group, experts, top_k, hidden, inter;
    bool shared;
    std::vector<int64_t> tokens;
};

inline double max_rel(const HostTensor& actual, const Tensor64& expected) {
    double scale = 0;
    for (const double e : expected.data)
        scale = std::max(scale, std::abs(e));
    return max_abs_diff(actual, expected) / std::max(scale, 1e-30);
}

inline void moe_block_fused(const Env& env, const FusedCase& c) {
    CAPTURE(dtype_name(c.format));
    CAPTURE(c.group);
    CAPTURE(c.experts);
    CAPTURE(c.top_k);
    CAPTURE(c.hidden);
    CAPTURE(c.inter);
    CAPTURE(c.shared);
    const int64_t experts = c.experts, top_k = c.top_k, hidden = c.hidden, inter = c.inter;
    TensorRng rng(static_cast<uint32_t>(41 + experts + top_k + hidden / 64 + inter / 32 + c.group));
    MemoryWeights w;
    const float s_in = 1.0f / std::sqrt(static_cast<float>(hidden));
    const float s_mid = 1.0f / std::sqrt(static_cast<float>(inter));
    const auto quantized = [&](const std::string& name, const Dims& shape, float range) {
        const HostTensor dense = rng.uniform(DType::F32, shape, range);
        w.add_quantized(name, quant::quantize(dense.view(), c.format, c.group));
    };
    w.add("router", rng.uniform(DType::F32, {experts, hidden}, 8.0f * s_in));
    quantized("gate_up", {experts, 2 * inter, hidden}, 2.0f * s_in);
    quantized("down", {experts, hidden, inter}, s_mid);
    if (c.shared) {
        quantized("s_gate", {inter, hidden}, 2.0f * s_in);
        quantized("s_up", {inter, hidden}, 2.0f * s_in);
        quantized("s_down", {hidden, inter}, s_mid);
        w.add("s_gg", rng.uniform(DType::F32, {1, hidden}, 2.0f * s_in));
    }
    Graph g;
    blocks::MoeSpec spec;
    spec.experts = experts;
    spec.top_k = top_k;
    blocks::MoeParts parts;
    parts.router = g.weight(w, "router");
    parts.gate_up = g.weight(w, "gate_up");
    parts.down = g.weight(w, "down");
    if (c.shared) {
        parts.shared_gate = blocks::matmul_by(g, g.weight(w, "s_gate"));
        parts.shared_up = blocks::matmul_by(g, g.weight(w, "s_up"));
        parts.shared_down = blocks::matmul_by(g, g.weight(w, "s_down"));
        parts.shared_expert_gate = g.weight(w, "s_gg");
    }
    g.output("out", blocks::moe(g, g.input("x", DType::F32, {kT, hidden}), spec, parts));
    const std::unique_ptr<Session> session = env.compile(g, w);
    const std::unique_ptr<Session> ops = env.compile_ops ? env.compile_ops(g, w) : nullptr;

    const Tensor64 router_w = to_f64(w.tensor("router")), bank = to_f64(w.tensor("gate_up"));
    const Tensor64 down = to_f64(w.tensor("down"));
    const auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
    for (const int64_t tokens : c.tokens) {
        CAPTURE(tokens);
        // Tokens whose k-th and (k+1)-th logits are within 0.05 are drawn again (a near tie may pick either at f16).
        HostTensor x = rng.uniform(DType::F32, {tokens, hidden});
        std::vector<std::vector<std::pair<double, int64_t>>> ranked(static_cast<size_t>(tokens));
        for (int64_t t = 0; t < tokens; ++t) {
            for (int attempt = 0;; ++attempt) {
                REQUIRE(attempt < 200);
                auto& row = ranked[static_cast<size_t>(t)];
                row.clear();
                for (int64_t e = 0; e < experts; ++e) {
                    double logit = 0;
                    for (int64_t k = 0; k < hidden; ++k)
                        logit += router_w[e * hidden + k] * x.data<float>()[t * hidden + k];
                    row.emplace_back(logit, e);
                }
                std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (top_k == experts ||
                    row[static_cast<size_t>(top_k - 1)].first - row[static_cast<size_t>(top_k)].first > 0.05)
                    break;
                const HostTensor redraw = rng.uniform(DType::F32, {1, hidden});
                std::copy(redraw.data<float>(), redraw.data<float>() + hidden, x.data<float>() + t * hidden);
            }
        }
        TensorMap out, again;
        session->run({{"x", x}}, out);
        session->run({{"x", x}}, again);
        // fp64: the picks' softmax weights renormalized (`norm`), their experts, the shared expert (weighed or not)
        const Tensor64 x64 = to_f64(x);
        const auto expected = [&](bool norm, bool weigh_shared) {
            Tensor64 result({tokens, hidden});
            for (int64_t t = 0; t < tokens; ++t) {
                const auto& row = ranked[static_cast<size_t>(t)];
                double z = 0, picked = 0;
                for (const auto& [logit, e] : row)
                    z += std::exp(logit - row[0].first);
                for (int64_t j = 0; j < top_k; ++j)
                    picked += std::exp(row[static_cast<size_t>(j)].first - row[0].first);
                for (int64_t j = 0; j < top_k; ++j) {
                    const int64_t e = row[static_cast<size_t>(j)].second;
                    const double wj = std::exp(row[static_cast<size_t>(j)].first - row[0].first) / (norm ? picked : z);
                    std::vector<double> h(static_cast<size_t>(inter));
                    for (int64_t n = 0; n < inter; ++n) {
                        double gate = 0, up = 0;
                        for (int64_t k = 0; k < hidden; ++k) {
                            gate += bank[(e * 2 * inter + n) * hidden + k] * x64[t * hidden + k];
                            up += bank[(e * 2 * inter + inter + n) * hidden + k] * x64[t * hidden + k];
                        }
                        h[static_cast<size_t>(n)] = silu(gate) * up;
                    }
                    for (int64_t k = 0; k < hidden; ++k) {
                        double y = 0;
                        for (int64_t n = 0; n < inter; ++n)
                            y += down[(e * hidden + k) * inter + n] * h[static_cast<size_t>(n)];
                        result[t * hidden + k] += wj * y;
                    }
                }
            }
            if (c.shared) {
                const Tensor64 sg = ref::map(ref::matmul(x64, to_f64(w.tensor("s_gate"))), silu);
                const Tensor64 su = ref::matmul(x64, to_f64(w.tensor("s_up")));
                const Tensor64 s = ref::matmul(ref::broadcast(sg, su, [](double a, double b) { return a * b; }),
                                               to_f64(w.tensor("s_down")));
                const Tensor64 gg = ref::matmul(x64, to_f64(w.tensor("s_gg")));
                for (int64_t t = 0; t < tokens; ++t) {
                    const double gate_t = weigh_shared ? 1.0 / (1.0 + std::exp(-gg[t])) : 1.0;
                    for (int64_t k = 0; k < hidden; ++k)
                        result[t * hidden + k] += gate_t * s[t * hidden + k];
                }
            }
            return result;
        };
        const HostTensor& got = out.at("out");
        const double rel = max_rel(got, expected(true, true));
        CAPTURE(rel);
        CHECK(rel < env.block_rel);
        const double gap = std::min(10 * env.block_rel, std::max(5 * rel, env.block_rel));
        CHECK(max_rel(got, expected(false, true)) > gap);
        if (c.shared) CHECK(max_rel(got, expected(true, false)) > gap);
        const HostTensor& twice = again.at("out");
        CHECK(std::memcmp(got.data<float>(), twice.data<float>(), static_cast<size_t>(got.numel()) * sizeof(float)) ==
              0);
        if (ops != nullptr) {
            TensorMap by_ops;
            ops->run({{"x", x}}, by_ops);
            const HostTensor& o = by_ops.at("out");
            CHECK(max_rel(o, expected(true, true)) < env.block_rel);
        }
    }
}

}  // namespace xs::test::moe

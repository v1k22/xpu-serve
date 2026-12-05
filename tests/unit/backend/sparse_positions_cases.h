#pragma once

// SparseAttention with the rows' positions on several axes (`at`, `pair_axes`: Qwen4 with images), on any backend:
// a group key rotates at its first row's position on the axis each frequency reads. Over random queries and keys past
// the budget (so the rotation moves the choice of groups), through prefill chunks and decode steps, a run with
// positions that equal each row's index on the axes the frequencies read gives the outputs of a run without
// positions bit for bit (the same angles, the same arithmetic); positions on other axes are not read; and a position
// that differs on an axis some frequencies read changes the outputs (planted: positions that are not read).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "backend_test_util.h"
#include "graph/graph.h"

namespace xs::test::sparse_positions {

struct Shapes {
    int64_t heads, kv_heads, dim, index_heads, index_dim, group, budget, rotary;
    std::vector<int64_t> steps;  // tokens fed a run: past budget + group - 1 in all
};

// Which of three axes each of `pairs` frequencies reads: Qwen's interleaved sections (time, height, width).
inline std::vector<int32_t> interleaved_axes(int64_t pairs) {
    std::vector<int32_t> axes(static_cast<size_t>(pairs), 0);
    for (int64_t i = 0; i < pairs; ++i)
        axes[static_cast<size_t>(i)] = static_cast<int32_t>(i % 3);
    return axes;
}

// The op over a KV slot, the indexer's slot and, with `axes`, a slot of the rows' positions on three axes.
inline graph::Graph sparse_graph(const Shapes& s, const std::vector<int32_t>* axes) {
    using namespace graph;
    Graph g;
    const int64_t half = s.index_dim / 2;
    const int slot = g.add_kv_slot(s.kv_heads, s.dim, 0, "layer0");
    const int index = g.add_kv_slot(1, half, 0, "layer0.indexer");
    const Value q = g.input("q", DType::F32, {kT, s.heads, s.dim});
    const auto [k, v] = g.kv_cache(slot, g.input("k", DType::F32, {kT, s.kv_heads, s.dim}),
                                   g.input("v", DType::F32, {kT, s.kv_heads, s.dim}));
    const Value iq = g.input("iq", DType::F32, {kT, s.index_heads, s.index_dim});
    const auto [ik, iv] =
        g.kv_cache(index, g.input("ik", DType::F32, {kT, 1, half}), g.input("iv", DType::F32, {kT, 1, half}));
    HostTensor key_norm(DType::F32, {s.index_dim});
    for (int64_t c = 0; c < s.index_dim; ++c)
        key_norm.data<float>()[c] = 0.5f + 0.01f * static_cast<float>(c);
    HostTensor inv_freq(DType::F32, {s.rotary / 2});
    for (int64_t i = 0; i < s.rotary / 2; ++i) {
        inv_freq.data<float>()[i] = static_cast<float>(std::pow(1e4, -2.0 * static_cast<double>(i) / s.rotary));
    }
    SparseAttentionAttrs a;
    a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.dim)));
    a.budget = s.budget;
    a.group = s.group;
    a.eps = 1e-6f;
    a.rotary_dim = s.rotary;
    const Value norm = g.constant(std::move(key_norm)), freq = g.constant(std::move(inv_freq));
    if (axes == nullptr) {
        g.output("out", g.sparse_attention(q, k, v, iq, ik, iv, norm, freq, a));
        return g;
    }
    const Value rows = g.input("at", DType::F32, {kT, 1, 3});
    const auto at = g.kv_cache(g.add_kv_slot(1, 3, 0, "layer0.indexer_at"), rows, rows);
    const Value pair_axes =
        g.constant(HostTensor::from_vector(DType::I32, {static_cast<int64_t>(axes->size())}, *axes));
    g.output("out", g.sparse_attention(q, k, v, iq, ik, iv, norm, freq, a, at.first, pair_axes));
    return g;
}

using Compile = std::function<std::unique_ptr<Session>(const graph::Graph&)>;
// Each row's position on the three axes from its index.
using Position = std::function<std::array<float, 3>(int64_t)>;

// The outputs of every step, with positions (`axes`, `position`) or without.
inline std::vector<HostTensor> run(const Compile& compile, const Shapes& s, const std::vector<int32_t>* axes,
                                   const Position& position) {
    const std::unique_ptr<Session> session = compile(sparse_graph(s, axes));
    TensorRng rng(29);
    std::vector<HostTensor> outs;
    int64_t first = 0;
    for (const int64_t n : s.steps) {
        TensorMap in, out;
        in["q"] = rng.uniform(DType::F32, {n, s.heads, s.dim});
        in["k"] = rng.uniform(DType::F32, {n, s.kv_heads, s.dim});
        in["v"] = rng.uniform(DType::F32, {n, s.kv_heads, s.dim});
        in["iq"] = rng.uniform(DType::F32, {n, s.index_heads, s.index_dim});
        in["ik"] = rng.uniform(DType::F32, {n, 1, s.index_dim / 2});
        in["iv"] = rng.uniform(DType::F32, {n, 1, s.index_dim / 2});
        if (axes != nullptr) {
            HostTensor at(DType::F32, {n, 1, 3});
            for (int64_t t = 0; t < n; ++t) {
                const std::array<float, 3> p = position(first + t);
                std::copy(p.begin(), p.end(), at.data<float>() + 3 * t);
            }
            in["at"] = std::move(at);
        }
        session->run(in, out);
        outs.push_back(out.at("out").clone());
        first += n;
    }
    return outs;
}

inline bool identical(const std::vector<HostTensor>& a, const std::vector<HostTensor>& b) {
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i) {
        same = a[i].nbytes() == b[i].nbytes() && std::memcmp(a[i].raw(), b[i].raw(), a[i].nbytes()) == 0;
    }
    return same;
}

inline double largest_gap(const std::vector<HostTensor>& a, const std::vector<HostTensor>& b) {
    double gap = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (int64_t j = 0; j < a[i].numel(); ++j) {
            gap = std::max(gap, static_cast<double>(std::fabs(a[i].data<float>()[j] - b[i].data<float>()[j])));
        }
    }
    return gap;
}

inline void positions_on_axes(const Compile& compile, const Shapes& s) {
    const int64_t pairs = s.rotary / 2;
    const std::vector<HostTensor> plain = run(compile, s, nullptr, {});
    const std::vector<int32_t> interleaved = interleaved_axes(pairs), width(static_cast<size_t>(pairs), 2);
    const auto f = [](int64_t j) { return static_cast<float>(j); };
    // A row's index on every axis: the angles of a run without positions.
    CHECK(identical(run(compile, s, &interleaved, [&](int64_t j) { return std::array<float, 3>{f(j), f(j), f(j)}; }),
                    plain));
    // Every frequency reads the width: the other axes are never read.
    CHECK(
        identical(run(compile, s, &width, [&](int64_t j) { return std::array<float, 3>{-5.0f, 3.0f, f(j)}; }), plain));
    // An image's height on the frequencies that read it: other group keys, other choices.
    const double moved = largest_gap(
        run(compile, s, &interleaved, [&](int64_t j) { return std::array<float, 3>{f(j), f(j % 7), f(j)}; }), plain);
    MESSAGE("positions moved on one axis: outputs differ by up to ", moved);
    CHECK(moved > 1e-3);
}

}  // namespace xs::test::sparse_positions

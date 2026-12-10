#pragma once

// Backend-agnostic cases for Candidates (graph.h): each row's k largest logits (larger first, equal ones the lower
// index first), its sums of exp(l - max) and exp((l - max) / t), and a draw from the whole row leaving one token out,
// against a reference in long double (a full sort, plain sums, the walk in index order). The ids and values must be
// the reference's exactly; the sums within f64 rounding (of a sum of up to a vocabulary's terms in any order); a draw
// may only differ where its point lies within f64
// rounding of a boundary between two tokens. Rows of every kind: spread, one token far ahead, flat, values tied over
// many tiles (all equal: a backend's slow path), tokens at -inf; widths around a backend's tiles and chunks, a
// vocabulary's.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "backend_test_util.h"

namespace xs::test::candidates {

using graph::Graph;

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
};

struct Draw {
    double u;  // < 0: none
    float t;   // <= 0: none
    int64_t x; // -1: none
};

inline std::vector<float> make_row(std::mt19937& rng, int64_t n, int kind) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> row(static_cast<size_t>(n));
    for (float& v : row) v = normal(rng);
    const auto at = [&] { return static_cast<size_t>(rng() % static_cast<uint32_t>(n)); };
    switch (kind) {
        case 0: for (float& v : row) v *= 3.0f; break;                                    // spread
        case 1: for (float& v : row) v *= 2.0f; row[at()] += 25.0f; row[at()] += 18.0f; break;  // one far ahead
        case 2: for (float& v : row) v *= 0.05f; break;                                   // flat
        case 3: for (float& v : row) v = std::round(v * 2.0f) / 2.0f; break;              // tied in runs
        case 4: std::fill(row.begin(), row.end(), 1.5f); break;                           // all equal
        case 5:                                                                           // masked tokens
            for (float& v : row) v = (rng() % 3 == 0) ? -std::numeric_limits<float>::infinity() : 4.0f * v;
            row[at()] = 2.0f;
            break;
        default: for (float& v : row) v *= 40.0f; break;                                  // very wide
    }
    return row;
}

struct Want {
    std::vector<float> values;
    std::vector<int32_t> ids;
    long double s = 0, st = 0;
    int64_t drawn = -1;
    long double margin = 0;  // the draw point's distance to its token's span edges, over st
};

inline Want reference(const std::vector<float>& row, int64_t k, const Draw& d) {
    const auto n = static_cast<int64_t>(row.size());
    std::vector<int32_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    Want w;
    for (int64_t i = 0; i < k; ++i) {
        w.ids.push_back(order[static_cast<size_t>(i)]);
        w.values.push_back(row[static_cast<size_t>(order[static_cast<size_t>(i)])]);
    }
    const long double m = row[static_cast<size_t>(order[0])];
    const auto weight = [&](int64_t i) { return std::exp((static_cast<long double>(row[i]) - m) / d.t); };
    for (int64_t i = 0; i < n; ++i) w.s += std::exp(static_cast<long double>(row[i]) - m);
    if (d.t > 0) {
        for (int64_t i = 0; i < n; ++i) w.st += weight(i);
    }
    if (d.u < 0 || d.t <= 0) return w;
    const long double total = w.st - (d.x >= 0 ? weight(d.x) : 0.0L);
    const long double point = static_cast<long double>(d.u) * total;
    long double run = 0;
    for (int64_t i = 0; i < n; ++i) {
        const long double wi = i == d.x ? 0.0L : weight(i);
        if (wi <= 0) continue;
        w.drawn = i;
        if (point < run + wi) {
            w.margin = std::min(point - run, run + wi - point) / w.st;
            break;
        }
        run += wi;
    }
    return w;
}

inline void against_reference(const Env& env) {
    struct Shape {
        int64_t rows, width, k;
    };
    const std::vector<Shape> shapes = {{1, 1, 1},     {2, 7, 7},        {3, 100, 16},    {1, 2047, 64},
                                       {2, 2048, 256}, {3, 2049, 64},    {1, 4097, 1024}, {8, 50000, 64},
                                       {1, 248320, 256}, {3, 248320, 64}};
    std::mt19937 rng(2024);
    int draws = 0, near_misses = 0;
    for (const Shape& sh : shapes) {
        for (int kind = 0; kind <= 6; ++kind) {
            CAPTURE(sh.width);
            CAPTURE(sh.k);
            CAPTURE(kind);
            std::vector<std::vector<float>> rows;
            std::vector<Draw> ds;
            HostTensor logits(DType::F32, {sh.rows, sh.width}), draws_t(DType::F32, {sh.rows, 4});
            for (int64_t r = 0; r < sh.rows; ++r) {
                rows.push_back(make_row(rng, sh.width, kind));
                std::copy(rows.back().begin(), rows.back().end(), logits.data<float>() + r * sh.width);
                const float temps[] = {1.0f, 0.7f, 1.6f, 0.0f};
                Draw d{std::uniform_real_distribution<double>(0.0, 1.0)(rng), temps[(r + kind) % 4],
                       (r % 2 == 1) ? static_cast<int64_t>(rng() % static_cast<uint32_t>(sh.width)) : -1};
                if ((r + kind) % 5 == 4) d.u = -1.0;  // the sums alone
                if (sh.width == 1) d.x = -1;
                ds.push_back(d);
                float* p = draws_t.data<float>() + r * 4;
                p[0] = d.u < 0 ? -1.0f : static_cast<float>(d.u);
                p[1] = d.u < 0 ? 0.0f : static_cast<float>(d.u - static_cast<double>(p[0]));
                p[2] = d.t;
                p[3] = static_cast<float>(d.x);
                ds.back().u = d.u < 0 ? -1.0 : static_cast<double>(p[0]) + static_cast<double>(p[1]);
            }
            Graph g;
            const Graph::CandidateValues c = g.candidates(g.input("logits", DType::F32, {sh.rows, sh.width}),
                                                          g.input("draws", DType::F32, {sh.rows, 4}), sh.k);
            g.output("values", c.values);
            g.output("ids", c.indices);
            g.output("sums", c.sums);
            g.output("drawn", c.drawn);
            TensorMap out;
            env.compile(g, MemoryWeights{})->run({{"logits", logits}, {"draws", draws_t}}, out);
            for (int64_t r = 0; r < sh.rows; ++r) {
                CAPTURE(r);
                const Want w = reference(rows[static_cast<size_t>(r)], sh.k, ds[static_cast<size_t>(r)]);
                const float* v = out.at("values").data<float>() + r * sh.k;
                const int32_t* id = out.at("ids").data<int32_t>() + r * sh.k;
                bool same_ids = true;
                for (int64_t i = 0; i < sh.k; ++i) {
                    const auto at = static_cast<size_t>(i);
                    same_ids = same_ids && id[i] == w.ids[at] && v[i] == w.values[at];
                }
                CHECK(same_ids);
                const float* s = out.at("sums").data<float>() + r * 6;
                const long double s1 = static_cast<long double>(s[0]) + s[1];
                const long double st = static_cast<long double>(s[2]) + s[3];
                CHECK(std::abs(s1 - w.s) <= 1e-10L * w.s);
                CHECK(std::abs(st - w.st) <= 1e-10L * w.st);
                const Draw& d = ds[static_cast<size_t>(r)];
                CHECK(s[4] == (d.x >= 0 ? rows[r][static_cast<size_t>(d.x)] : 0.0f));
                const int32_t drawn = out.at("drawn").data<int32_t>()[r];
                if (w.drawn < 0) {
                    CHECK(drawn == -1);
                    continue;
                }
                ++draws;
                if (drawn != w.drawn) {
                    ++near_misses;
                    CHECK(w.margin < 1e-9L);  // only within rounding of a boundary
                } else {
                    CHECK(s[5] == rows[r][static_cast<size_t>(drawn)]);
                }
            }
        }
    }
    MESSAGE("candidates: ", near_misses, " of ", draws, " draws on a neighbour within rounding of a boundary");
}

}  // namespace xs::test::candidates

#pragma once

// Backend-agnostic cases for Sample (graph.h): the token a row's draw picks, against the host's Sampler (the token
// Sampler::sample returns for the same logits, its stream's draw handed over by Sampler::uniform). A backend computing
// in f32 may land a draw within rounding of a boundary on the neighbouring candidate (the Sampler sums in f64), so
// each backend's test says how many such misses in a thousand draws it allows; greedy rows never miss.

#include <doctest/doctest.h>

#include <functional>
#include <memory>
#include <vector>

#include "backend_test_util.h"
#include "engine/sampler.h"

namespace xs::test::sample {

using graph::Graph;
using graph::Value;

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
    int misses_per_1000 = 0;
};

struct Setting {
    float temperature;
    int top_k;
    float top_p;
};

// Greedy two ways; every token in index order; top-k alone; top-p alone (over the whole row); both (S2 Pro's
// 0.8 / 30 / 0.9); a sharp temperature and a flat one. Widths 1, 7, 1000, 1024 (S2 Pro's codebooks) and 4096.
inline void against_sampler(const Env& env) {
    const std::vector<Setting> settings = {{0.0f, 0, 1.0f},   {0.7f, 1, 1.0f},    {1.0f, 0, 1.0f},
                                           {0.8f, 30, 1.0f},  {0.9f, 0, 0.5f},    {0.8f, 30, 0.9f},
                                           {0.2f, 50, 0.95f}, {2.0f, 200, 0.99f}, {1.3f, 4096, 1.0f}};
    constexpr int64_t kRows = 64;
    int64_t draws = 0, misses = 0;
    for (const int64_t width : {int64_t{1}, int64_t{7}, int64_t{1000}, int64_t{1024}, int64_t{4096}}) {
        for (size_t s = 0; s < settings.size(); ++s) {
            const Setting& set = settings[s];
            CAPTURE(width);
            CAPTURE(s);
            TensorRng rng(static_cast<uint32_t>(1000 * width + s));
            HostTensor logits = rng.uniform(DType::F32, {kRows, width}, 3.0f);
            for (int64_t r = 0; r < kRows; r += 5)  // a few rows with one token far ahead
                logits.data<float>()[r * width + (r * 31) % width] += 12.0f;
            SamplingParams p;
            p.temperature = set.temperature;
            p.top_k = set.top_k;
            p.top_p = set.top_p;
            p.seed = 77 + s;
            Sampler host(p);
            Sampler stream = host;  // the same stream: its draws for the device
            HostTensor draw(DType::F32, {kRows, 4});
            std::vector<int32_t> expected;
            for (int64_t r = 0; r < kRows; ++r) {
                float* d = draw.data<float>() + r * 4;
                d[0] = stream.greedy() ? 0.0f : static_cast<float>(stream.uniform());
                d[1] = set.temperature;
                d[2] = static_cast<float>(set.top_k);
                d[3] = set.top_p;
                std::vector<float> row(logits.data<float>() + r * width, logits.data<float>() + (r + 1) * width);
                expected.push_back(host.sample(row, {}, {}));
            }
            Graph g;
            g.output("tokens",
                     g.sample(g.input("logits", DType::F32, {kRows, width}), g.input("draws", DType::F32, {kRows, 4})));
            TensorMap out;
            env.compile(g, MemoryWeights{})->run({{"logits", logits}, {"draws", draw}}, out);
            const HostTensor& got = out.at("tokens");
            REQUIRE(got.dtype() == DType::I32);
            REQUIRE(got.numel() == kRows);
            int64_t here = 0;
            for (int64_t r = 0; r < kRows; ++r)
                here += got.data<int32_t>()[r] != expected[static_cast<size_t>(r)];
            if (host.greedy()) CHECK(here == 0);
            draws += kRows;
            misses += here;
        }
    }
    MESSAGE("sample: ", misses, " of ", draws, " draws on another token than the host's Sampler");
    CHECK(misses * 1000 <= env.misses_per_1000 * draws);
}

}  // namespace xs::test::sample

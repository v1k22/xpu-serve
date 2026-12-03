#pragma once

// Backend-agnostic cases for Conv2d, against an fp64 reference: Qwen3-ASR's audio front end (3 x 3, stride 2, padding
// 1, over one input channel and then many), and the 1-D convolutions of speech codecs (causal and dilated, depthwise,
// grouped), a symbolic batch, a decoder's 3 x 3 over a nearest-upsampled input (Conv2dAttrs::upsample), and a
// decoder's shapes the SYCL backend's matrix-engine kernel takes at f16 (rows of 16 pixels, channels in 16s: 4, 48 and
// 96 outputs, 1 x 1, from 576 channels, upsampled). Each backend's test file runs them with its own tolerance.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>

#include "backend_test_util.h"
#include "reference_ops.h"

namespace xs::test::conv {

using graph::Graph;
using graph::kT;
using graph::Value;

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
    double atol = 1e-5;
    double rtol = 1e-4;
};

struct Case {
    const char* name;
    Dims x, w;
    graph::Conv2dAttrs attrs;
    bool bias = true;
    bool symbolic_batch = false;
    float w_scale = 0.5f;  // the weights' range (smaller over many channels: outputs of the same size)
};

inline ref::Conv2dSpec spec_of(const graph::Conv2dAttrs& a) {
    return {a.stride_h, a.stride_w, a.pad_top, a.pad_bottom, a.pad_left, a.pad_right, a.dilation_h, a.dilation_w,
            a.groups};
}

inline void run_case(const Env& env, const Case& c, uint32_t seed) {
    const std::string name = c.name;
    CAPTURE(name);
    TensorRng rng(seed);
    const HostTensor x = rng.uniform(DType::F32, c.x, 2.0f);
    const HostTensor w = rng.uniform(DType::F32, c.w, c.w_scale);
    const HostTensor b = rng.uniform(DType::F32, {c.w[0]}, 1.0f);
    MemoryWeights weights;
    weights.add("w", w);
    weights.add("b", b);
    Graph g;
    Dims xin = c.x;
    if (c.symbolic_batch) xin[0] = kT;
    const Value out = g.conv2d(g.input("x", DType::F32, xin), g.weight(weights, "w"),
                               c.bias ? g.weight(weights, "b") : Value{}, c.attrs);
    g.output("out", out);
    TensorMap result;
    env.compile(g, weights)->run({{"x", x}}, result);
    const Tensor64 b64 = to_f64(b);
    Tensor64 x64 = to_f64(x);
    if (c.attrs.upsample > 1) {  // the upsampled map, materialized
        const int64_t u = c.attrs.upsample, h = c.x[2], w = c.x[3];
        Tensor64 up({c.x[0], c.x[1], h * u, w * u});
        for (int64_t i = 0; i < up.numel(); ++i) {
            const int64_t j = i % (w * u), r = i / (w * u) % (h * u), nc = i / (w * u) / (h * u);
            up[i] = x64[(nc * h + r / u) * w + j / u];
        }
        x64 = up;
    }
    const Tensor64 expected = ref::conv2d(x64, to_f64(w), c.bias ? &b64 : nullptr, spec_of(c.attrs));
    double worst = 0, scale = 0;
    for (int64_t i = 0; i < expected.numel(); ++i) {
        worst = std::max(worst, std::abs(result.at("out").data<float>()[i] - expected[i]));
        scale = std::max(scale, std::abs(expected[i]));
    }
    CAPTURE(worst);
    CAPTURE(scale);
    CHECK(all_close(result.at("out"), expected, env.atol, env.rtol));
}

inline void cases(const Env& env) {
    graph::Conv2dAttrs s2;  // Qwen3-ASR: 3 x 3, stride 2, padding 1
    s2.stride_h = s2.stride_w = 2;
    s2.pad_top = s2.pad_bottom = s2.pad_left = s2.pad_right = 1;
    graph::Conv2dAttrs causal;  // a codec's causal, dilated 1-D convolution: kernel 7, dilation 3, padded on the left
    causal.dilation_w = 3;
    causal.pad_left = 18;
    graph::Conv2dAttrs depthwise = causal;
    depthwise.dilation_w = 1;
    depthwise.pad_left = 6;
    depthwise.groups = 8;
    graph::Conv2dAttrs grouped;
    grouped.groups = 2;
    grouped.pad_top = grouped.pad_left = 1;
    graph::Conv2dAttrs pad1;  // a decoder's 3 x 3
    pad1.pad_top = pad1.pad_bottom = pad1.pad_left = pad1.pad_right = 1;
    graph::Conv2dAttrs up2 = pad1;  // a decoder's upsampler: over the input doubled
    up2.upsample = 2;
    const Case all[] = {
        {"one input channel, stride 2", {3, 1, 128, 100}, {16, 1, 3, 3}, s2},
        {"many channels, stride 2, odd sizes", {2, 16, 33, 25}, {8, 16, 3, 3}, s2},
        {"causal dilated 1-D", {2, 6, 1, 50}, {5, 6, 1, 7}, causal},
        {"depthwise 1-D", {2, 8, 1, 40}, {8, 1, 1, 7}, depthwise, false},
        {"grouped, padded on two sides only", {1, 6, 9, 10}, {4, 3, 3, 3}, grouped},
        {"symbolic batch", {4, 2, 8, 9}, {3, 2, 3, 3}, s2, true, true},
        {"over the input upsampled 2x", {1, 16, 7, 9}, {8, 16, 3, 3}, up2},
        {"a decoder's 3 x 3 into 48", {1, 32, 10, 32}, {48, 32, 3, 3}, pad1},
        {"a decoder's 3 x 3 into 96, rows past a block", {1, 16, 5, 80}, {96, 16, 3, 3}, pad1},
        {"a decoder's 3 x 3 into 4 (conv_out)", {1, 32, 9, 16}, {4, 32, 3, 3}, pad1},
        {"a decoder's 1 x 1", {1, 48, 6, 32}, {16, 48, 1, 1}, {}},
        {"a decoder's 3 x 3 from 576 channels", {1, 576, 4, 32}, {96, 576, 3, 3}, pad1, true, false, 0.05f},
        {"a decoder's 3 x 3 over the input upsampled 2x", {1, 32, 5, 16}, {48, 32, 3, 3}, up2},
    };
    uint32_t seed = 50;
    for (const Case& c : all) run_case(env, c, seed++);
}

// Snake over the channels of a codec's [1, C, 1, W] map and over the last axis, alphas of both signs and near zero
// (beta = 1 / (alpha + 1e-9) as DAC's); planted: the channels read along the wrong axis.
inline void snake(const Env& env) {
    TensorRng rng(71);
    for (const auto& [shape, axis] : {std::pair{Dims{1, 6, 1, 37}, 1}, std::pair{Dims{kT, 5}, 1}}) {
        Dims concrete = shape;
        if (concrete[0] == kT) concrete[0] = 9;
        const int64_t c = shape[static_cast<size_t>(axis)];
        const HostTensor x = rng.uniform(DType::F32, concrete, 4.0f);
        HostTensor alpha = rng.uniform(DType::F32, {c}, 3.0f);
        alpha.data<float>()[0] = 1e-4f;
        HostTensor beta(DType::F32, {c});
        for (int64_t i = 0; i < c; ++i) beta.data<float>()[i] = 1.0f / (alpha.data<float>()[i] + 1e-9f);
        MemoryWeights weights;
        weights.add("alpha", alpha);
        weights.add("beta", beta);
        Graph g;
        g.output("out", g.snake(g.input("x", DType::F32, shape), g.weight(weights, "alpha"), g.weight(weights, "beta"),
                                axis));
        TensorMap out;
        env.compile(g, weights)->run({{"x", x}}, out);
        const Tensor64 expected = ref::snake(to_f64(x), to_f64(alpha), to_f64(beta), static_cast<size_t>(axis));
        CHECK(all_close(out.at("out"), expected, env.atol, env.rtol));
        Tensor64 wrong = to_f64(x);  // channel i % C: the channels along the last axis
        for (int64_t i = 0; i < wrong.numel(); ++i) {
            const double s = std::sin(alpha.data<float>()[i % c] * wrong[i]);
            wrong[i] += beta.data<float>()[i % c] * s * s;
        }
        if (concrete.size() == 4) CHECK_FALSE(all_close(out.at("out"), wrong, env.atol, env.rtol));
    }
}

// planted: a kernel read flipped (convolution instead of cross-correlation) is not the op
inline void flipped_kernel_differs(const Env& env) {
    TensorRng rng(70);
    const HostTensor x = rng.uniform(DType::F32, {1, 2, 6, 6});
    const HostTensor w = rng.uniform(DType::F32, {3, 2, 3, 3});
    HostTensor flipped(DType::F32, w.shape());
    for (int64_t i = 0; i < w.numel(); ++i) {
        const int64_t v = i % 3, u = (i / 3) % 3, rest = i / 9;
        flipped.data<float>()[i] = w.data<float>()[rest * 9 + (2 - u) * 3 + (2 - v)];
    }
    MemoryWeights weights;
    weights.add("w", w);
    Graph g;
    g.output("out", g.conv2d(g.input("x", DType::F32, {1, 2, 6, 6}), g.weight(weights, "w"), Value{}, {}));
    TensorMap result;
    env.compile(g, weights)->run({{"x", x}}, result);
    CHECK_FALSE(all_close(result.at("out"), ref::conv2d(to_f64(x), to_f64(flipped), nullptr, {}), env.atol, env.rtol));
}

}  // namespace xs::test::conv

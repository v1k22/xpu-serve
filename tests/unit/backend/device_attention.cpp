// Attention through the stateful KV cache against the fp64 reference: head dims 64/128/256/512, GQA, sliding window,
// softcap, every attention path (the per-row kernel, GEMMs, the fused matrix-engine kernel, the paged decode kernel),
// over several steps of different T.
#include <doctest/doctest.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "device_test_support.h"
#include "quant/quant.h"
#include "reaching_cases.h"
#include "reference_ops.h"
#include "util/error.h"

using namespace xs;
using namespace xs::graph;
using xs::test::Tensor64;
using xs::test::to_f64;
namespace dev = xs::test::device;

namespace {

const dev::Tolerance kAttention = dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3});
// A quantized KV cache against the reference over the values its formats store. int8: a code the device rounds the
// other way at a .5 tie moves one key. TurboQuant: the device stores the host's bits, and attends in the rotated
// domain, which rounds differently.
const dev::Tolerance kAttentionQuantized = dev::tolerance({1e-4, 1e-4}, {4e-3, 4e-3});
using quant::KvFormat;
const quant::KvFormats kI8{KvFormat::I8, KvFormat::I8};
const quant::KvFormats kTurboFormats[] = {{KvFormat::Turbo4, KvFormat::Turbo4},
                                          {KvFormat::Turbo3, KvFormat::Turbo3},
                                          {KvFormat::Turbo2, KvFormat::Turbo2},
                                          {KvFormat::I8, KvFormat::Turbo4},
                                          {KvFormat::I8, KvFormat::Turbo3},
                                          {KvFormat::I8, KvFormat::Turbo2}};

struct AttentionCase {
    int64_t heads = 4;
    int64_t kv_heads = 4;
    int64_t head_dim = 64;
    int64_t window = 0;
    float softcap = 0.0f;
    float scale = 0.0f;  // 0 = 1/sqrt(head_dim)
    std::string impl = "auto";
    std::vector<int64_t> steps{5, 1, 3};
    size_t unchecked = 0;  // the first steps only fill the cache: their outputs are not compared
    quant::KvFormats kv;  // --kv-dtype
    std::string kv_chunk;  // the backend's kv_chunk option ("": its default)
    bool causal = true;
    bool quantized() const { return kv.k != KvFormat::Float; }
};

std::string describe(const AttentionCase& c) {
    return str_cat("D", c.head_dim, " H", c.heads, "/", c.kv_heads, " w", c.window, " cap", c.softcap, " ", c.impl,
                   c.quantized() ? " kv " + quant::kv_formats_name(c.kv) : "", c.causal ? "" : " not causal");
}

float scale_of(const AttentionCase& c) {
    return c.scale > 0 ? c.scale : 1.0f / std::sqrt(static_cast<float>(c.head_dim));
}

Graph attention_graph(const AttentionCase& c) {
    Graph g;
    const int slot = g.add_kv_slot(c.kv_heads, c.head_dim, c.window, "layer0");
    const Value q = g.input("q", DType::F32, {kT, c.heads, c.head_dim});
    const auto [k_all, v_all] = g.kv_cache(slot, g.input("k", DType::F32, {kT, c.kv_heads, c.head_dim}),
                                           g.input("v", DType::F32, {kT, c.kv_heads, c.head_dim}));
    g.output("out", g.attention(q, k_all, v_all, AttentionAttrs{scale_of(c), c.window, c.softcap, c.causal}));
    return g;
}

void append_rows(Tensor64& all, const HostTensor& rows) {
    const Tensor64 r = to_f64(rows);
    if (all.shape.empty()) all.shape = r.shape, all.shape[0] = 0;
    all.data.insert(all.data.end(), r.data.begin(), r.data.end());
    all.shape[0] += r.shape[0];
}

HostTensor stored_values(const HostTensor& x, KvFormat format) {
    HostTensor r = x.clone();
    quant::round_trip_kv(format, r.data<float>(), r.numel() / r.shape().back(), r.shape().back());
    return r;
}

// Runs every step of `c` through one session. Returns false at the first step whose output is not within `tol` of
// the reference computed with `reference_spec`, over the values the cache's formats store when `rounded_reference`.
bool attention_matches(const AttentionCase& c, const test::ref::AttentionSpec& reference_spec, dev::Tolerance tol,
                       uint32_t seed, bool rounded_reference = true) {
    test::TensorRng rng(seed);
    SessionOptions options = dev::options(8192);
    options.extra["attention"] = c.impl;
    if (!c.kv_chunk.empty()) options.extra["kv_chunk"] = c.kv_chunk;
    options.kv = c.kv;
    const quant::KvFormats stored = rounded_reference ? c.kv : quant::KvFormats{};
    const auto session = dev::backend().compile(attention_graph(c), test::MemoryWeights{}, options);
    Tensor64 k_all, v_all;
    bool ok = true;
    for (size_t step = 0; step < c.steps.size(); ++step) {
        const int64_t t = c.steps[step];
        const HostTensor q = rng.uniform(DType::F32, {t, c.heads, c.head_dim});
        const HostTensor k = rng.uniform(DType::F32, {t, c.kv_heads, c.head_dim});
        const HostTensor v = rng.uniform(DType::F32, {t, c.kv_heads, c.head_dim});
        append_rows(k_all, stored_values(k, stored.k));
        append_rows(v_all, stored_values(v, stored.v));
        TensorMap out;
        session->run({{"q", q}, {"k", k}, {"v", v}}, out);
        if (step < c.unchecked) continue;
        const Tensor64 expected = test::ref::attention(to_f64(q), k_all, v_all, reference_spec);
        ok = dev::close(str_cat("attention ", describe(c)), out.at("out"), expected, tol) && ok;
    }
    return ok;
}

bool attention_matches(const AttentionCase& c, uint32_t seed) {
    return attention_matches(c, {scale_of(c), c.window, c.softcap, 0, c.causal},
                             c.quantized() ? kAttentionQuantized : kAttention, seed);
}

}  // namespace

TEST_SUITE("device attention" * doctest::skip(!dev::enabled())) {
    TEST_CASE("causal attention with GQA for head dims 64, 128, 256 and 512, every lowering") {
        for (const int64_t head_dim : {64, 128, 256, 512}) {
            for (const auto& [heads, kv_heads] : {std::pair<int64_t, int64_t>{4, 4}, {8, 2}, {8, 1}}) {
                for (const std::string& impl : dev::attention_impls()) {
                    AttentionCase c;
                    c.head_dim = head_dim;
                    c.heads = heads;
                    c.kv_heads = kv_heads;
                    c.impl = impl;
                    CAPTURE(describe(c));
                    CHECK(attention_matches(c, static_cast<uint32_t>(head_dim + heads * 10 + kv_heads)));
                }
            }
        }
    }

    TEST_CASE("a single head wider than the fused kernels': 1152 channels over an image's pixels (a VAE's)") {
        test::TensorRng rng(73);
        for (const int64_t tokens : {int64_t{16}, int64_t{300}}) {
            CAPTURE(tokens);
            const int64_t d = 1152;
            const HostTensor q = rng.uniform(DType::F32, {tokens, 1, d});
            const HostTensor k = rng.uniform(DType::F32, {tokens, 1, d});
            const HostTensor v = rng.uniform(DType::F32, {tokens, 1, d});
            graph::AttentionAttrs attrs;
            attrs.causal = false;
            attrs.scale = 1.0f / std::sqrt(static_cast<float>(d));
            graph::Graph g;
            g.output("out", g.attention(g.input("q", DType::F32, {tokens, 1, d}), g.input("k", DType::F32, {tokens, 1, d}),
                                        g.input("v", DType::F32, {tokens, 1, d}), attrs));
            const HostTensor out = dev::run(g, test::MemoryWeights{}, {{"q", q}, {"k", k}, {"v", v}}).at("out");
            test::ref::AttentionSpec spec;
            spec.scale = attrs.scale;
            spec.causal = false;
            CHECK(dev::close("attention d1152", out, test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec),
                             kAttention));
        }
    }

    TEST_CASE("reaching ahead (an image's rows both ways) on every lowering, with an f16 and a quantized cache") {
        for (const test::reaching::Case& c : test::reaching::cases()) {
            for (const std::string& impl : dev::attention_impls()) {
                for (const bool quantized : {false, true}) {
                    CAPTURE(test::reaching::describe(c));
                    CAPTURE(impl);
                    CAPTURE(quantized);
                    SessionOptions options = dev::options(8192);
                    options.extra["attention"] = impl;
                    if (quantized) options.kv = kI8;
                    const auto session = dev::backend().compile(test::reaching::graph_of(c), test::MemoryWeights{},
                                                                options);
                    test::reaching::run(c, *session, 71, [&](size_t step, const HostTensor& out,
                                                             const Tensor64& expected, const Tensor64& planted) {
                        CAPTURE(step);
                        // int8 codes move the scores a little; the reference is over the exact values.
                        const dev::Tolerance tol = quantized ? dev::Tolerance{0.05, 0.05} : kAttention;
                        CHECK(dev::close(str_cat("reaching ", test::reaching::describe(c), " ", impl), out, expected,
                                         tol));
                        if (c.window > 0 && step == 1 && !quantized) {
                            CHECK_FALSE(dev::close("planted", out, planted, tol));
                        }
                    });
                }
            }
        }
    }

    TEST_CASE("few-token steps whose rows share a KV head: 3 and 6 heads to one, several tokens a work-group") {
        // A verify of 2 to 8 tokens over a cache: the per-row kernel serves several tokens' heads per work-group,
        // the last group short when the tokens do not divide.
        for (const int64_t head_dim : {64, 128, 256}) {
            for (const auto& [heads, kv_heads] : {std::pair<int64_t, int64_t>{24, 8}, {6, 1}, {12, 2}}) {
                for (const int64_t window : {int64_t{0}, int64_t{6}}) {
                    AttentionCase c;
                    c.head_dim = head_dim;
                    c.heads = heads;
                    c.kv_heads = kv_heads;
                    c.window = window;
                    c.impl = "rows";
                    c.steps = {13, 1, 2, 3, 5, 8, 7};
                    CAPTURE(describe(c));
                    CHECK(attention_matches(c, static_cast<uint32_t>(head_dim + heads + window)));
                    // Over a cache long enough for the splits to make up for the work-groups the shared rows leave:
                    // the rows of several tokens' heads read each key once.
                    c.steps = {4600, 1, 2, 3, 5, 8, 7};
                    c.unchecked = 1;
                    CHECK(attention_matches(c, static_cast<uint32_t>(7 + head_dim + heads + window)));
                }
            }
        }
    }

    TEST_CASE("sliding window over a prefill longer than the window, then decode steps") {
        for (const int64_t head_dim : {64, 256, 512}) {
            for (const std::string& impl : dev::attention_impls()) {
                AttentionCase c;
                c.head_dim = head_dim;
                c.heads = 8;
                c.kv_heads = 2;
                c.window = 16;
                c.impl = impl;
                c.steps = {37, 1, 1, 4};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(100 + head_dim)));
            }
        }
    }

    TEST_CASE("not causal with a window (a drafter's block): steps of up to the window, every lowering and KV format") {
        for (const int64_t head_dim : {64, 128}) {
            for (const std::string& impl : dev::attention_impls()) {
                std::vector<quant::KvFormats> formats{{}, kI8};
                if (head_dim == 128) formats.insert(formats.end(), std::begin(kTurboFormats), std::end(kTurboFormats));
                for (const quant::KvFormats& kv : formats) {
                    AttentionCase c;
                    c.head_dim = head_dim;
                    c.heads = 8;
                    c.kv_heads = 2;
                    c.window = 16;
                    c.causal = false;
                    c.impl = impl;
                    c.kv = kv;
                    c.steps = {16, 9, 16, 1, 8, 16};
                    CAPTURE(describe(c));
                    CHECK(attention_matches(c, static_cast<uint32_t>(900 + head_dim)));
                }
            }
        }
        AttentionCase c;
        c.window = 6;
        c.causal = false;
        c.steps = {6, 4, 5};
        CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0, false}, kAttention, 950));
        CHECK_FALSE(attention_matches(c, {scale_of(c), c.window, 0.0, 1, false}, kAttention, 950));
        CHECK_FALSE(attention_matches(c, {scale_of(c), c.window, 0.0, 0, true}, kAttention, 950));
    }

    TEST_CASE("not causal with a window, steps longer than it: as far after a query as before, every lowering") {
        for (const std::string& impl : dev::attention_impls()) {
            for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8, kTurboFormats[1]}) {
                AttentionCase c;
                c.head_dim = kv == kTurboFormats[1] ? 128 : 64;
                c.heads = 8;
                c.kv_heads = 2;
                c.window = 16;
                c.causal = false;
                c.impl = impl;
                c.kv = kv;
                c.steps = {70, 1, 37};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, 960));
                test::ref::AttentionSpec one_sided{scale_of(c), c.window, 0.0, 0, false};
                one_sided.one_sided = true;
                CHECK_FALSE(attention_matches(c, one_sided, c.quantized() ? kAttentionQuantized : kAttention, 960));
            }
        }
    }

    TEST_CASE("decode over a long cache, whole and windowed (split across work-groups on SYCL)") {
        for (const int64_t window : {0, 1100}) {
            for (const std::string& impl : dev::attention_impls()) {
                AttentionCase c;
                c.head_dim = 128;
                c.heads = 8;
                c.kv_heads = 2;
                c.window = window;
                c.impl = impl;
                c.steps = {2100, 1, 2};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(400 + window)));
            }
        }
    }

    TEST_CASE("scale 1 (q/k-normed models) and logit softcap with and without a window") {
        for (const int64_t window : {0, 4}) {
            AttentionCase c;
            c.head_dim = 256;
            c.heads = 4;
            c.kv_heads = 2;
            c.window = window;
            c.softcap = 20.0f;
            c.scale = 1.0f;
            CAPTURE(describe(c));
            CHECK(attention_matches(c, static_cast<uint32_t>(200 + window)));
        }
        AttentionCase no_cap;
        no_cap.head_dim = 512;
        no_cap.scale = 1.0f;
        no_cap.window = 3;
        CHECK(attention_matches(no_cap, 210));
    }

    TEST_CASE("planted bug: a reference whose window is one key wider must not match") {
        for (const std::string& impl : dev::attention_impls()) {
            AttentionCase c;
            c.window = 3;
            c.impl = impl;
            c.steps = {8, 1};
            CAPTURE(impl);
            CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, kAttention, 300));
            CHECK_FALSE(attention_matches(c, {scale_of(c), c.window, 0.0, 1}, kAttention, 300));
        }
    }

    TEST_CASE("int8 KV cache: head dims 64, 256 and 512, GQA, windows, long decode, both lowerings") {
        for (const std::string& impl : dev::attention_impls()) {
            for (const int64_t head_dim : {64, 256, 512}) {
                AttentionCase c;
                c.head_dim = head_dim;
                c.heads = 8;
                c.kv_heads = 2;
                c.impl = impl;
                c.kv = kI8;
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(500 + head_dim)));
                c.window = 16;
                c.steps = {37, 1, 1, 4};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(600 + head_dim)));
            }
            for (const int64_t window : {0, 1100}) {
                AttentionCase c;
                c.head_dim = 128;
                c.heads = 8;
                c.kv_heads = 1;
                c.window = window;
                c.softcap = 30.0f;
                c.impl = impl;
                c.kv = kI8;
                c.steps = {2100, 1, 2};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(700 + window)));
            }
        }
    }

    TEST_CASE("planted bug: int8 KV output must not match the reference over the unrounded keys and values") {
        if (dev::is_f16()) return;  // f16 rounding is as large as the int8 error: only f32 can tell them apart
        for (const std::string& impl : dev::attention_impls()) {
            AttentionCase c;
            c.impl = impl;
            c.kv = kI8;
            CAPTURE(impl);
            CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, kAttentionQuantized, 800));
            CHECK_FALSE(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, kAttentionQuantized, 800, false));
        }
    }

    TEST_CASE("TurboQuant KV cache: head dims 128, 256 and 512, GQA, windows, long decode, every lowering") {
        for (const std::string& impl : dev::attention_impls()) {
            for (const quant::KvFormats& kv : kTurboFormats) {
                for (const int64_t head_dim : {128, 256, 512}) {
                    AttentionCase c;
                    c.head_dim = head_dim;
                    c.heads = 8;
                    c.kv_heads = 2;
                    c.impl = impl;
                    c.kv = kv;
                    CAPTURE(describe(c));
                    CHECK(attention_matches(c, static_cast<uint32_t>(1500 + head_dim)));
                    c.window = 16;
                    c.steps = {37, 1, 1, 4};
                    CAPTURE(describe(c));
                    CHECK(attention_matches(c, static_cast<uint32_t>(1600 + head_dim)));
                }
            }
            for (const int64_t window : {0, 1100}) {
                AttentionCase c;
                c.head_dim = 256;
                c.heads = 8;
                c.kv_heads = 1;
                c.window = window;
                c.softcap = 30.0f;
                c.impl = impl;
                c.kv = kTurboFormats[0];
                c.steps = {2100, 1, 2};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(1700 + window)));
            }
        }
    }

    TEST_CASE("a quantized KV cache longer than a chunk of keys: the fused kernel over its chunks, merged") {
        // f32 (no chunks: they are f16's): over 300 keys an int8 code the device rounds the other way at a tie moves
        // the output by up to 4e-4.
        const dev::Tolerance tol = dev::tolerance({1e-3, 1e-3}, {4e-3, 4e-3});
        for (const std::string& impl : dev::attention_impls()) {
            for (const quant::KvFormats& kv : {kI8, kTurboFormats[0], kTurboFormats[3]}) {
                for (const int64_t window : {0, 40}) {
                    AttentionCase c;
                    c.head_dim = 128;
                    c.heads = 8;
                    c.kv_heads = 2;
                    c.window = window;
                    c.impl = impl;
                    c.kv = kv;
                    c.kv_chunk = "64";
                    c.steps = {300, 20, 1, 9};
                    CAPTURE(describe(c));
                    const uint32_t seed = static_cast<uint32_t>(2000 + window);
                    CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, tol, seed));
                }
            }
        }
    }

    TEST_CASE("TurboQuant KV cache: a query that sees one key reads the value the host stores for it") {
        // A window of one: each output row is its own value row as the cache stores it, so a code or a norm the
        // device rounds otherwise than quant::turbo::quantize_group shows up whole.
        const dev::Tolerance exact = dev::tolerance({2e-5, 2e-5}, {4e-3, 4e-3});
        for (const std::string& impl : dev::attention_impls()) {
            for (const quant::KvFormats& kv : kTurboFormats) {
                AttentionCase c;
                c.head_dim = 256;
                c.heads = 4;
                c.kv_heads = 4;
                c.window = 1;
                c.impl = impl;
                c.kv = kv;
                c.steps = {700, 3, 1};
                CAPTURE(describe(c));
                CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, exact, 1800));
            }
        }
    }

    TEST_CASE("paged decode attention at head_dim 256: 1 to 16 rows, 4, 6 and 8 heads a KV head, f16 and int8") {
        // From a cache shorter than a tile through rows of every count past it; then past 64 tiles, where a row's
        // splits take two tiles each and a step's rows on both sides of 4096 keys run in two classes of work-groups.
        for (const auto& [heads, kv_heads] : {std::pair<int64_t, int64_t>{16, 4}, {24, 4}, {16, 2}}) {
            for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8}) {
                AttentionCase c;
                c.head_dim = 256;
                c.heads = heads;
                c.kv_heads = kv_heads;
                c.impl = "paged";
                c.kv = kv;
                c.scale = 0.0625f;
                c.steps = {5};
                for (int64_t t = 1; t <= 16; ++t)
                    c.steps.push_back(t);
                CAPTURE(describe(c));
                const auto seed = static_cast<uint32_t>(3000 + heads * 10 + kv_heads + (c.quantized() ? 1 : 0));
                CHECK(attention_matches(c, seed));
                c.steps = {4090, 16, 1, 3, 8};
                c.unchecked = 1;
                CHECK(attention_matches(c, seed + 100));
            }
        }
    }

    TEST_CASE("flash256 prefill attention at head_dim 256: chunks of 16 to 2048 rows, 4, 6 and 8 heads a KV head") {
        // Chunks over no prefix, then ending at one tile, then after it; a chunk after a long prefix and one short of
        // a work-group's rows; 2,048 rows at once. f16 and int8 caches; the last wave split over the blocks' tiles.
        for (const auto& [heads, kv_heads] : {std::pair<int64_t, int64_t>{16, 4}, {24, 4}, {16, 2}}) {
            for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8}) {
                AttentionCase c;
                c.head_dim = 256;
                c.heads = heads;
                c.kv_heads = kv_heads;
                c.impl = "flash";
                c.kv = kv;
                c.scale = 0.0625f;
                c.steps = {16, 48, 600};
                CAPTURE(describe(c));
                const auto seed = static_cast<uint32_t>(4000 + heads * 10 + kv_heads + (c.quantized() ? 1 : 0));
                CHECK(attention_matches(c, seed));
                c.steps = {3000, 100, 37};
                c.unchecked = 1;
                CHECK(attention_matches(c, seed + 100));
                if (heads == 24) {
                    c.steps = {2048};
                    c.unchecked = 0;
                    CHECK(attention_matches(c, seed + 200));
                }
            }
        }
    }

    TEST_CASE("paged decode attention over segments of several sequences: each one's rows as its own steps give") {
        for (const auto& [heads, kv_heads] : {std::pair<int64_t, int64_t>{24, 4}, {16, 2}}) {
            for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8}) {
                CAPTURE(heads);
                CAPTURE(kv_heads);
                CAPTURE(quant::kv_formats_name(kv));
                constexpr int64_t d = 256;
                Graph g;
                g.allow_segments();
                const int slot = g.add_kv_slot(kv_heads, d, 0, "layer0");
                const auto [k_all, v_all] = g.kv_cache(slot, g.input("k", DType::F32, {kT, kv_heads, d}),
                                                       g.input("v", DType::F32, {kT, kv_heads, d}));
                g.output("out",
                         g.attention(g.input("q", DType::F32, {kT, heads, d}), k_all, v_all, AttentionAttrs{0.0625f}));
                SessionOptions options = dev::options(8192);
                options.extra["attention"] = "paged";
                options.kv = kv;
                options.sequences = 3;
                const auto shared = dev::backend().compile(g, test::MemoryWeights{}, options);
                options.sequences = 1;
                std::vector<std::unique_ptr<Session>> alone;
                for (int s = 0; s < 3; ++s)
                    alone.push_back(dev::backend().compile(g, test::MemoryWeights{}, options));
                test::TensorRng rng(static_cast<uint32_t>(3500 + heads + kv_heads));
                const auto inputs = [&](int64_t t) {
                    TensorMap in;
                    in["q"] = rng.uniform(DType::F32, {t, heads, d});
                    in["k"] = rng.uniform(DType::F32, {t, kv_heads, d});
                    in["v"] = rng.uniform(DType::F32, {t, kv_heads, d});
                    return in;
                };
                const auto rows = [](const std::vector<HostTensor>& parts) {
                    std::vector<float> all;
                    Dims shape = parts[0].shape();
                    shape[0] = 0;
                    for (const HostTensor& p : parts) {
                        all.insert(all.end(), p.data<float>(), p.data<float>() + p.numel());
                        shape[0] += p.dim(0);
                    }
                    return HostTensor::from_vector(DType::F32, shape, all);
                };
                for (int s = 0; s < 3; ++s) {  // prefills of 37, 70 and 300 tokens
                    const TensorMap in = inputs(int64_t{37} + 33 * s + (s == 2 ? 197 : 0));
                    TensorMap got, want;
                    shared->use(s);
                    shared->run(in, got);
                    alone[static_cast<size_t>(s)]->run(in, want);
                }
                const std::vector<std::vector<Segment>> steps = {
                    {{0, 1}, {1, 1}, {2, 1}}, {{2, 3}, {0, 1}}, {{1, 16}}, {{0, 4}, {1, 2}, {2, 8}}, {{2, 1}, {0, 16}}};
                for (const std::vector<Segment>& segs : steps) {
                    CAPTURE(segs.size());
                    std::vector<TensorMap> parts;
                    std::vector<HostTensor> want;
                    for (const Segment& seg : segs) {
                        parts.push_back(inputs(seg.tokens));
                        TensorMap own;
                        alone[static_cast<size_t>(seg.sequence)]->run(parts.back(), own);
                        want.push_back(own.at("out"));
                    }
                    TensorMap in, got;
                    for (const char* name : {"q", "k", "v"}) {
                        std::vector<HostTensor> p;
                        for (const TensorMap& part : parts)
                            p.push_back(part.at(name));
                        in[name] = rows(p);
                    }
                    if (segs.size() == 1) {
                        shared->use(segs[0].sequence);
                        shared->run(in, got);
                    } else {
                        shared->run_segments(0, segs, in, got, {});
                    }
                    const HostTensor expected = rows(want);
                    REQUIRE(got.at("out").numel() == expected.numel());
                    CHECK(dev::close("segments", got.at("out"), to_f64(expected), kAttention));
                }
            }
        }
    }

    TEST_CASE("multi-row attention at head_dim 64 and 128 (2, 4 and 8 rows) on flash_attention") {
        // Covers the block-drafter and multi-row decode crossover where Auto takes flash_attention at head_dim <= 128:
        // causal and non-causal, sliding window and full context, f16 and int8 KV, and a cache long enough to split.
        for (const int64_t head_dim : {64, 128}) {
            for (const bool causal : {true, false}) {
                for (const int64_t window : {int64_t{0}, int64_t{32}}) {
                    for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8}) {
                        AttentionCase c;
                        c.heads = 16;
                        c.kv_heads = 4;
                        c.head_dim = head_dim;
                        c.window = window;
                        c.causal = causal;
                        c.kv = kv;
                        c.steps = {40, 2, 4, 8};
                        c.unchecked = 1;
                        CAPTURE(describe(c));
                        CHECK(attention_matches(c, static_cast<uint32_t>(3700 + head_dim + window + (causal ? 1 : 0))));
                    }
                }
            }
        }
        // DFlash 2 / DSpine block shape (32/8 heads of 128, window 2048, 8 rows) over a cache that exceeds the window
        // and splits across work-groups.
        for (const bool causal : {false, true}) {
            for (const quant::KvFormats& kv : {quant::KvFormats{}, kI8}) {
                AttentionCase c;
                c.heads = 32;
                c.kv_heads = 8;
                c.head_dim = 128;
                c.window = 2048;
                c.causal = causal;
                c.kv = kv;
                c.steps = {2100, 8};
                c.unchecked = 1;
                CAPTURE(describe(c));
                CHECK(attention_matches(c, static_cast<uint32_t>(3900 + (causal ? 1 : 0))));
            }
        }
    }

    TEST_CASE("planted bug: TurboQuant KV output must not match the reference over the unrounded keys and values") {
        for (const std::string& impl : dev::attention_impls()) {
            for (const quant::KvFormats& kv : kTurboFormats) {
                AttentionCase c;
                c.head_dim = 128;
                c.impl = impl;
                c.kv = kv;
                CAPTURE(describe(c));
                CHECK(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, kAttentionQuantized, 1900));
                CHECK_FALSE(attention_matches(c, {scale_of(c), c.window, 0.0, 0}, kAttentionQuantized, 1900, false));
            }
        }
    }
}

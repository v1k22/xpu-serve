// A q8 head's argmax in two stages on the GPU backend under test (XS_DEVICE_TEST_DEVICE; sycl_two_stage_head.cpp,
// backend option two_stage_head): the argmax and its logit a run asking for the argmax alone gives are the q8 head's
// own (the same session asked for the logits), at one and two rows; over rows the copy certifies and rows it cannot
// (many columns within its error of the best, ties between columns), which run the q8 head.
#include <algorithm>
#include <random>

#include "../io/gguf_test_util.h"
#include "device_test_support.h"
#include "quant/quant.h"

namespace dev = xs::test::device;

namespace xs {
namespace {

using graph::Graph;
using graph::kT;

// A head of `n` columns over `k`: random rows, and `near` rows (from column 1000 on) that are one row with noise
// below the copy's error, `ties` exact copies of it beside them; a pack's q8, or GGUF's Q8_0 (`block`).
test::MemoryWeights head_weights(int64_t n, int64_t k, int64_t near, int64_t ties, uint32_t seed, bool block) {
    test::TensorRng rng(seed);
    HostTensor w = rng.uniform(DType::F32, {n, k}, 0.05f);
    std::mt19937 noise(seed);
    std::uniform_real_distribution<float> tiny(-2e-4f, 2e-4f);
    for (int64_t j = 0; j < near + ties; ++j) {
        float* row = w.data<float>() + (1000 + j) * k;
        for (int64_t c = 0; c < k; ++c) row[c] = w.data<float>()[c] + (j < near ? tiny(noise) : 0.0f);
    }
    test::MemoryWeights out;
    if (block) {
        std::vector<float> decoded(static_cast<size_t>(n * k));
        const std::string bytes = test::encode_q8_0(w.data<float>(), n * k, decoded.data());
        out.add_block("head", BlockFormat::Q8_0, {n, k}, std::vector<uint8_t>(bytes.begin(), bytes.end()));
    } else {
        out.add_quantized("head", quant::quantize(w.view(), DType::Q8, 32));
    }
    return out;
}

}  // namespace
}  // namespace xs

TEST_SUITE("device two-stage head" * doctest::skip(!dev::enabled())) {
    TEST_CASE("a q8 head's argmax in two stages: the q8 head's, at one and two rows; rows it cannot certify too") {
        using namespace xs;
        constexpr int64_t kN = 70000, kK = 512;
        struct Case {
            int64_t near, ties;
            uint32_t seed;
            bool block;
        };
        for (const Case c : {Case{0, 0, 3, false}, Case{0, 3, 4, false}, Case{3000, 0, 5, false},
                             Case{2000, 2, 6, false}, Case{0, 0, 7, true}, Case{2500, 1, 8, true}}) {
            CAPTURE(c.near);
            CAPTURE(c.ties);
            CAPTURE(c.block);
            const test::MemoryWeights w = head_weights(kN, kK, c.near, c.ties, c.seed, c.block);
            Graph g;
            const graph::Value logits = g.matmul(g.input("x", DType::F32, {kT, kK}), g.weight(w, "head"));
            g.output("logits", logits);
            g.output("argmax", g.reshape(g.topk(logits, 1).second, {kT}));
            for (const std::string mode : {"on", "off"}) {
                CAPTURE(mode);
                SessionOptions o = dev::options();
                o.extra["two_stage_head"] = mode;
                const auto session = dev::backend().compile(g, w, o);
                test::TensorRng rng(c.seed + 100);
                for (const int64_t rows : {int64_t{1}, int64_t{2}, int64_t{3}}) {
                    for (int trial = 0; trial < 4; ++trial) {
                        CAPTURE(rows);
                        CAPTURE(trial);
                        HostTensor x = rng.uniform(DType::F32, {rows, kK});
                        if (c.near + c.ties > 0 && trial % 2 == 0) {  // aim at the near rows: their logits lead
                            const HostTensor& dense = w.tensor("head");
                            const float* near = dense.data<float>() + 1000 * kK;
                            for (int64_t r = 0; r < rows; ++r) {
                                float* xr = x.data<float>() + r * kK;
                                for (int64_t col = 0; col < kK; ++col) xr[col] = 30.0f * near[col];
                            }
                        }
                        TensorMap all, top;
                        const std::string logits_only[] = {"logits"};
                        session->run(0, {{"x", x}}, all, logits_only);
                        const std::string argmax_only[] = {"argmax"};
                        session->run(0, {{"x", x}}, top, argmax_only);
                        REQUIRE(top.count("logits") == 0);
                        const float* l = all.at("logits").data<float>();
                        for (int64_t r = 0; r < rows; ++r) {
                            const int64_t want = std::max_element(l + r * kN, l + (r + 1) * kN) - (l + r * kN);
                            CHECK(top.at("argmax").data<int32_t>()[r] == want);
                        }
                    }
                }
            }
        }
    }
}

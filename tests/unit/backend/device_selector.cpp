// Fused DFlash 2 candidate selector (plan_dflash_selector -> sycl_be::dflash_selector) and DSpine pairwise dot product
// (plan_pair_dot -> sycl_be::pair_dot) on the GPU backend under test against cpu-ref.
#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "device_test_support.h"
#include "quant/quant.h"
#include "util/half.h"

namespace dev = xs::test::device;

namespace xs {
namespace {

using graph::Graph;
using graph::Value;

enum class CbKind : uint8_t { F32, F16, Q8, Q4, Q4G64 };

void add_cb(test::MemoryWeights& w, const std::string& name, const HostTensor& f32, CbKind kind) {
    switch (kind) {
        case CbKind::F32: w.add(name, f32.clone()); break;
        case CbKind::F16: {
            HostTensor h(DType::F16, f32.shape());
            convert_f32_to_f16(f32.data<float>(), h.data<uint16_t>(), static_cast<size_t>(f32.numel()));
            w.add(name, std::move(h));
            break;
        }
        case CbKind::Q8: w.add_quantized(name, quant::quantize(f32.view(), DType::Q8, 32)); break;
        case CbKind::Q4: w.add_quantized(name, quant::quantize(f32.view(), DType::Q4, 32)); break;
        case CbKind::Q4G64: w.add_quantized(name, quant::quantize(f32.view(), DType::Q4, 64)); break;
    }
}

Graph selector_graph(const WeightStore& w, int64_t n, int64_t k, int64_t r) {
    Graph g;
    const Value unary = g.input("unary", DType::F32, {n, k});
    const Value cand = g.input("cand", DType::I32, {n, k});
    const Value anchor = g.input("anchor", DType::I32, {1, k});
    const Value hidden = g.input("hidden", DType::F32, {n, r});
    const Value senders = n > 1 ? g.concat({anchor, g.slice(cand, 0, 0, n - 1)}, 0) : anchor;
    const Value succ = g.mul(g.gather(g.weight(w, "succ"), cand), g.reshape(hidden, {n, 1, r}));
    const Value pred = g.gather(g.weight(w, "pred"), senders);
    const Value pair = g.reduce_sum(g.mul(g.reshape(pred, {n, k, 1, r}), g.reshape(succ, {n, 1, k, r})), 3);
    g.output("candidates", cand);
    g.output("scores", g.add(pair, g.reshape(unary, {n, 1, k})));
    return g;
}

Graph pair_dot_graph(int64_t n, int64_t k, int64_t r) {
    Graph g;
    const Value a = g.input("a", DType::F32, {n, k, r});
    const Value b = g.input("b", DType::F32, {n, k, r});
    const Value pair = g.reduce_sum(g.mul(g.reshape(a, {n, k, 1, r}), g.reshape(b, {n, 1, k, r})), 3);
    g.output("pair", pair);
    return g;
}

}  // namespace
}  // namespace xs

TEST_SUITE("device selector" * doctest::skip(!dev::enabled())) {
    TEST_CASE("DFlash 2 selector matches cpu-ref across shapes and codebook formats") {
        using namespace xs;
        const dev::Tolerance tol = dev::tolerance({1e-4, 1e-4}, {2e-3, 2e-3});
        struct Case {
            int64_t n, k, r;
            CbKind kind;
            uint32_t seed;
        };
        const Case cases[] = {
            {1, 4, 64, CbKind::F32, 101},   {7, 16, 256, CbKind::F16, 102},  {7, 16, 256, CbKind::Q8, 103},
            {15, 16, 256, CbKind::Q8, 104}, {7, 16, 256, CbKind::Q4, 105},   {7, 16, 128, CbKind::Q4G64, 106},
            {5, 3, 48, CbKind::F16, 107},
        };
        const auto cpu = make_cpu_ref_backend();
        for (const Case& c : cases) {
            CAPTURE(c.n);
            CAPTURE(c.k);
            CAPTURE(c.r);
            CAPTURE(static_cast<int>(c.kind));
            test::TensorRng rng(c.seed);
            constexpr int64_t kVocab = 512;
            test::MemoryWeights w;
            add_cb(w, "pred", rng.uniform(DType::F32, {kVocab, c.r}, 0.5f), c.kind);
            add_cb(w, "succ", rng.uniform(DType::F32, {kVocab, c.r}, 0.5f), c.kind);
            const Graph g = selector_graph(w, c.n, c.k, c.r);
            const auto dev_s = dev::backend().compile(g, w, dev::options());
            SessionOptions cpu_opts;
            cpu_opts.precision = DType::F32;
            const auto cpu_s = cpu->compile(g, w, cpu_opts);

            TensorMap in;
            in["unary"] = rng.uniform(DType::F32, {c.n, c.k}, 4.0f);
            in["hidden"] = rng.uniform(DType::F32, {c.n, c.r}, 0.5f);
            HostTensor cand(DType::I32, {c.n, c.k});
            for (int64_t i = 0; i < cand.numel(); ++i)
                cand.data<int32_t>()[i] = static_cast<int32_t>((i * 37 + c.seed) % kVocab);
            HostTensor anchor(DType::I32, {1, c.k});
            for (int64_t i = 0; i < c.k; ++i) anchor.data<int32_t>()[i] = static_cast<int32_t>((c.seed * 7 + i) % kVocab);
            in["cand"] = std::move(cand);
            in["anchor"] = std::move(anchor);

            TensorMap got, ref;
            dev_s->run(in, got);
            cpu_s->run(in, ref);
            CHECK(dev::close("dflash_selector", got.at("scores"), test::to_f64(ref.at("scores")), tol));
        }
    }

    TEST_CASE("pairwise dot product matches cpu-ref") {
        using namespace xs;
        const dev::Tolerance tol = dev::tolerance({1e-4, 1e-4}, {1e-4, 1e-4});
        const auto cpu = make_cpu_ref_backend();
        struct Case {
            int64_t n, k, r;
            uint32_t seed;
        };
        for (const Case& c : {Case{1, 4, 32, 201}, Case{7, 16, 256, 202}, Case{15, 16, 256, 203}}) {
            CAPTURE(c.n);
            CAPTURE(c.k);
            CAPTURE(c.r);
            const Graph g = pair_dot_graph(c.n, c.k, c.r);
            const auto dev_s = dev::backend().compile(g, test::MemoryWeights{}, dev::options());
            SessionOptions cpu_opts;
            cpu_opts.precision = DType::F32;
            const auto cpu_s = cpu->compile(g, test::MemoryWeights{}, cpu_opts);

            test::TensorRng rng(c.seed);
            TensorMap in;
            in["a"] = rng.uniform(DType::F32, {c.n, c.k, c.r}, 0.5f);
            in["b"] = rng.uniform(DType::F32, {c.n, c.k, c.r}, 0.5f);
            TensorMap got, ref;
            dev_s->run(in, got);
            cpu_s->run(in, ref);
            CHECK(dev::close("pair_dot", got.at("pair"), test::to_f64(ref.at("pair")), tol));
        }
    }
}

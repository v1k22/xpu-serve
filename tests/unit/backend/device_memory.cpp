// What a session reserves at compile time with SessionOptions::max_step_tokens: the KV cache of the whole context and
// the largest step's memory, or a refusal naming them when they do not fit the device. The step memory a backend's
// sessions on one device share; a stateless program's largest run that fits (Session::reserve_run).
#include <doctest/doctest.h>

#include <string>

#include "device_test_support.h"
#if XS_HAVE_SYCL
#include "backend/sycl/sycl_backend.h"
#endif

using namespace xs;
using namespace xs::graph;
namespace dev = xs::test::device;

namespace {

Graph cache_graph(int64_t window) {
    Graph g;
    const int slot = g.add_kv_slot(8, 128, window, "layer0");
    const Value q = g.input("q", DType::F32, {kT, 8, 128});
    const auto [k_all, v_all] = g.kv_cache(slot, g.input("k", DType::F32, {kT, 8, 128}),
                                           g.input("v", DType::F32, {kT, 8, 128}));
    AttentionAttrs attrs;
    attrs.scale = 0.088f;
    attrs.sliding_window = window;
    g.output("out", g.attention(q, k_all, v_all, attrs));
    return g;
}

#if XS_HAVE_SYCL
// A stateless program of `width` columns a token: a matmul by w [width, width] (f16), and attention of every token
// over every token (heads of 64) when `attend`; its arena grows with the tokens of a run. No elementwise op: a plan
// of one would hold its programs in device memory of its own.
struct Encoder {
    test::MemoryWeights weights;
    Graph graph;
};
Encoder encoder(int64_t width, bool attend, test::TensorRng& rng) {
    Encoder e;
    e.weights.add("w", rng.uniform(DType::F16, {width, width}, 0.05f));
    Graph& g = e.graph;
    const Value x = g.input("x", DType::F32, {kT, width});
    Value y = g.matmul(x, g.weight(e.weights, "w"));
    if (attend) {
        const Value h = g.reshape(y, {kT, width / 64, 64});
        AttentionAttrs attrs;
        attrs.causal = false;
        attrs.scale = 0.125f;
        y = g.reshape(g.attention(h, h, h, attrs), {kT, width});
    }
    g.output("y", y);
    return e;
}
#endif

}  // namespace

TEST_SUITE("device memory" * doctest::skip(!dev::enabled())) {
    TEST_CASE("a context whose KV cache cannot fit the device is refused at compile time, naming what fits") {
        SessionOptions o = dev::options(int64_t{1} << 24);  // 16M tokens of 4 KiB (f16): 64 GiB of keys and values
        o.max_step_tokens = {256};
        try {
            dev::backend().compile(cache_graph(0), test::MemoryWeights{}, o);
            FAIL("compiled");
        } catch (const Error& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.find("does not fit") != std::string::npos);
            CHECK(what.find(dev::is_f16() ? "4096 bytes a token" : "8192 bytes a token") != std::string::npos);
            CHECK(what.find("tokens fit") != std::string::npos);
        }
        // Without max_step_tokens nothing is reserved: the cache grows as steps need it.
        o.max_step_tokens.clear();
        CHECK_NOTHROW(dev::backend().compile(cache_graph(0), test::MemoryWeights{}, o));
    }

    TEST_CASE("a context that fits is reserved and runs, with and without a sliding window") {
        test::TensorRng rng(3);
        for (const int64_t window : {int64_t{0}, int64_t{64}}) {
            CAPTURE(window);
            SessionOptions o = dev::options(65536);
            o.max_step_tokens = {32};
            const auto session = dev::backend().compile(cache_graph(window), test::MemoryWeights{}, o);
            for (const int64_t t : {int64_t{32}, int64_t{1}}) {
                TensorMap out;
                session->run({{"q", rng.uniform(DType::F32, {t, 8, 128})},
                              {"k", rng.uniform(DType::F32, {t, 8, 128})},
                              {"v", rng.uniform(DType::F32, {t, 8, 128})}},
                             out);
                CHECK(out.at("out").shape() == Dims{t, 8, 128});
            }
            CHECK(session->num_cached() == 33);
        }
    }

#if XS_HAVE_SYCL
    TEST_CASE("sessions on one device share their step memory: the device holds the larger step, not the sum") {
        // A large step of one session, then a smaller one of another: the second takes no memory of its own for its
        // values, and the first's outputs are what they were (nothing of a run outlives it).
        test::TensorRng rng(11);
        const Encoder big = encoder(512, true, rng), small = encoder(256, true, rng);
        const auto a = dev::backend().compile(big.graph, big.weights, dev::options());
        const TensorMap in_a = {{"x", rng.uniform(DType::F32, {1024, 512})}};
        TensorMap first, again;
        a->run(in_a, first);
        const size_t held = sycl_device_bytes();
        const auto b = dev::backend().compile(small.graph, small.weights, dev::options());
        const size_t with_b = sycl_device_bytes();  // b's weight, no step memory
        TensorMap out_b;
        b->run({{"x", rng.uniform(DType::F32, {256, 256})}}, out_b);
        CHECK(sycl_device_bytes() == with_b);
        CHECK(with_b - held < (size_t{1} << 20));
        a->run(in_a, again);
        CHECK(test::max_abs_diff(again.at("y"), test::to_f64(first.at("y"))) == 0.0);
        // Freed by one, the step memory comes back at the next run of either.
        b->release_scratch();
        CHECK(sycl_device_bytes() < with_b);
        a->run(in_a, again);
        CHECK(test::max_abs_diff(again.at("y"), test::to_f64(first.at("y"))) == 0.0);
    }

    TEST_CASE("a stateless program's largest run that fits is reserved; no run up to it takes more memory") {
        test::TensorRng rng(13);
        for (const bool attend : {false, true}) {
            CAPTURE(attend);
            const Encoder e = encoder(256, attend, rng);
            const auto s = dev::backend().compile(e.graph, e.weights, dev::options());
            CHECK(s->reserve_run(0, 16, 3000) == 3000);
            const size_t reserved = sycl_device_bytes();
            for (const int64_t t : {int64_t{3000}, int64_t{16}, int64_t{1777}}) {
                CAPTURE(t);
                TensorMap out;
                s->run({{"x", rng.uniform(DType::F32, {t, 256})}}, out);
                CHECK(out.at("y").shape() == Dims{t, 256});
                CHECK(sycl_device_bytes() == reserved);
            }
        }
        // Past the device: the most tokens that fit, or none.
        const Encoder plain = encoder(256, false, rng);
        const auto wide = dev::backend().compile(plain.graph, plain.weights, dev::options());
        const int64_t most = int64_t{1} << 30;  // a TiB of values a run
        const int64_t fit = wide->reserve_run(0, 16, most);
        CHECK(fit > 16);
        CHECK(fit < most);
        CHECK(wide->free_device_bytes() >= 0);
        CHECK(wide->reserve_run(0, most, most) == 0);
        wide->release_scratch();
    }

    TEST_CASE("a sliding window kept alone stays in the memory reserved for it, chunks and decode far past it") {
        // Two sessions reserved at compile time over the same steps: one keeping its window alone (it slides the
        // window back to the front of its buffers many times), one keeping every key. Neither allocates past its
        // reservation; their outputs agree.
        test::TensorRng rng(5);
        const auto compile = [](bool window_kv) {
            SessionOptions o = dev::options(4096);
            o.max_step_tokens = {64};
            o.window_kv = window_kv;
            return dev::backend().compile(cache_graph(48), test::MemoryWeights{}, o);
        };
        const auto windowed = compile(true);
        const auto full = compile(false);
        const size_t reserved = sycl_device_bytes();
        const dev::Tolerance tol = dev::tolerance({2e-5, 2e-5}, {5e-3, 5e-3});
        int64_t cached = 0;
        for (int i = 0; i < 48; ++i) {
            const int64_t t = i % 4 == 0 ? 64 : (i % 4 == 1 ? 37 : 1);
            const TensorMap in = {{"q", rng.uniform(DType::F32, {t, 8, 128})},
                                  {"k", rng.uniform(DType::F32, {t, 8, 128})},
                                  {"v", rng.uniform(DType::F32, {t, 8, 128})}};
            TensorMap got, want;
            windowed->run(in, got);
            full->run(in, want);
            cached += t;
            CAPTURE(i);
            CHECK(test::all_close(got.at("out"), want.at("out"), tol.atol, tol.rtol));
            CHECK(sycl_device_bytes() == reserved);
        }
        CHECK(windowed->num_cached() == cached);
    }
#endif
}

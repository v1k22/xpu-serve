// Sessions of several programs on the GPU backend under test (XS_DEVICE_TEST_DEVICE): shared slots, KvRead, truncate
// inside a short step (session_cases.h).
#include "device_test_support.h"
#include "session_cases.h"

namespace dev = xs::test::device;

namespace {

// `kv`: how the KV cache stores its keys and values (the precision's float by default). `window_kv`:
// SessionOptions::window_kv.
xs::test::session::Env device_env(const xs::quant::KvFormats& kv = {}, bool window_kv = false) {
    xs::test::session::Env env;
    env.compile = [kv, window_kv](std::span<const xs::graph::Graph* const> programs, const xs::WeightStore& w,
                                  int64_t rewind, int64_t sequences) {
        xs::SessionOptions o = dev::options();
        o.rewind_tokens = rewind;
        o.sequences = sequences;
        o.kv = kv;
        o.window_kv = window_kv;
        return dev::backend().compile(programs, w, o);
    };
    const dev::Tolerance tol = dev::tolerance({2e-5, 2e-5}, {5e-3, 5e-3});
    env.atol = tol.atol;
    env.rtol = tol.rtol;
    return env;
}

}  // namespace

TEST_SUITE("device programs" * doctest::skip(!dev::enabled())) {
    TEST_CASE("truncate inside a short step equals never running the dropped tokens") {
        xs::test::session::truncate_inside_step(device_env());
    }
    TEST_CASE("the last step undone whole equals never running it") {
        xs::test::session::undo_last_step(device_env());
    }
    TEST_CASE("a windowed KV slot beside conv state: every output as over all the tokens kept") {
        xs::test::session::windowed_slot(device_env());
    }
    TEST_CASE("a run asked for some outputs: just those, the state advanced all the same") {
        xs::test::session::requested_outputs(device_env());
    }
    TEST_CASE("a graph of at least 16 tokens a run: matmuls over its rows as the reference's, fewer refused") {
        xs::test::session::min_tokens(device_env());
    }
    TEST_CASE("buffers: rows a run writes, windows a later run of another program reads; freed with the scratch") {
        xs::test::session::buffers(device_env());
    }
    TEST_CASE("row-indexed buffers: exact f32 scatter/gather, drops, segments, survives release_scratch") {
        xs::test::session::row_buffers(device_env());
    }
    TEST_CASE("row-indexed buffers: billed and allocated at reserve, kept across release_scratch") {
        xs::graph::Graph g;
        const xs::Dims shape{4096, 1024};  // 16 MiB f32
        const xs::graph::Value x = g.input("x", xs::DType::F32, {xs::graph::kT, 1024});
        const xs::graph::Value r = g.input("rows", xs::DType::I32, {xs::graph::kT});
        g.buffer_scatter("billed", shape, x, r);
        g.output("y", g.buffer_gather("billed", shape, r));
        const xs::graph::Graph* programs[] = {&g};
        xs::SessionOptions o = dev::options(64);
        o.max_step_tokens = {8};
        const auto s = dev::backend().compile(programs, xs::test::MemoryWeights{}, o);
        const int64_t free_after_reserve = s->free_device_bytes();
        CHECK(free_after_reserve > 0);
        // Running a step allocates nothing new (buffer was already allocated in reserve).
        xs::TensorMap in, out;
        in["x"] = xs::HostTensor::from_vector(xs::DType::F32, {2, 1024}, std::vector<float>(2048, 1.25f));
        in["rows"] = xs::HostTensor::from_vector(xs::DType::I32, {2}, std::vector<int32_t>{10, 2000});
        s->run(0, in, out);
        CHECK(s->free_device_bytes() == free_after_reserve);
        CHECK(out.at("y").data<float>()[0] == 1.25f);
        // release_scratch frees workspace/arena but keeps the billed row buffer alive.
        s->release_scratch();
        CHECK(s->free_device_bytes() >= free_after_reserve);
        // A second session requesting an impossibly huge row buffer is refused at compile time.
        xs::graph::Graph huge;
        const xs::Dims huge_shape{int64_t{1} << 22, 4096};  // 64 GiB f32
        const xs::graph::Value hx = huge.input("x", xs::DType::F32, {xs::graph::kT, 4096});
        const xs::graph::Value hr = huge.input("rows", xs::DType::I32, {xs::graph::kT});
        huge.buffer_scatter("huge", huge_shape, hx, hr);
        huge.output("y", huge.buffer_gather("huge", huge_shape, hr));
        const xs::graph::Graph* huge_programs[] = {&huge};
        CHECK_THROWS_WITH_AS(dev::backend().compile(huge_programs, xs::test::MemoryWeights{}, o),
                             doctest::Contains("row buffers"), xs::Error);
    }
    TEST_CASE("attention after a cache: a prefix keyed once, read with each step's own keys, over two sequences") {
        xs::test::session::after_cache(device_env());
        xs::test::session::after_cache(device_env(), 128);
        xs::test::session::after_cache(device_env(), 128, 300);  // a DiT's long steps
    }
    TEST_CASE("programs share KV slots by label; KvRead attends without appending") {
        xs::test::session::shared_kv_slot(device_env());
    }
    TEST_CASE("sequences: three in one session run in turns, each as a session of its own; reset touches one") {
        xs::test::session::sequences(device_env());
    }
    TEST_CASE("a run's inputs and outputs of every size, over sequences and segments, around a step that fails") {
        xs::test::session::staging(device_env());
    }
    TEST_CASE("segments: steps of several sequences at once give what each sequence's own steps give") {
        xs::test::session::segments(device_env());
    }
    TEST_CASE("a snapshot of a sequence's state, restored after steps past its sliding window") {
        xs::test::session::state_snapshot(device_env());
        for (const char* kv : {"i8", "turbo4"}) {
            CAPTURE(kv);
            xs::test::session::state_snapshot(device_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
    TEST_CASE("a prefix copied from another sequence, with its snapshot") {
        for (const int64_t window : {0, 6}) {
            CAPTURE(window);
            xs::test::session::copy_prefix(device_env(), window);
            for (const char* kv : {"i8", "turbo4"}) {
                CAPTURE(kv);
                xs::test::session::copy_prefix(device_env(xs::quant::parse_kv_formats(kv)), window, 128);
            }
        }
    }
    TEST_CASE("segments cut back inside each sequence's segment: speculative rounds of several sequences") {
        xs::test::session::segments_truncate(device_env());
        for (const char* kv : {"i8", "turbo4"}) {
            CAPTURE(kv);
            xs::test::session::segments_truncate(device_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
    TEST_CASE("attention alone keeping its window alone (window_kv): steps and cuts, snapshots, copies, segments") {
        namespace s = xs::test::session;
        using Layer = s::AttentionLayer;
        const s::Env env = device_env({}, true);
        s::windowed_slot<Layer>(env);
        s::state_snapshot<Layer>(env);
        for (const int64_t window : {0, 6}) s::copy_prefix<Layer>(env, window);
        s::sequences<Layer>(env);
        s::segments<Layer>(env);
        s::segments_truncate<Layer>(env);
        for (const char* kv : {"i8", "turbo4"}) {
            CAPTURE(kv);
            const s::Env quantized = device_env(xs::quant::parse_kv_formats(kv), true);
            s::state_snapshot<Layer>(quantized, 128);
            s::copy_prefix<Layer>(quantized, 6, 128);
            s::segments_truncate<Layer>(quantized, 128);
        }
    }
    TEST_CASE("attention alone keeping its window alone cuts back no further than that window; keeping all, anywhere") {
        const xs::test::session::AttentionLayer layer(6);
        const xs::graph::Graph* programs[] = {&layer.graph};
        xs::test::TensorRng rng(3);
        for (const bool window_kv : {true, false}) {
            CAPTURE(window_kv);
            const auto session = device_env({}, window_kv).compile(programs, layer.weights, 4, 1);
            xs::TensorMap out;
            // far past the window and the rows a slot holds beyond it (its buffers then slid the window back)
            for (int i = 0; i < 20; ++i) session->run(xs::test::session::AttentionLayer::inputs(rng, 50), out);
            if (window_kv) {
                CHECK_THROWS_AS(session->truncate(5), xs::Error);
                CHECK(session->num_cached() == 1000);
                session->truncate(990);  // inside the last step
                CHECK(session->num_cached() == 990);
            } else {
                session->truncate(5);
                CHECK(session->num_cached() == 5);
            }
        }
    }
    TEST_CASE("segments over an int8 and a TurboQuant KV cache, and int8 keys with TurboQuant values") {
        for (const char* kv : {"i8", "turbo4", "i8:turbo3"}) {
            CAPTURE(kv);
            xs::test::session::segments(device_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
}

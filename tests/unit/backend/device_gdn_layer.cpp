// A Gated DeltaNet layer as the Qwen3.5 decoder builds it on the GPU backend under test (XS_DEVICE_TEST_DEVICE), which
// the SYCL session runs on its fused path (plan_gdn: the conv with the q / k norms in one launch, the recurrence over
// its rows, the gated norm in one pass): steps of prefill chunks and short ones against fp64 and against the same
// graph left unfused, at Dk 32, 64 and 128 and both output gates; and the session's checks of its state with that
// layer (session_cases.h: truncate inside a step at every count, the last step undone, segments of several
// sequences cut back inside, snapshots, copies); and its short steps in one launch (plan_gdn_core) against its three
// launches (backend option gdn_core=off).
#include "device_test_support.h"
#include "gdn_layer_cases.h"

namespace dev = xs::test::device;

namespace {

xs::test::gdn::Env device_env() {
    xs::test::gdn::Env env;
    env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
        return dev::backend().compile(g, w, dev::options());
    };
    const dev::Tolerance tol = dev::tolerance({2e-5, 2e-5}, {5e-3, 5e-3});
    env.atol = tol.atol;
    env.rtol = tol.rtol;
    return env;
}

xs::test::session::Env device_session_env() {
    xs::test::session::Env env;
    env.compile = [](std::span<const xs::graph::Graph* const> programs, const xs::WeightStore& w, int64_t rewind,
                     int64_t sequences) {
        xs::SessionOptions o = dev::options();
        o.rewind_tokens = rewind;
        o.sequences = sequences;
        return dev::backend().compile(programs, w, o);
    };
    const dev::Tolerance tol = dev::tolerance({2e-5, 2e-5}, {5e-3, 5e-3});
    env.atol = tol.atol;
    env.rtol = tol.rtol;
    return env;
}

}  // namespace

TEST_SUITE("device gdn layer" * doctest::skip(!dev::enabled())) {
    TEST_CASE("a Gated DeltaNet layer over prefill chunks and short steps matches fp64 and the unfused graph") {
        namespace g = xs::test::gdn;
        g::steps_match_fp64(device_env(), {2, 4, 32, true}, {7, 1, 3, 40, 2, 1});
        g::steps_match_fp64(device_env(), {2, 4, 64, false}, {5, 1, 70, 3});
        g::steps_match_fp64(device_env(), {2, 4, 128, true}, {70, 1, 3, 512, 5, 1});
        g::steps_match_fp64(device_env(), {2, 6, 128, false}, {2048, 2, 64, 130, 1});
        g::steps_match_fp64(device_env(), {2, 6, 32, true, true}, {7, 1, 40, 2});  // a GGUF checkpoint's head order
        g::steps_match_fp64(device_env(), {2, 6, 128, false, true}, {300, 3, 1});
        g::steps_match_fp64(device_env(), {2, 4, 128, true, false, 96}, {5, 1, 2, 70, 3, 1});  // a, b projected
    }
    TEST_CASE("a Gated DeltaNet layer's state: truncate inside a step, undo, segments, snapshots, copies") {
        namespace s = xs::test::session;
        using Layer = xs::test::gdn::GdnLayer;
        const s::Env env = device_session_env();
        s::truncate_inside_step<Layer>(env);
        s::undo_last_step<Layer>(env);
        s::sequences<Layer>(env);
        s::segments<Layer>(env);
        s::segments_truncate<Layer>(env);
        s::state_snapshot<Layer>(env);
        s::copy_prefix<Layer>(env, 0);
        s::copy_prefix<Layer>(env, 6);
        s::segments<Layer>(env, 128);
        s::segments_truncate<Layer>(env, 128);
    }
    TEST_CASE("a Gated DeltaNet layer's short steps in one launch match its three launches") {
        // the SYCL session's core (gdn_core) against its three launches; another backend compares a session with itself
        xs::test::session::Env launches = device_session_env();
        launches.compile = [](std::span<const xs::graph::Graph* const> programs, const xs::WeightStore& w,
                              int64_t rewind, int64_t sequences) {
            xs::SessionOptions o = dev::options();
            o.rewind_tokens = rewind;
            o.sequences = sequences;
            if (dev::backend().name() == "sycl") o.extra["gdn_core"] = "off";
            return dev::backend().compile(programs, w, o);
        };
        for (const int64_t dk : {32, 64, 128})
            xs::test::gdn::same_steps(device_session_env(), launches, dk);
        xs::test::gdn::same_steps<xs::test::gdn::TiledGdnLayer>(device_session_env(), launches, 128);
        xs::test::gdn::same_steps<xs::test::gdn::ProjectedGdnLayer>(device_session_env(), launches, 128);
    }
    TEST_CASE(
        "a Gated DeltaNet layer's speculative rounds: every cut, several sequences, a chunk and a snapshot after") {
        for (const int64_t dk : {32, 128})
            xs::test::gdn::spec_rounds(device_session_env(), dk);
        xs::test::gdn::spec_rounds<xs::test::gdn::TiledGdnLayer>(device_session_env(), 128);
    }
}

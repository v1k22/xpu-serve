// A Gated DeltaNet layer as the Qwen3.5 decoder builds it on cpu-ref (gdn_layer_cases.h): steps against fp64, and the
// session's checks of its state with that layer (session_cases.h).
#include "backend/cpu_ref/cpu_backend.h"
#include "gdn_layer_cases.h"

namespace {

xs::test::gdn::Env cpu_env() {
    xs::test::gdn::Env env;
    env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
        static const auto backend = xs::make_cpu_ref_backend();
        return backend->compile(g, w, {});
    };
    return env;
}

xs::test::session::Env cpu_session_env() {
    xs::test::session::Env env;
    env.compile = [](std::span<const xs::graph::Graph* const> programs, const xs::WeightStore& w, int64_t rewind,
                     int64_t sequences) {
        static const auto backend = xs::make_cpu_ref_backend();
        xs::SessionOptions o;
        o.precision = xs::DType::F32;
        o.rewind_tokens = rewind;
        o.sequences = sequences;
        return backend->compile(programs, w, o);
    };
    return env;
}

}  // namespace

TEST_SUITE("cpu-ref gdn layer") {
    TEST_CASE("a Gated DeltaNet layer over steps of many sizes matches fp64") {
        xs::test::gdn::steps_match_fp64(cpu_env(), {2, 4, 32, true}, {7, 1, 3, 40, 2});
        xs::test::gdn::steps_match_fp64(cpu_env(), {2, 4, 64, false}, {5, 1, 70});
        xs::test::gdn::steps_match_fp64(cpu_env(), {2, 6, 32, true, true}, {7, 1, 40});
    }
    TEST_CASE("a Gated DeltaNet layer's state: truncate inside a step, undo, segments, snapshots, copies") {
        namespace s = xs::test::session;
        using Layer = xs::test::gdn::GdnLayer;
        const s::Env env = cpu_session_env();
        s::truncate_inside_step<Layer>(env);
        s::undo_last_step<Layer>(env);
        s::sequences<Layer>(env);
        s::segments<Layer>(env);
        s::segments_truncate<Layer>(env);
        s::state_snapshot<Layer>(env);
        s::copy_prefix<Layer>(env, 0);
    }
    TEST_CASE(
        "a Gated DeltaNet layer's speculative rounds: every cut, several sequences, a chunk and a snapshot after") {
        for (const int64_t dk : {32, 128})
            xs::test::gdn::spec_rounds(cpu_session_env(), dk);
        xs::test::gdn::spec_rounds<xs::test::gdn::TiledGdnLayer>(cpu_session_env(), 64);
    }
}

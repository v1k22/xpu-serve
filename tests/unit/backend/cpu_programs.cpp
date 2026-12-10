// Sessions of several programs on cpu-ref: shared slots, KvRead, truncate inside a short step (session_cases.h).
#include "backend/cpu_ref/cpu_backend.h"
#include "session_cases.h"

namespace {

// `kv`: how the KV cache stores its keys and values (f32 by default).
xs::test::session::Env cpu_env(const xs::quant::KvFormats& kv = {}, bool window_kv = false) {
    xs::test::session::Env env;
    env.compile = [kv, window_kv](std::span<const xs::graph::Graph* const> programs, const xs::WeightStore& w,
                                  int64_t rewind, int64_t sequences) {
        static const auto backend = xs::make_cpu_ref_backend();
        xs::SessionOptions o;
        o.precision = xs::DType::F32;
        o.rewind_tokens = rewind;
        o.sequences = sequences;
        o.kv = kv;
        o.window_kv = window_kv;
        return backend->compile(programs, w, o);
    };
    return env;
}

}  // namespace

TEST_SUITE("cpu-ref programs") {
    TEST_CASE("truncate inside a short step equals never running the dropped tokens") {
        xs::test::session::truncate_inside_step(cpu_env());
    }
    TEST_CASE("the last step undone whole equals never running it") {
        xs::test::session::undo_last_step(cpu_env());
    }
    TEST_CASE("a windowed KV slot beside conv state: every output as over all the tokens kept") {
        xs::test::session::windowed_slot(cpu_env());
    }
    TEST_CASE("a run asked for some outputs: just those, the state advanced all the same") {
        xs::test::session::requested_outputs(cpu_env());
    }
    TEST_CASE("a graph of at least 16 tokens a run: matmuls over its rows as the reference's, fewer refused") {
        xs::test::session::min_tokens(cpu_env());
    }
    TEST_CASE("buffers: rows a run writes, windows a later run of another program reads; freed with the scratch") {
        xs::test::session::buffers(cpu_env());
    }
    TEST_CASE("row-indexed buffers: exact f32 scatter/gather, drops, segments, survives release_scratch") {
        xs::test::session::row_buffers(cpu_env());
    }
    TEST_CASE("attention after a cache: a prefix keyed once, read with each step's own keys, over two sequences") {
        xs::test::session::after_cache(cpu_env());
        xs::test::session::after_cache(cpu_env(), 128);
    }
    TEST_CASE("programs share KV slots by label; KvRead attends without appending") {
        xs::test::session::shared_kv_slot(cpu_env());
    }
    TEST_CASE("sequences: three in one session run in turns, each as a session of its own; reset touches one") {
        xs::test::session::sequences(cpu_env());
    }
    TEST_CASE("a run's inputs and outputs of every size, over sequences and segments, around a step that fails") {
        xs::test::session::staging(cpu_env());
    }
    TEST_CASE("segments: steps of several sequences at once give what each sequence's own steps give") {
        xs::test::session::segments(cpu_env());
    }
    TEST_CASE("a snapshot of a sequence's state, restored after steps past its sliding window") {
        xs::test::session::state_snapshot(cpu_env());
        for (const char* kv : {"i8", "turbo4"}) {
            CAPTURE(kv);
            xs::test::session::state_snapshot(cpu_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
    TEST_CASE("a prefix copied from another sequence, with its snapshot") {
        for (const int64_t window : {0, 6}) {
            CAPTURE(window);
            xs::test::session::copy_prefix(cpu_env(), window);
            for (const char* kv : {"i8", "turbo4"}) {
                CAPTURE(kv);
                xs::test::session::copy_prefix(cpu_env(xs::quant::parse_kv_formats(kv)), window, 128);
            }
        }
    }
    TEST_CASE("segments cut back inside each sequence's segment: speculative rounds of several sequences") {
        xs::test::session::segments_truncate(cpu_env());
        for (const char* kv : {"i8", "turbo4"}) {
            CAPTURE(kv);
            xs::test::session::segments_truncate(cpu_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
    TEST_CASE("segments over an int8 and a TurboQuant KV cache, and int8 keys with TurboQuant values") {
        for (const char* kv : {"i8", "turbo4", "i8:turbo3"}) {
            CAPTURE(kv);
            xs::test::session::segments(cpu_env(xs::quant::parse_kv_formats(kv)), 128);
        }
    }
    TEST_CASE("attention alone (window_kv: this backend keeps every key): steps, cuts, snapshots, copies, segments") {
        namespace s = xs::test::session;
        using Layer = s::AttentionLayer;
        const s::Env env = cpu_env({}, true);
        s::windowed_slot<Layer>(env);
        s::state_snapshot<Layer>(env);
        for (const int64_t window : {0, 6}) s::copy_prefix<Layer>(env, window);
        s::sequences<Layer>(env);
        s::segments<Layer>(env);
        s::segments_truncate<Layer>(env);
    }
}

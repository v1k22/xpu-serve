// Sample on cpu-ref (f64, as the host's Sampler): the token the host's Sampler picks for the same draw
// (sample_cases.h); only the draw's rounding to f32 may move one.
#include "backend/cpu_ref/cpu_backend.h"
#include "sample_cases.h"

TEST_SUITE("cpu-ref sample op") {
    TEST_CASE("sample: the host Sampler's token for its draw; greedy, top-k, top-p, temperatures, widths to 4096") {
        xs::test::sample::Env env;
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            static const auto backend = xs::make_cpu_ref_backend();
            return backend->compile(g, w, {});
        };
        env.misses_per_1000 = 1;
        xs::test::sample::against_sampler(env);
    }
}

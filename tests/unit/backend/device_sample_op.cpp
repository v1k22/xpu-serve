// Sample on the GPU backend under test (XS_DEVICE_TEST_DEVICE): the token the host's Sampler picks for the same draw
// (sample_cases.h), in f32 on the device.
#include "device_test_support.h"
#include "sample_cases.h"

namespace dev = xs::test::device;

TEST_SUITE("device sample op" * doctest::skip(!dev::enabled())) {
    TEST_CASE("sample: the host Sampler's token for its draw; greedy, top-k, top-p, temperatures, widths to 4096") {
        xs::test::sample::Env env;
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            return dev::backend().compile(g, w, dev::options());
        };
        env.misses_per_1000 = 5;
        xs::test::sample::against_sampler(env);
    }
}

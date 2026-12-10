// Candidates on the GPU backend under test (XS_DEVICE_TEST_DEVICE): candidates_cases.h, the same ids and values as
// the reference, its sums in f64.
#include "candidates_cases.h"
#include "device_test_support.h"

namespace dev = xs::test::device;

TEST_SUITE("device candidates op" * doctest::skip(!dev::enabled())) {
    TEST_CASE("candidates: the k largest, the sums and a draw from the whole row; ties, masked tokens, every width") {
        xs::test::candidates::Env env;
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            return dev::backend().compile(g, w, dev::options());
        };
        xs::test::candidates::against_reference(env);
    }
}

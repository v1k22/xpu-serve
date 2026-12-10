// Candidates on cpu-ref (f64 in index order, as the host's Sampler): candidates_cases.h.
#include "backend/cpu_ref/cpu_backend.h"
#include "candidates_cases.h"

TEST_SUITE("cpu-ref candidates op") {
    TEST_CASE("candidates: the k largest, the sums and a draw from the whole row; ties, masked tokens, every width") {
        xs::test::candidates::Env env;
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            static const auto backend = xs::make_cpu_ref_backend();
            return backend->compile(g, w, {});
        };
        xs::test::candidates::against_reference(env);
    }
}

// Qwen4's sparse attention on cpu-ref with the rows' positions on several axes (sparse_positions_cases.h).
#include "backend/cpu_ref/cpu_backend.h"
#include "sparse_positions_cases.h"

TEST_SUITE("cpu-ref sparse attention") {
    TEST_CASE("group keys rotate at their first rows' positions on the axes the frequencies read") {
        const auto backend = xs::make_cpu_ref_backend();
        xs::SessionOptions o;
        o.precision = xs::DType::F32;
        o.max_context = 256;
        xs::test::sparse_positions::positions_on_axes(
            [&](const xs::graph::Graph& g) { return backend->compile(g, xs::test::MemoryWeights{}, o); },
            {4, 2, 16, 2, 16, 4, 16, 8, {12, 20, 1, 3, 1}});
    }
}

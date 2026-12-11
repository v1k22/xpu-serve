// The mixture-of-experts ops and block on the GPU backend under test (XS_DEVICE_TEST_DEVICE), against fp64
// references (moe_ops_cases.h).
#include "device_test_support.h"
#include "moe_ops_cases.h"

namespace dev = xs::test::device;

namespace {

xs::test::moe::Env device_env() {
    xs::test::moe::Env env;
    env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
        return dev::backend().compile(g, w, dev::options());
    };
    const dev::Tolerance elementwise = dev::tolerance({1e-5, 1e-5}, {2e-3, 2e-3});
    const dev::Tolerance mm = dev::tolerance({1e-5, 1e-4}, {1e-2, 1e-2});
    env.atol = elementwise.atol;
    env.rtol = elementwise.rtol;
    env.mm_atol = mm.atol;
    env.mm_rtol = mm.rtol;
    return env;
}

// The MoE block as one op: at f16 the session runs it fused (plan_moe: x and h in f16 on the matrix engines), against
// the graph's ops (moe=ops); at f32 the graph's ops.
xs::test::moe::Env block_env() {
    xs::test::moe::Env env = device_env();
    env.block_rel = dev::is_f16() ? 2e-3 : 2e-5;
    if (dev::is_f16()) {
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            xs::SessionOptions o = dev::options();
            o.extra["moe"] = "block";
            return dev::backend().compile(g, w, o);
        };
        env.compile_ops = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            xs::SessionOptions o = dev::options();
            o.extra["moe"] = "ops";
            return dev::backend().compile(g, w, o);
        };
    }
    return env;
}

xs::test::moe::Env block_w4a8_env() {
    xs::test::moe::Env env = block_env();
    if (dev::is_f16()) {
        env.block_rel = 2e-2;
        env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
            xs::SessionOptions o = dev::options();
            o.extra["moe"] = "block";
            o.extra["w4a8"] = "on";
            return dev::backend().compile(g, w, o);
        };
    }
    return env;
}

}  // namespace

TEST_SUITE("device moe ops" * doctest::skip(!dev::enabled())) {
    TEST_CASE("moe block as one op: q4 / q8 banks and a shared expert, decode rows, a verify's and past them") {
        using xs::DType;
        using xs::test::moe::FusedCase;
        const std::vector<int64_t> rows{1, 2, 3, 5, 8, 9, 40, 130};
        xs::test::moe::moe_block_fused(block_env(), FusedCase{DType::Q4, 32, 64, 8, 512, 256, true, rows});
        xs::test::moe::moe_block_fused(block_env(), FusedCase{DType::Q8, 32, 64, 8, 512, 256, true, {1, 3, 8, 40}});
        xs::test::moe::moe_block_fused(block_env(), FusedCase{DType::Q4, 64, 16, 4, 256, 512, true, {1, 4, 8, 33}});
        xs::test::moe::moe_block_fused(block_env(), FusedCase{DType::Q4, 128, 256, 8, 256, 256, true, {1, 8, 70}});
        xs::test::moe::moe_block_fused(block_env(), FusedCase{DType::Q8, 64, 32, 2, 256, 256, false, {1, 6, 50}});
    }
    TEST_CASE("moe block w4a8 prefill: q4 banks at groups 32, 64 and 128 with shared expert") {
        using xs::DType;
        using xs::test::moe::FusedCase;
        xs::test::moe::moe_block_fused(block_w4a8_env(), FusedCase{DType::Q4, 32, 32, 4, 512, 256, true, {1, 9, 40}});
        xs::test::moe::moe_block_fused(block_w4a8_env(), FusedCase{DType::Q4, 64, 16, 4, 256, 512, true, {1, 33, 200}});
        xs::test::moe::moe_block_fused(block_w4a8_env(),
                                       FusedCase{DType::Q4, 128, 16, 4, 256, 256, true, {1, 70, 200}});
    }
    TEST_CASE("div, softmax and reduce_sum") { xs::test::moe::div_softmax_reduce(device_env()); }
    TEST_CASE("top-k values and indices, ties to the lower index") { xs::test::moe::topk_rows(device_env()); }
    TEST_CASE("expert matmul with shared and per-slot inputs") {
        xs::test::moe::expert_matmul_shared_and_per_slot(device_env());
    }
    TEST_CASE("quantized expert banks (q8, q4): few pairs and pairs grouped by expert") {
        xs::test::moe::expert_matmul_quantized(device_env());
    }
    TEST_CASE("quantized expert banks over many pairs: passes of every size, groups, AWQ, the same bits twice") {
        xs::test::moe::expert_matmul_quantized_passes(device_env());
    }
    TEST_CASE("moe block: softmax router, renormalized top-k") {
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, false);
    }
    TEST_CASE("moe block: q4 fused gate_up and down banks, 5, 40 and 150 tokens") {
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, true, true, 5);
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, true, true, 40);
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, true, true, 150);
    }
    TEST_CASE("moe block: sigmoid router, routed scale, gated shared expert") {
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Sigmoid, true);
    }
    TEST_CASE("moe block, Gemma 4 routing: its own router input, per-expert scales, GeGLU experts") {
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, false, false, 7, true);
        xs::test::moe::moe_block(device_env(), xs::blocks::Router::Softmax, false, true, 40, true);
    }
    TEST_CASE("moe block: a selection bias, interleaved gate and up rows, a softcapped hidden state") {
        xs::test::moe::moe_selection_bias(device_env());
    }
    TEST_CASE("moe block: banks stored without a factor of each expert's, gate rows then up rows") {
        xs::test::moe::moe_selection_bias(device_env(), true);
    }
}

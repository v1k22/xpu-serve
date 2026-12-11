// The hyper-connection ops on the GPU backend under test (XS_DEVICE_TEST_DEVICE), against fp64 references
// (hc_ops_cases.h).
#include "device_test_support.h"
#include "hc_ops_cases.h"

namespace dev = xs::test::device;

namespace {

xs::test::hc::Env device_env() {
    xs::test::hc::Env env;
    env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
        return dev::backend().compile(g, w, dev::options());
    };
    const dev::Tolerance t = dev::tolerance({1e-5, 1e-5}, {1e-4, 1e-4});
    env.atol = t.atol;
    env.rtol = t.rtol;
    return env;
}

// Qwen4's gated residual over quantized weights: at f16 the session runs it fused (plan_gated_residual: weights and
// silu's output in f16 on the matrix engines), at f32 only the write and the norm are one kernel.
xs::test::hc::Env branch_env() {
    xs::test::hc::Env env = device_env();
    env.branch_rel = dev::is_f16() ? 4e-3 : 2e-5;
    env.fused = dev::is_f16();
    return env;
}

}  // namespace

TEST_SUITE("device hyper-connection ops" * doctest::skip(!dev::enabled())) {
    TEST_CASE("mhc_route: 2 and 4 streams, a bias or none, 1, 3 and 20 iterations, large logits") {
        xs::test::hc::mhc_route(device_env());
    }
    TEST_CASE("stream_mix: read, mix, mix with the branch's update; one token and several") {
        xs::test::hc::stream_mix(device_env(), 1);
        xs::test::hc::stream_mix(device_env(), 5);
    }
    TEST_CASE("gated streams: read by sigmoid gates, write by a stream's gate, a norm weight per stream") {
        xs::test::hc::gated_streams(device_env(), 1);
        xs::test::hc::gated_streams(device_env(), 6);
    }
    TEST_CASE("gated residual: a branch and a read alone over q4, q8 and Q4_0 weights (an f16 inject), decode to "
              "prefill rows") {
        using xs::test::hc::BranchFormat;
        xs::test::hc::gated_branch(branch_env(), 2048, 256, BranchFormat::Q4, 32, {1, 2, 3, 8, 9, 64, 200});
        xs::test::hc::gated_branch(branch_env(), 2048, 256, BranchFormat::Q4, 32, {1, 3, 9, 130}, true);
        xs::test::hc::gated_branch(branch_env(), 2048, 256, BranchFormat::Q4, 128, {1, 3});
        xs::test::hc::gated_branch(branch_env(), 2048, 256, BranchFormat::Q4_0, 32, {1, 3});
        xs::test::hc::gated_branch(branch_env(), 2048, 256, BranchFormat::Q8, 32, {1, 3, 8, 64, 200});
        xs::test::hc::gated_branch(branch_env(), 256, 128, BranchFormat::Q4, 64, {1, 5, 9, 33});
        xs::test::hc::gated_branch(branch_env(), 128, 384, BranchFormat::Q4_0, 32, {1, 4, 8, 70});
    }
}

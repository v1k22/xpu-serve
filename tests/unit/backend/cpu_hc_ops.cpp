// The hyper-connection ops on cpu-ref, against fp64 references (hc_ops_cases.h).
#include "backend/cpu_ref/cpu_backend.h"
#include "hc_ops_cases.h"

namespace {

xs::test::hc::Env cpu_env() {
    xs::test::hc::Env env;
    env.compile = [](const xs::graph::Graph& g, const xs::WeightStore& w) {
        static const auto backend = xs::make_cpu_ref_backend();
        return backend->compile(g, w, {});
    };
    return env;
}

}  // namespace

TEST_SUITE("cpu-ref hyper-connection ops") {
    TEST_CASE("mhc_route: 2 and 4 streams, a bias or none, 1, 3 and 20 iterations, large logits") {
        xs::test::hc::mhc_route(cpu_env());
    }
    TEST_CASE("stream_mix: read, mix, mix with the branch's update; one token and several") {
        xs::test::hc::stream_mix(cpu_env(), 1);
        xs::test::hc::stream_mix(cpu_env(), 5);
    }
    TEST_CASE("gated streams: read by sigmoid gates, write by a stream's gate, a norm weight per stream") {
        xs::test::hc::gated_streams(cpu_env(), 1);
        xs::test::hc::gated_streams(cpu_env(), 6);
    }
    TEST_CASE("gated residual: a branch and a read alone over q4, q8 and Q4_0 weights") {
        using xs::test::hc::BranchFormat;
        xs::test::hc::gated_branch(cpu_env(), 256, 128, BranchFormat::Q4, 64, {1, 9});
        xs::test::hc::gated_branch(cpu_env(), 128, 384, BranchFormat::Q8, 32, {3});
        xs::test::hc::gated_branch(cpu_env(), 128, 384, BranchFormat::Q4_0, 32, {2});
        xs::test::hc::gated_branch(cpu_env(), 128, 256, BranchFormat::Q4, 32, {3}, true);
    }
}

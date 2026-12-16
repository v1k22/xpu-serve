// Caramel-2 config, tone prompt resolution, guidance schedule, sinusoidal embedding, vocoder receptive field,
// and Round / FSQ / block-attention / KV-seeding parity between cpu-ref and SYCL.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/cpu_ref/cpu_backend.h"
#include "backend/device_test_support.h"
#include "graph/graph.h"
#include "io/host_weights.h"
#include "models/caramel2/caramel2.h"
#include "models/common/blocks.h"

namespace {

using namespace xs;
using nlohmann::json;
namespace dev = xs::test::device;

json caramel2_config_json() {
    json j = {
        {"model", "caramel-2"},
        {"sample_rate", 48000},
        {"patch_size", 4},
        {"feat_dim", 64},
        {"max_length", 8192},
        {"fsq_dim", 512},
        {"fsq_scale", 9},
        {"backbone",
         {{"vocab_size", 73448},
          {"hidden_size", 2048},
          {"intermediate_size", 3072},
          {"num_layers", 14},
          {"num_heads", 16},
          {"num_kv_heads", 2},
          {"head_dim", 128},
          {"rms_eps", 1e-5},
          {"rope_theta", 10000},
          {"max_pos", 32768},
          {"rope_orig_max_pos", 32768},
          {"residual_layers", 4},
          {"residual_no_rope", true}}},
        {"encoder",
         {{"hidden_size", 1024},
          {"intermediate_size", 4096},
          {"num_layers", 12},
          {"num_heads", 16},
          {"head_dim", 128}}},
        {"flow",
         {{"hidden_size", 1024},
          {"intermediate_size", 4096},
          {"num_layers", 12},
          {"num_heads", 16},
          {"head_dim", 128}}},
        {"vocoder_rates", {8, 6, 5, 2, 2, 2}},
    };
    return j;
}

HostTensor fill_f32(Dims shape, float scale, uint32_t seed) {
    HostTensor t(DType::F32, std::move(shape));
    uint32_t s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        t.data<float>()[i] = (static_cast<float>(s >> 8) / 8388608.0f - 1.0f) * scale;
    }
    return t;
}

}  // namespace

TEST_SUITE("caramel2") {
    TEST_CASE("config parsing, tones, schedule, and receptive field") {
        const caramel2::Config cfg = caramel2::parse_config(caramel2_config_json());
        CHECK(cfg.sample_rate == 48000);
        CHECK(cfg.patch_size == 4);
        CHECK(cfg.feat_dim == 64);
        CHECK(cfg.samples_per_frame() == 1920);
        CHECK(cfg.backbone.num_layers == 14);
        CHECK(cfg.backbone.residual_layers == 4);
        CHECK(cfg.backbone.residual_no_rope == true);
        CHECK(caramel2::vocoder_receptive_frames(cfg.vocoder_rates) == 20);

        CHECK(caramel2::resolve_tone_prompt("Hello.", "") == "Hello.");
        CHECK(caramel2::resolve_tone_prompt("Hello.", "normal") == "Hello.");
        CHECK(caramel2::resolve_tone_prompt("Hello.", "happy") == "(warm, smiling, cheerful tone)Hello.");
        CHECK(caramel2::resolve_tone_prompt("Hello.", "whispering softly") == "(whispering softly)Hello.");

        std::vector<float> t_span, w;
        int zero = 0;
        caramel2::guidance_schedule(16, t_span, w, zero);
        REQUIRE(t_span.size() == 17);
        REQUIRE(w.size() == 16);
        CHECK(zero == 1);
        CHECK(t_span.front() == doctest::Approx(1.0f));
        CHECK(t_span.back() == doctest::Approx(0.0f));
        CHECK(w[0] == doctest::Approx(0.0f));
        CHECK(w[1] == doctest::Approx(1.25f));
        CHECK(w.back() == doctest::Approx(1.80f));

        const std::vector<float> emb0 = caramel2::sinusoidal_embedding(0.0f, 64);
        REQUIRE(emb0.size() == 64);
        CHECK(emb0[0] == doctest::Approx(0.0f));
        CHECK(emb0[32] == doctest::Approx(1.0f));
    }

    TEST_CASE("Round FSQ, block attention, and shared KV seeding parity (cpu-ref vs SYCL)") {
        HostWeights weights;
        const int64_t D = 64, H = 2, KVH = 1, HD = 32;
        weights.add("wq", fill_f32({H * HD, D}, 0.2f, 1));
        weights.add("wk", fill_f32({KVH * HD, D}, 0.2f, 2));
        weights.add("wv", fill_f32({KVH * HD, D}, 0.2f, 3));
        weights.add("wo", fill_f32({D, H * HD}, 0.2f, 4));
        weights.add("fsq_in", fill_f32({32, D}, 0.3f, 5));
        weights.add("fsq_out", fill_f32({D, 32}, 0.3f, 6));

        // Program 0: causal attention + FSQ Round over KV slot "s0"
        graph::Graph g_step;
        {
            const auto x = g_step.input("x", DType::F32, {graph::kT, D});
            blocks::AttentionSpec spec;
            spec.heads = H;
            spec.kv_heads = KVH;
            spec.head_dim = HD;
            spec.attrs.scale = 1.0f / std::sqrt(static_cast<float>(HD));
            spec.attrs.causal = true;
            spec.kv_cache = true;
            spec.kv_label = "s0";
            blocks::AttentionParts parts;
            parts.q = blocks::matmul_by(g_step, g_step.weight(weights, "wq"));
            parts.k = blocks::matmul_by(g_step, g_step.weight(weights, "wk"));
            parts.v = blocks::matmul_by(g_step, g_step.weight(weights, "wv"));
            parts.o = blocks::matmul_by(g_step, g_step.weight(weights, "wo"));
            auto y = blocks::attention(g_step, spec, parts, x, graph::Value{}, graph::Value{}).out;
            auto h = g_step.tanh(g_step.matmul(y, g_step.weight(weights, "fsq_in")));
            auto q = g_step.scale(g_step.round(g_step.scale(h, 9.0f)), 1.0f / 9.0f);
            auto out = g_step.matmul(q, g_step.weight(weights, "fsq_out"));
            g_step.output("y", out);
            g_step.validate();
        }

        // Program 1: unread KV seeder for "s0"
        graph::Graph g_seed;
        {
            const auto k = g_seed.input("k", DType::F32, {graph::kT, KVH, HD});
            const auto v = g_seed.input("v", DType::F32, {graph::kT, KVH, HD});
            const int slot = g_seed.add_kv_slot(KVH, HD, 0, "s0");
            g_seed.kv_cache(slot, k, v);
            g_seed.output("ok", g_seed.constant(HostTensor::from_vector<int32_t>(DType::I32, {1}, {1})));
            g_seed.validate();
        }

        // Program 2: non-causal block-11 attention (22 tokens = 2 CFG branches)
        graph::Graph g_flow;
        {
            const auto x = g_flow.input("x", DType::F32, {22, D});
            blocks::AttentionSpec spec;
            spec.heads = H;
            spec.kv_heads = KVH;
            spec.head_dim = HD;
            spec.attrs.scale = 1.0f / std::sqrt(static_cast<float>(HD));
            spec.attrs.causal = false;
            spec.attrs.block = 11;
            spec.kv_cache = false;
            blocks::AttentionParts parts;
            parts.q = blocks::matmul_by(g_flow, g_flow.weight(weights, "wq"));
            parts.k = blocks::matmul_by(g_flow, g_flow.weight(weights, "wk"));
            parts.v = blocks::matmul_by(g_flow, g_flow.weight(weights, "wv"));
            parts.o = blocks::matmul_by(g_flow, g_flow.weight(weights, "wo"));
            auto y = blocks::attention(g_flow, spec, parts, x, graph::Value{}, graph::Value{}).out;
            g_flow.output("y", y);
            g_flow.validate();
        }

        const graph::Graph* progs[] = {&g_step, &g_seed, &g_flow};
        const auto cpu = make_cpu_ref_backend();
        SessionOptions co;
        co.precision = DType::F32;
        co.max_context = 64;
        const auto cs = cpu->compile(progs, weights, co);

        TensorMap seed_in;
        seed_in["k"] = fill_f32({5, KVH, HD}, 0.5f, 10);
        seed_in["v"] = fill_f32({5, KVH, HD}, 0.5f, 11);
        TensorMap step_in;
        step_in["x"] = fill_f32({3, D}, 0.5f, 12);
        TensorMap flow_in;
        flow_in["x"] = fill_f32({22, D}, 0.5f, 13);

        TensorMap tmp, out_step_cpu, out_flow_cpu;
        cs->reset();
        cs->run(1, seed_in, tmp);
        cs->run(0, step_in, out_step_cpu);
        cs->run(2, flow_in, out_flow_cpu);

        if (dev::enabled()) {
            SessionOptions go = dev::options();
            go.max_context = 64;
            const auto gs = dev::backend().compile(progs, weights, go);
            TensorMap out_step_gpu, out_flow_gpu;
            gs->reset();
            gs->run(1, seed_in, tmp);
            gs->run(0, step_in, out_step_gpu);
            gs->run(2, flow_in, out_flow_gpu);

            const auto check_close = [](const HostTensor& a, const HostTensor& b, double tol) {
                REQUIRE(a.shape() == b.shape());
                double err = 0.0;
                for (int64_t i = 0; i < a.numel(); ++i) {
                    err = std::max(err, std::abs(static_cast<double>(a.data<float>()[i]) -
                                                 static_cast<double>(b.data<float>()[i])));
                }
                CHECK(err < tol);
            };
            // FSQ round step can flip a boundary in F16; flow attention has no rounding discontinuity.
            check_close(out_flow_cpu.at("y"), out_flow_gpu.at("y"), dev::is_f16() ? 2e-2 : 1e-4);
            check_close(out_step_cpu.at("y"), out_step_gpu.at("y"), dev::is_f16() ? 0.25 : 1e-4);
        }
    }
}

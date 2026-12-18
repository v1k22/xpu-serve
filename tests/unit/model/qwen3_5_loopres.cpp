// Qwen3.5 LoopRes (Sabi-Noema-1.5) config parsing, decoder forward/decode parity (cpu-ref vs SYCL), and
// multi-device split placement across 2 devices.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/cpu_ref/cpu_backend.h"
#include "backend/device_test_support.h"
#include "backend/split/split.h"
#include "convert/convert.h"
#include "graph/graph.h"
#include "io/host_weights.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_5/qwen3_5_decoder.h"

namespace {

using namespace xs;
using nlohmann::json;
namespace dev = xs::test::device;

HostTensor fill_f32(Dims shape, float scale, uint32_t seed) {
    HostTensor t(DType::F32, std::move(shape));
    uint32_t s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        t.data<float>()[i] = (static_cast<float>(s >> 8) / 8388608.0f - 1.0f) * scale;
    }
    return t;
}

json tiny_loopres_json() {
    // 12-layer Qwen3.5 dense decoder: prelude [0..3], core [4..7] (S=1 superblock, R=2), coda [8..11]
    json types = json::array();
    for (int i = 0; i < 12; ++i) types.push_back((i + 1) % 4 == 0 ? "full_attention" : "linear_attention");
    return {
        {"model_type", "qwen3_5_text"},
        {"vocab_size", 64},
        {"hidden_size", 64},
        {"intermediate_size", 64},
        {"num_hidden_layers", 12},
        {"layer_types", types},
        {"num_attention_heads", 2},
        {"num_key_value_heads", 1},
        {"head_dim", 32},
        {"attn_output_gate", true},
        {"attention_bias", false},
        {"hidden_act", "silu"},
        {"linear_num_key_heads", 1},
        {"linear_num_value_heads", 2},
        {"linear_key_head_dim", 32},
        {"linear_value_head_dim", 32},
        {"linear_conv_kernel_dim", 4},
        {"rms_norm_eps", 1e-6},
        {"max_position_embeddings", 256},
        {"rope_parameters", {{"rope_type", "default"}, {"rope_theta", 1000000.0}, {"partial_rotary_factor", 0.5}}},
        {"loopres",
         {{"num_loops", 2},
          {"max_loops", 3},
          {"loop_start", 4},
          {"loop_end", 8},
          {"window", 2},
          {"include_prelude", true},
          {"query_rank", 64},
          {"exit_attn", true},
          {"num_heads", 2},
          {"granularity", "superblock"}}},
    };
}

HostWeights make_tiny_weights(const qwen3_5::Config& c) {
    HostWeights w;
    uint32_t seed = 100;
    const auto add = [&](const std::string& name, Dims shape, float scale = 0.1f) {
        w.add(name, fill_f32(std::move(shape), scale, seed++));
    };
    const int64_t H = c.hidden_size, I = c.intermediate_size;
    add("model.embed_tokens.weight", {c.vocab_size, H}, 0.2f);
    add("model.norm.weight", {H}, 0.05f);
    add("lm_head.weight", {c.vocab_size, H}, 0.1f);

    const int64_t kw = c.linear_key_heads * c.linear_key_dim;
    const int64_t vw = c.linear_value_heads * c.linear_value_dim;
    const int64_t cw = 2 * kw + vw;
    for (int64_t i = 0; i < c.num_layers; ++i) {
        const std::string L = "model.layers." + std::to_string(i) + ".";
        add(L + "input_layernorm.weight", {H}, 0.05f);
        add(L + "post_attention_layernorm.weight", {H}, 0.05f);
        add(L + "mlp.gate_proj.weight", {I, H});
        add(L + "mlp.up_proj.weight", {I, H});
        add(L + "mlp.down_proj.weight", {H, I});
        if (c.layer_kinds[static_cast<size_t>(i)] == qwen3_5::LayerKind::Full) {
            const std::string A = L + "self_attn.";
            add(A + "q_proj.weight", {2 * c.num_heads * c.head_dim, H});
            add(A + "k_proj.weight", {c.num_kv_heads * c.head_dim, H});
            add(A + "v_proj.weight", {c.num_kv_heads * c.head_dim, H});
            add(A + "o_proj.weight", {H, c.num_heads * c.head_dim});
            add(A + "q_norm.weight", {c.head_dim}, 0.05f);
            add(A + "k_norm.weight", {c.head_dim}, 0.05f);
        } else {
            const std::string A = L + "linear_attn.";
            add(A + "in_proj_qkv.weight", {cw, H});
            add(A + "in_proj_z.weight", {vw, H});
            add(A + "in_proj_b.weight", {c.linear_value_heads, H});
            add(A + "in_proj_a.weight", {c.linear_value_heads, H});
            add(A + "A_log", {c.linear_value_heads}, 0.2f);
            add(A + "dt_bias", {c.linear_value_heads}, 0.1f);
            add(A + "conv1d.weight", {cw, 1, c.conv_kernel}, 0.1f);
            add(A + "norm.weight", {c.linear_value_dim}, 0.05f);
            add(A + "out_proj.weight", {H, vw});
        }
    }

    const qwen3_5::LoopRes& lr = c.loopres;
    add("loopres.norm_key.weight", {H}, 0.05f);
    add("loopres.norm_query.weight", {H}, 0.05f);
    add("loopres.k_loop", {lr.num_key_ids(), H}, 0.1f);
    add("loopres.w_pseudo", {lr.num_pass_slots(), lr.num_sites(), H}, 0.1f);
    add("loopres.rel_bias", {lr.num_sites(), lr.num_heads, lr.num_key_ids()}, 0.2f);
    for (int64_t s = 0; s < lr.num_sites(); ++s) {
        add("loopres.A_q." + std::to_string(s), {lr.query_rank, H}, 0.1f);
        add("loopres.B_q." + std::to_string(s), {H, lr.query_rank}, 0.1f);
    }
    return w;
}

}  // namespace

TEST_SUITE("qwen3_5_loopres") {
    TEST_CASE("config parsing for GGUF loopres block and adapter_config.json") {
        const qwen3_5::Config c = qwen3_5::parse_config(tiny_loopres_json());
        REQUIRE(c.loopres.enabled());
        CHECK(c.looped());
        CHECK(c.loopres.num_loops == 2);
        CHECK(c.loopres.max_loops == 3);
        CHECK(c.loopres.loop_start == 4);
        CHECK(c.loopres.loop_end == 8);
        CHECK(c.loopres.num_superblocks() == 1);
        CHECK(c.loopres.num_sites() == 2);
        CHECK(c.loopres.num_key_ids() == 4);
        CHECK(c.loopres.num_heads == 2);
        CHECK(c.loopres.query_rank == 64);

        // Also check adapter_config.json key names (loopres_* prefix)
        json j_no_lr = tiny_loopres_json();
        j_no_lr.erase("loopres");
        qwen3_5::Config c2 = qwen3_5::parse_config(j_no_lr);
        CHECK(!c2.loopres.enabled());
        const json adapter = {
            {"loop_start", 4},          {"loop_end", 8},          {"state_policy", "A_FULL"},
            {"num_loops", 2},           {"max_loops", 3},         {"mixer_type", "loopres"},
            {"loopres_window", 2},      {"loopres_query_rank", 8},{"loopres_num_heads", 2},
            {"loopres_include_prelude", true}, {"loopres_exit_attn", true},
            {"loopres_granularity", "superblock"},
        };
        qwen3_5::parse_loopres(adapter, c2, "adapter_config.json");
        CHECK(c2.loopres.enabled());
        CHECK(c2.loopres.num_heads == 2);
        CHECK(c2.loopres.query_rank == 8);
    }

    TEST_CASE("LoopRes prefill+decode parity (cpu-ref vs SYCL, and 2-device split)") {
        const qwen3_5::Config c = qwen3_5::parse_config(tiny_loopres_json());
        const HostWeights w = make_tiny_weights(c);
        const qwen3_5::Decoder dec(c, w, /*three_axes=*/false);

        graph::Graph g;
        g.allow_segments();
        const auto in = dec.inputs(g);
        const auto after = dec.layers(g, in);
        const auto h = dec.final_norm(g, after.back());
        g.output("logits", g.matmul(h, dec.lm_head(g)));
        g.validate();

        // 12 physical layers -> 3 full + 9 linear; loop [4..8) adds 1 full + 3 linear = 4 KV slots, 12 conv/recurrent
        CHECK(g.kv_slots().size() == 4);
        CHECK(g.conv_slots().size() == 12);
        CHECK(g.recurrent_slots().size() == 12);

        const auto cpu = make_cpu_ref_backend();
        SessionOptions co;
        co.precision = DType::F32;
        co.max_context = 64;
        const auto cs = cpu->compile(g, w, co);

        const std::vector<int32_t> prompt = {1, 5, 12, 7};
        const std::vector<int32_t> next = {9};
        TensorMap in0, out0_cpu, in1, out1_cpu;
        dec.token_inputs(prompt, 0, in0);
        dec.token_inputs(next, 4, in1);
        cs->run(0, in0, out0_cpu);
        cs->run(0, in1, out1_cpu);

        // Verify convert keeps all LoopRes router weights (A_q, B_q, etc.) unquantized.
        ConvertOptions cvt_opt;
        cvt_opt.min_elements = 1;
        const auto fmt_plan = plan_graph_formats(g, w, DType::Q4, cvt_opt);
        for (int64_t s = 0; s < c.loopres.num_sites(); ++s) {
            CHECK(fmt_plan.count("loopres.A_q." + std::to_string(s)) == 0);
            CHECK(fmt_plan.count("loopres.B_q." + std::to_string(s)) == 0);
        }
        CHECK(fmt_plan.count("model.layers.0.mlp.gate_proj.weight") == 1);

        // Verify 2-device split across the loop boundary (cut at layer 6 splits core [4..8) across 2 devices!)
        const graph::Graph* progs[] = {&g};
        split::Plan plan;
        plan.devices = {"CPU", "CPU"};
        plan.first_layer = {0, 6};
        plan.layers = 12;
        plan.head = 1;
        plan.encoders = 0;
        const auto split_s = split::compile(*cpu, progs, w, co, plan);
        TensorMap out0_split, out1_split;
        split_s->run(0, in0, out0_split);
        split_s->run(0, in1, out1_split);

        const auto max_diff = [](const HostTensor& a, const HostTensor& b) {
            REQUIRE(a.shape() == b.shape());
            double e = 0.0;
            for (int64_t i = 0; i < a.numel(); ++i) {
                e = std::max(e, std::abs(static_cast<double>(a.data<float>()[i]) -
                                         static_cast<double>(b.data<float>()[i])));
            }
            return e;
        };
        CHECK(max_diff(out0_cpu.at("logits"), out0_split.at("logits")) < 1e-5);
        CHECK(max_diff(out1_cpu.at("logits"), out1_split.at("logits")) < 1e-5);

        if (dev::enabled()) {
            SessionOptions go = dev::options();
            go.max_context = 64;
            const auto gs = dev::backend().compile(g, w, go);
            TensorMap out0_gpu, out1_gpu;
            gs->run(0, in0, out0_gpu);
            gs->run(0, in1, out1_gpu);
            const double tol = dev::is_f16() ? 2e-2 : 2e-4;
            CHECK(max_diff(out0_cpu.at("logits"), out0_gpu.at("logits")) < tol);
            CHECK(max_diff(out1_cpu.at("logits"), out1_gpu.at("logits")) < tol);
        }
    }
}

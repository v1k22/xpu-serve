// The Qwen3 decoder's config (qwen3, qwen3_moe): a mixture of experts (num_experts, or num_local_experts as
// transformers 5 writes it), which of its layers are sparse, and what is refused by name.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/cpu_ref/cpu_backend.h"
#include "backend/device_test_support.h"
#include "graph/graph.h"
#include "io/host_weights.h"
#include "models/qwen3/qwen3.h"
#include "util/error.h"

namespace {

using nlohmann::json;

// A Qwen3 MoE text config (Qwen3-Omni's thinker's, six layers).
json moe_config() {
    return {{"vocab_size", 152064}, {"hidden_size", 2048}, {"intermediate_size", 768}, {"num_hidden_layers", 6},
            {"num_attention_heads", 32}, {"num_key_value_heads", 4}, {"head_dim", 128}, {"rms_norm_eps", 1e-6},
            {"max_position_embeddings", 65536}, {"hidden_act", "silu"}, {"num_experts", 128},
            {"num_experts_per_tok", 8}, {"moe_intermediate_size", 768}, {"norm_topk_prob", true},
            {"decoder_sparse_step", 1}, {"mlp_only_layers", json::array()}, {"rope_theta", 1000000},
            {"rope_scaling",
             {{"interleaved", true}, {"mrope_section", {24, 20, 20}}, {"rope_type", "default"}}}};
}

}  // namespace

TEST_SUITE("qwen3 config") {
    TEST_CASE("which layers are sparse: decoder_sparse_step and mlp_only_layers, as Qwen3MoeDecoderLayer") {
        json t = moe_config();
        t["decoder_sparse_step"] = 2;
        t["mlp_only_layers"] = {3};
        const xs::qwen3::Config c = xs::qwen3::parse_config(t, "text_config");
        CHECK_FALSE(c.sparse(0));
        CHECK(c.sparse(1));
        CHECK_FALSE(c.sparse(2));
        CHECK_FALSE(c.sparse(3));  // listed as dense
        CHECK(c.sparse(5));
        t["num_experts"] = 0;
        CHECK_FALSE(xs::qwen3::parse_config(t, "text_config").sparse(1));
    }

    TEST_CASE("a mixture of experts is read; a dense config has none; refusals by name") {
        const xs::qwen3::Config c = xs::qwen3::parse_config(moe_config(), "text_config");
        CHECK(c.num_experts == 128);
        CHECK(c.experts_per_token == 8);
        CHECK(c.moe_intermediate_size == 768);
        CHECK(c.norm_topk_prob);
        json dense = moe_config();
        dense.erase("num_experts");
        CHECK(xs::qwen3::parse_config(dense, "text_config").num_experts == 0);
        json renamed = dense;  // transformers 5 writes num_local_experts
        renamed["num_local_experts"] = 64;
        CHECK(xs::qwen3::parse_config(renamed, "text_config").num_experts == 64);
        json bad = moe_config();
        bad["num_experts_per_tok"] = 200;
        CHECK_THROWS_WITH_AS(xs::qwen3::parse_config(bad, "text_config"), doctest::Contains("num_experts_per_tok"),
                             xs::Error);
        bad = moe_config();
        bad["shared_expert_intermediate_size"] = 512;
        CHECK_THROWS_WITH_AS(xs::qwen3::parse_config(bad, "text_config"), doctest::Contains("shared expert"),
                             xs::Error);
    }

    TEST_CASE("Relic-Y2K sliding-window schedule and dual RoPE base frequencies") {
        json relic = {
            {"architectures", {"Y2kSwaForCausalLM"}},
            {"model_type", "qwen3"},
            {"vocab_size", 64},
            {"hidden_size", 64},
            {"intermediate_size", 128},
            {"num_hidden_layers", 5},
            {"num_attention_heads", 4},
            {"num_key_value_heads", 2},
            {"head_dim", 16},
            {"rms_norm_eps", 1e-6},
            {"max_position_embeddings", 256},
            {"hidden_act", "silu"},
            {"tie_word_embeddings", false},
            {"rope_theta", 1000000.0},
            {"rope_local_base_freq", 10000.0},
            {"use_sliding_window", true},
            {"sliding_window", 4},
            {"max_window_layers", 5},
            {"layer_types",
             {"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
        };
        const xs::qwen3::Config c = xs::qwen3::parse_config(relic, "config.json");
        CHECK(c.has_sliding());
        CHECK(c.sliding_window == 4);
        CHECK(c.rope_theta == doctest::Approx(1000000.0));
        CHECK(c.rope_local_theta == doctest::Approx(10000.0));
        CHECK(c.xml_tool_calls);
        for (int64_t i = 0; i < 4; ++i) CHECK(c.sliding(i));
        CHECK_FALSE(c.sliding(4));

        // Build a tiny graph and verify KV slot windows, prefill past window, and cpu-ref vs SYCL parity.
        auto fill = [](xs::Dims shape, uint32_t seed) {
            xs::HostTensor t(xs::DType::F32, std::move(shape));
            uint32_t s = seed;
            for (int64_t i = 0; i < t.numel(); ++i) {
                s = s * 1664525u + 1013904223u;
                t.data<float>()[i] = (static_cast<float>(s >> 8) / 8388608.0f - 1.0f) * 0.1f;
            }
            return t;
        };
        xs::HostWeights w;
        uint32_t seed = 42;
        w.add("model.embed_tokens.weight", fill({c.vocab_size, c.hidden_size}, seed++));
        w.add("model.norm.weight", fill({c.hidden_size}, seed++));
        w.add("lm_head.weight", fill({c.vocab_size, c.hidden_size}, seed++));
        for (int64_t i = 0; i < c.num_layers; ++i) {
            const std::string L = "model.layers." + std::to_string(i) + ".";
            w.add(L + "input_layernorm.weight", fill({c.hidden_size}, seed++));
            w.add(L + "post_attention_layernorm.weight", fill({c.hidden_size}, seed++));
            w.add(L + "self_attn.q_proj.weight", fill({c.num_heads * c.head_dim, c.hidden_size}, seed++));
            w.add(L + "self_attn.k_proj.weight", fill({c.num_kv_heads * c.head_dim, c.hidden_size}, seed++));
            w.add(L + "self_attn.v_proj.weight", fill({c.num_kv_heads * c.head_dim, c.hidden_size}, seed++));
            w.add(L + "self_attn.o_proj.weight", fill({c.hidden_size, c.num_heads * c.head_dim}, seed++));
            w.add(L + "self_attn.q_norm.weight", fill({c.head_dim}, seed++));
            w.add(L + "self_attn.k_norm.weight", fill({c.head_dim}, seed++));
            w.add(L + "mlp.gate_proj.weight", fill({c.intermediate_size, c.hidden_size}, seed++));
            w.add(L + "mlp.up_proj.weight", fill({c.intermediate_size, c.hidden_size}, seed++));
            w.add(L + "mlp.down_proj.weight", fill({c.hidden_size, c.intermediate_size}, seed++));
        }

        const xs::qwen3::Decoder dec(c, w, "model.", "lm_head.weight");
        xs::graph::Graph g;
        const auto in = dec.inputs(g);
        const auto h = dec.final_norm(g, dec.layers(g, dec.embed(g, in.ids), in.pos));
        g.output("logits", g.matmul(h, dec.lm_head(g)));
        g.validate();
        REQUIRE(g.kv_slots().size() == 5);
        for (size_t i = 0; i < 4; ++i) CHECK(g.kv_slots()[i].sliding_window == 4);
        CHECK(g.kv_slots()[4].sliding_window == 0);

        const auto cpu = xs::make_cpu_ref_backend();
        xs::SessionOptions co;
        co.precision = xs::DType::F32;
        co.max_context = 32;
        const auto cs = cpu->compile(g, w, co);

        // Prompt length 6 > sliding_window 4, plus 2 decode steps (tests sliding eviction + global retention).
        const std::vector<int32_t> prompt = {1, 5, 11, 7, 19, 3};
        const std::vector<int32_t> step1 = {9};
        const std::vector<int32_t> step2 = {14};
        xs::TensorMap in0, out0_cpu, in1, out1_cpu, in2, out2_cpu;
        dec.token_inputs(prompt, 0, in0);
        dec.token_inputs(step1, 6, in1);
        dec.token_inputs(step2, 7, in2);
        cs->run(0, in0, out0_cpu);
        cs->run(0, in1, out1_cpu);
        cs->run(0, in2, out2_cpu);

        if (xs::test::device::enabled()) {
            xs::SessionOptions go = xs::test::device::options();
            go.max_context = 32;
            const auto gs = xs::test::device::backend().compile(g, w, go);
            xs::TensorMap out0_gpu, out1_gpu, out2_gpu;
            gs->run(0, in0, out0_gpu);
            gs->run(0, in1, out1_gpu);
            gs->run(0, in2, out2_gpu);
            const auto max_diff = [](const xs::HostTensor& a, const xs::HostTensor& b) {
                double e = 0.0;
                for (int64_t i = 0; i < a.numel(); ++i)
                    e = std::max(e, std::abs(static_cast<double>(a.data<float>()[i]) -
                                             static_cast<double>(b.data<float>()[i])));
                return e;
            };
            const double tol = xs::test::device::is_f16() ? 2e-2 : 2e-4;
            CHECK(max_diff(out0_cpu.at("logits"), out0_gpu.at("logits")) < tol);
            CHECK(max_diff(out1_cpu.at("logits"), out1_gpu.at("logits")) < tol);
            CHECK(max_diff(out2_cpu.at("logits"), out2_gpu.at("logits")) < tol);
        }
    }
}

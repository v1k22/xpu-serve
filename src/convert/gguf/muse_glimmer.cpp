// GGUF architecture "muse-glimmer": Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B) as llama.cpp's converter
// (conversion/muse_glimmer.py) writes it, imported for models/muse_glimmer/ as a pack in the canonical HF layout
// (names under model.language_model., plus lm_head.weight).
//
// What llama.cpp's converter changed, and what the import does about it:
// - names: blk.<i>.*, token_embd, output_norm, output -> model.language_model.*, lm_head.weight.
// - sandwich norms (attn_norm, post_attention_norm, ffn_norm, post_ffw_norm): converter added +1.0 -> undone via
//   stored - 1.0 so the model's rms_norm_one_plus computes the exact original weights. output_norm was NOT shifted.
// - QK-norm weights: converter synthesized constant blk.<i>.attn_q_norm.weight = qk_scale_factor and
//   blk.<i>.attn_k_norm.weight = 1.0 -> verified constant, qk_scale_factor written to config.json, tensors marked derived.
// - Q/K projections: converter applied _unpermute_for_rope (rotate_half -> interleaved NORM layout) -> block-quantized
//   rows cannot be reordered, so config.json sets rope_interleaved=true and the model runs interleaved RoPE.
// - vision tower is in an mmproj file of its own: the pack is the text model.

#include <charconv>
#include <cmath>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "convert/gguf/architecture.h"
#include "convert/gguf/layout.h"
#include "util/error.h"

namespace xs::gguf_import {
namespace {

constexpr std::string_view kArch = "muse-glimmer";
const std::string kPrefix = "model.language_model.";

const std::set<std::string_view> kKnownKeys = {
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.dimension_count",
    "final_logit_softcapping",
    "logit_scale",
};

const FloatMap kSubOne{"w = stored - 1", [](float x) { return x - 1.0f; }};

std::string key(std::string_view rest) { return str_cat(kArch, ".", rest); }

struct Dimensions {
    int64_t vocab = 0, hidden = 0, ffn = 0, layers = 0;
    int64_t heads = 0, kv_heads = 0, head_dim = 0, window = 0;
    std::vector<bool> sliding;
};

Dimensions read_dimensions(const gguf::File& f) {
    Dimensions d;
    const gguf::TensorInfo* embed = f.find_tensor("token_embd.weight");
    if (embed == nullptr) fail(kArch, ": the file has no token_embd.weight");
    d.vocab = embed->rows();
    if (f.get("tokenizer.ggml.tokens").size() > static_cast<uint64_t>(d.vocab)) {
        fail(kArch, ": the tokenizer has ", f.get("tokenizer.ggml.tokens").size(), " tokens for ", d.vocab,
             " embedding rows");
    }
    d.hidden = positive(f, kArch, key("embedding_length"));
    d.ffn = positive(f, kArch, key("feed_forward_length"));
    d.layers = positive(f, kArch, key("block_count"));
    d.heads = positive(f, kArch, key("attention.head_count"));
    d.kv_heads = positive(f, kArch, key("attention.head_count_kv"));
    d.head_dim = positive(f, kArch, key("attention.key_length"));
    if (const gguf::Value* v = f.find(key("attention.value_length")); v != nullptr && v->as_int() != d.head_dim) {
        fail(kArch, ": ", key("attention.value_length"), " ", v->as_int(), " differs from ", key("attention.key_length"),
             " ", d.head_dim);
    }
    if (const gguf::Value* r = f.find(key("rope.dimension_count")); r != nullptr && r->as_int() != d.head_dim) {
        fail(kArch, ": ", key("rope.dimension_count"), " ", r->as_int(), " differs from head_dim ", d.head_dim);
    }
    d.window = positive(f, kArch, key("attention.sliding_window"));

    if (const gguf::Value* p = f.find(key("attention.sliding_window_pattern"))) {
        d.sliding = p->bools();
        if (static_cast<int64_t>(d.sliding.size()) != d.layers) {
            fail(kArch, ": ", key("attention.sliding_window_pattern"), " has ", d.sliding.size(), " entries for ",
                 d.layers, " layers");
        }
    } else {
        // Default 3:1 sliding/full pattern (layers 3, 7, 11, ... are full attention).
        d.sliding.resize(static_cast<size_t>(d.layers));
        for (int64_t i = 0; i < d.layers; ++i) d.sliding[static_cast<size_t>(i)] = (i + 1) % 4 != 0;
    }
    return d;
}

// Verify llama.cpp's synthesized constant QK-norm weights and return the qk_scale_factor encoded in attn_q_norm.
double read_and_verify_qk_scale(const gguf::File& f, const Dimensions& d) {
    const gguf::TensorInfo* q0 = f.find_tensor("blk.0.attn_q_norm.weight");
    if (q0 == nullptr) fail(kArch, ": the file has no blk.0.attn_q_norm.weight");
    const std::vector<float> q0_vals = float_rows(*q0, 0, q0->rows());
    XS_CHECK(static_cast<int64_t>(q0_vals.size()) == d.head_dim, kArch, ": blk.0.attn_q_norm.weight has ",
             q0_vals.size(), " values, expected ", d.head_dim);
    const float q_scale = q0_vals[0];
    for (int64_t i = 0; i < d.layers; ++i) {
        const std::string qn = str_cat("blk.", i, ".attn_q_norm.weight");
        const std::string kn = str_cat("blk.", i, ".attn_k_norm.weight");
        const gguf::TensorInfo* qt = f.find_tensor(qn);
        const gguf::TensorInfo* kt = f.find_tensor(kn);
        if (qt == nullptr || kt == nullptr) fail(kArch, ": block ", i, " is missing attn_q_norm/attn_k_norm");
        for (const float v : float_rows(*qt, 0, qt->rows())) {
            if (std::fabs(v - q_scale) > 1e-4f) {
                fail(kArch, ": ", qn, " is not constant (", v, " vs ", q_scale, ")");
            }
        }
        for (const float v : float_rows(*kt, 0, kt->rows())) {
            if (std::fabs(v - 1.0f) > 1e-4f) {
                fail(kArch, ": ", kn, " is not constant 1.0 (", v, ")");
            }
        }
    }
    // Round to float shortest decimal so 3.87f writes as 3.87 (matching config_number).
    char text[32];
    const auto end = std::to_chars(text, text + sizeof(text), q_scale).ptr;
    double out = static_cast<double>(q_scale);
    std::from_chars(text, end, out);
    return out;
}

Layout build_layout(const Dimensions& d) {
    const int64_t h = d.hidden, ffn = d.ffn, q = d.heads * d.head_dim, kv = d.kv_heads * d.head_dim;
    Layout l;
    l.top["token_embd.weight"] = one({d.vocab, h}, kPrefix + "embed_tokens.weight");
    l.top["output_norm.weight"] = one({h}, kPrefix + "norm.weight");
    l.top["output.weight"] = one({d.vocab, h}, "lm_head.weight");
    l.top["output.weight"].optional = true;

    l.blocks.resize(static_cast<size_t>(d.layers));
    l.block_kind = [sliding = d.sliding](int64_t i) -> std::string {
        return sliding[static_cast<size_t>(i)] ? "sliding attention" : "full attention";
    };
    for (int64_t i = 0; i < d.layers; ++i) {
        const std::string L = kPrefix + "layers." + std::to_string(i) + ".";
        const std::string A = L + "self_attn.";
        const std::string M = L + "mlp.";
        Entries& e = l.blocks[static_cast<size_t>(i)];
        e["attn_norm.weight"] = one({h}, L + "input_layernorm.weight", &kSubOne);
        e["post_attention_norm.weight"] = one({h}, L + "post_attention_layernorm.weight", &kSubOne);
        e["ffn_norm.weight"] = one({h}, L + "pre_feedforward_layernorm.weight", &kSubOne);
        e["post_ffw_norm.weight"] = one({h}, L + "post_feedforward_layernorm.weight", &kSubOne);
        e["attn_q.weight"] = one({q, h}, A + "q_proj.weight");
        e["attn_k.weight"] = one({kv, h}, A + "k_proj.weight");
        e["attn_v.weight"] = one({kv, h}, A + "v_proj.weight");
        e["attn_gate.weight"] = one({q, h}, A + "gate_proj.weight");
        e["attn_output.weight"] = one({h, q}, A + "o_proj.weight");
        // Synthesized constant vectors checked by read_and_verify_qk_scale; marked derived (empty pieces).
        e["attn_q_norm.weight"] = Entry{{d.head_dim}, {}, false};
        e["attn_k_norm.weight"] = Entry{{d.head_dim}, {}, false};
        e["ffn_gate.weight"] = one({ffn, h}, M + "gate_proj.weight");
        e["ffn_up.weight"] = one({ffn, h}, M + "up_proj.weight");
        e["ffn_down.weight"] = one({h, ffn}, M + "down_proj.weight");
    }
    return l;
}

class MuseGlimmer final : public Architecture {
public:
    std::string_view name() const override { return kArch; }

    ImportPlan plan(const gguf::File& f) const override {
        refuse_unknown_keys(f, kArch, kKnownKeys);
        const Dimensions d = read_dimensions(f);
        const double qk_scale = read_and_verify_qk_scale(f, d);

        const double rope_theta =
            f.find(key("rope.freq_base_swa")) ? config_number(f.get(key("rope.freq_base_swa")))
                                              : config_number(f.get(key("rope.freq_base")));

        nlohmann::ordered_json layer_types = nlohmann::ordered_json::array();
        nlohmann::ordered_json layer_rope_theta = nlohmann::ordered_json::array();
        for (int64_t i = 0; i < d.layers; ++i) {
            const bool sliding = d.sliding[static_cast<size_t>(i)];
            layer_types.push_back(sliding ? "sliding_attention" : "full_attention");
            if (sliding) {
                layer_rope_theta.push_back(rope_theta);
            } else {
                layer_rope_theta.push_back(0);
            }
        }

        nlohmann::ordered_json cfg;
        cfg["architectures"] = {"MuseGlimmerForConditionalGeneration"};
        cfg["model_type"] = "muse_glimmer_text";
        cfg["vocab_size"] = d.vocab;
        cfg["hidden_size"] = d.hidden;
        cfg["intermediate_size"] = d.ffn;
        cfg["num_hidden_layers"] = d.layers;
        cfg["num_attention_heads"] = d.heads;
        cfg["num_key_value_heads"] = d.kv_heads;
        cfg["head_dim"] = d.head_dim;
        cfg["max_position_embeddings"] = positive(f, kArch, key("context_length"));
        cfg["sliding_window"] = d.window;
        cfg["layer_types"] = std::move(layer_types);
        cfg["layer_rope_theta"] = std::move(layer_rope_theta);
        cfg["rope_parameters"] = {{"rope_theta", rope_theta}, {"rope_type", "default"}};
        cfg["rms_norm_eps"] = config_number(f.get(key("attention.layer_norm_rms_epsilon")));
        cfg["post_norm_eps"] = 1e-8;
        cfg["qk_scale_factor"] = qk_scale;
        cfg["output_multiplier"] = config_number(f.get(key("logit_scale")));
        if (const gguf::Value* cap = f.find(key("final_logit_softcapping"))) {
            cfg["final_logit_softcapping"] = config_number(*cap);
        }
        cfg["hidden_activation"] = "silu";
        cfg["attention_bias"] = false;
        cfg["tie_word_embeddings"] = f.find_tensor("output.weight") == nullptr;
        // llama.cpp unpermuted attn_q/attn_k into interleaved (NORM) RoPE layout.
        cfg["rope_interleaved"] = true;
        for (const auto& [k, field] : {std::pair{"tokenizer.ggml.bos_token_id", "bos_token_id"},
                                       std::pair{"tokenizer.ggml.padding_token_id", "pad_token_id"}}) {
            if (const gguf::Value* v = f.find(k)) cfg[field] = v->as_int();
        }

        ImportPlan p;
        p.kind = ImportPlan::Kind::Language;
        p.config = std::move(cfg);
        map_tensors(f, kArch, build_layout(d), p);
        return p;
    }
};

}  // namespace

const Architecture& muse_glimmer() {
    static const MuseGlimmer a;
    return a;
}

}  // namespace xs::gguf_import

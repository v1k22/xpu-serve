#pragma once

// A tiny Qwen-Image 2.1 pipeline's GGUF files as unsloth's are (gguf_import_qwen_image.cpp, the hub's -hf tests): the
// DiT's file (no metadata, ComfyUI's names, gate and up fused, txt_in and img_in in BF16, matrices in Q8_0), a Qwen3-VL
// text decoder's file (qwen3vl, Q8_0), each with its twin (the values its encoding decodes to, under the release's
// names), and a base pipeline's configs with placeholder weights.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "io/gguf_test_util.h"
#include "io/safetensors_writer.h"
#include "util/half.h"

namespace xs::test::qwen_image_gguf {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr int64_t kD = 64, kHeads = 2, kHeadDim = 32, kCh = 16, kCtx = 64, kFfn = 192, kLayers = 2;
constexpr int64_t kVocab = 96, kTeLayers = 2, kTeHeads = 4, kTeKv = 2, kTeHeadDim = 16, kTeFfn = 128;

inline void write_json(const fs::path& p, const Json& j) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << j.dump(1);
}

// The base pipeline: its configs, and placeholder files where its other components' would be.
inline void write_base(const fs::path& dir) {
    write_json(dir / "model_index.json",
               Json::parse(R"({"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"],
                   "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                   "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
                   "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
                   "vae": ["diffusers", "AutoencoderKLQwenImage21"]})"));
    Json te = Json::parse(R"({"model_type": "qwen3_vl", "text_config": {"attention_bias": false, "hidden_act": "silu",
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-06, "rope_theta": 5000000,
        "rope_scaling": {"mrope_interleaved": true, "mrope_section": [4, 2, 2], "rope_type": "default"}}})");
    te["text_config"]["hidden_size"] = kCtx;
    te["text_config"]["intermediate_size"] = kTeFfn;
    te["text_config"]["num_hidden_layers"] = kTeLayers;
    te["text_config"]["num_attention_heads"] = kTeHeads;
    te["text_config"]["num_key_value_heads"] = kTeKv;
    te["text_config"]["head_dim"] = kTeHeadDim;
    te["text_config"]["vocab_size"] = kVocab;
    write_json(dir / "text_encoder" / "config.json", te);
    write_json(dir / "transformer" / "config.json", Json{{"_class_name", "QwenImage21Transformer2DModel"},
                                                         {"attention_head_dim", kHeadDim},
                                                         {"axes_dims_rope", {8, 12, 12}},
                                                         {"context_in_dim", kCtx},
                                                         {"in_channels", kCh},
                                                         {"num_attention_heads", kHeads},
                                                         {"num_layers", kLayers},
                                                         {"out_channels", kCh},
                                                         {"patch_size", 1},
                                                         {"mlp_ratio", 3},
                                                         {"eps", 1e-6},
                                                         {"causal_condition", true}});
    Json vae = Json::parse(R"({"_class_name": "AutoencoderKLQwenImage21", "attn_scales": [], "base_dim": 8,
        "decoder_base_dim": 8, "dim_mult": [1, 2, 4, 8, 8], "is_residual": true, "num_res_blocks": 2,
        "out_channels": 4, "temperal_downsample": [false, true, true, true], "z_dim": 16})");
    vae["latents_mean"] = std::vector<double>(16, 0.0);
    vae["latents_std"] = std::vector<double>(16, 1.0);
    write_json(dir / "vae" / "config.json", vae);
    write_json(dir / "scheduler" / "scheduler_config.json",
               Json::parse(R"({"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": true,
                   "base_image_seq_len": 256, "max_image_seq_len": 8192, "base_shift": 0.5, "max_shift": 0.9,
                   "shift_terminal": 0.02, "time_shift_type": "exponential"})"));
    // the base's other weights: a tensor each, which nothing here reads
    for (const auto& [folder, file] :
         {std::pair<const char*, const char*>{"vae", "diffusion_pytorch_model.safetensors"},
          {"text_encoder", "model.safetensors"}}) {
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{std::string(folder) + ".placeholder", xs::DType::F32, {2}}};
        u.write = [](std::ostream& out) {
            const float v[2] = {1.0f, 2.0f};
            out.write(reinterpret_cast<const char*>(v), sizeof v);
        };
        xs::write_safetensors(dir / folder / file, {u});
    }
    fs::create_directories(dir / "processor");
    std::ofstream(dir / "processor" / "tokenizer.json") << "{}";
}

struct Tensor {
    std::vector<float> values;  // as the twin holds them: what the file's encoding decodes to
    xs::Dims shape;             // row-major
};

// A tensor into both the file (in `type`) and the twin (its decoded values).
class Pair {
public:
    explicit Pair(uint32_t seed) : rng_(seed) {}
    void add(GgufWriter& w, const std::string& file_name, const std::string& twin_name, xs::Dims shape, uint32_t type,
             float scale = 0.2f, float offset = 0.0f) {
        std::uniform_real_distribution<float> u(-scale, scale);
        const int64_t n = xs::numel(shape);
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v)
            x = offset + u(rng_);
        std::vector<float> decoded(v.size());
        std::string bytes;
        if (type == kGgmlQ8_0) {
            bytes = encode_q8_0(v.data(), n, decoded.data());
        } else if (type == kGgmlBF16) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint16_t b = xs::f32_to_bf16(v[i]);
                bytes += pod_bytes(b);
                decoded[i] = xs::bf16_to_f32(b);
            }
        } else {
            bytes = pod_bytes(v);
            decoded = v;
        }
        std::vector<int64_t> dims(shape.rbegin(), shape.rend());
        w.tensor(file_name, dims, type, bytes);
        twin_[twin_name] = Tensor{decoded, shape};
    }
    std::map<std::string, Tensor>& twin() { return twin_; }

private:
    std::mt19937 rng_;
    std::map<std::string, Tensor> twin_;
};

// The DiT's file and its twin.
inline GgufWriter dit_file(Pair& p, bool swap_gate_up = false) {
    GgufWriter w;
    const std::string m = "model.diffusion_model.";
    p.add(w, m + "img_in.weight", "img_in.weight", {kD, kCh}, kGgmlBF16);
    p.add(w, m + "txt_in.text_norm.weight", "txt_in.text_norm.weight", {kCtx}, kGgmlBF16, 0.1f);
    p.add(w, m + "txt_in.in_layer.weight", "txt_in.in_layer.weight", {kD, kCtx}, kGgmlBF16);
    p.add(w, m + "txt_in.out_layer.weight", "txt_in.out_layer.weight", {kD, kD}, kGgmlBF16);
    p.add(w, m + "time_text_embed.timestep_embedder.linear_1.weight",
          "time_text_embed.timestep_embedder.linear_1.weight", {kD, 256}, kGgmlQ8_0, 0.1f);
    p.add(w, m + "time_text_embed.timestep_embedder.linear_2.weight",
          "time_text_embed.timestep_embedder.linear_2.weight", {kD, kD}, kGgmlQ8_0);
    p.add(w, m + "modulation.1.weight", "modulation.1.weight", {4 * kD, kD}, kGgmlQ8_0);
    p.add(w, m + "norm_out.linear.weight", "norm_out.linear.weight", {kD, kD}, kGgmlF32);
    p.add(w, m + "proj_out.weight", "proj_out.weight", {kCh, kD}, kGgmlQ8_0);
    for (int64_t l = 0; l < kLayers; ++l) {
        const std::string b = "transformer_blocks." + std::to_string(l) + ".";
        for (const char* q : {"to_q", "to_k", "to_v"}) {
            p.add(w, m + b + "attn." + q + ".weight", b + "attn." + q + ".weight", {kD, kD}, kGgmlQ8_0);
        }
        p.add(w, m + b + "attn.to_out.0.weight", b + "attn.to_out.0.weight", {kD, kD}, kGgmlQ8_0);
        p.add(w, m + b + "attn.norm_q.weight", b + "attn.norm_q.weight", {kHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, m + b + "attn.norm_k.weight", b + "attn.norm_k.weight", {kHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, m + b + "img_mlp.gate_up.weight", b + "img_mlp.gate_up", {2 * kFfn, kD}, kGgmlQ8_0);
        p.add(w, m + b + "img_mlp.out.weight", b + "img_mlp.out.weight", {kD, kFfn}, kGgmlQ8_0);
        // the twin's gate and up: the fused tensor's halves by rows
        auto& twin = p.twin();
        const Tensor gu = twin.at(b + "img_mlp.gate_up");
        twin.erase(b + "img_mlp.gate_up");
        const auto half = static_cast<size_t>(kFfn * kD);
        Tensor gate{std::vector<float>(gu.values.begin(), gu.values.begin() + static_cast<std::ptrdiff_t>(half)),
                    {kFfn, kD}};
        Tensor up{std::vector<float>(gu.values.begin() + static_cast<std::ptrdiff_t>(half), gu.values.end()),
                  {kFfn, kD}};
        twin[b + "img_mlp.gate_layer.weight"] = swap_gate_up ? up : gate;
        twin[b + "img_mlp.proj.weight"] = swap_gate_up ? gate : up;
    }
    return w;
}

// The text decoder's file (qwen3vl) and its twin.
inline GgufWriter text_file(Pair& p) {
    GgufWriter w;
    w.string("general.architecture", "qwen3vl").u32("general.quantization_version", 2);
    w.u32("qwen3vl.block_count", kTeLayers).u32("qwen3vl.context_length", 4096);
    w.u32("qwen3vl.embedding_length", kCtx).u32("qwen3vl.feed_forward_length", kTeFfn);
    w.u32("qwen3vl.attention.head_count", kTeHeads).u32("qwen3vl.attention.head_count_kv", kTeKv);
    w.u32("qwen3vl.attention.key_length", kTeHeadDim).u32("qwen3vl.attention.value_length", kTeHeadDim);
    w.f32("qwen3vl.rope.freq_base", 5000000.0f).f32("qwen3vl.attention.layer_norm_rms_epsilon", 1e-6f);
    w.i32s("qwen3vl.rope.dimension_sections", {4, 2, 2, 0}).u32("qwen3vl.n_deepstack_layers", 3);
    const std::string m = "model.language_model.";
    p.add(w, "token_embd.weight", m + "embed_tokens.weight", {kVocab, kCtx}, kGgmlQ8_0, 0.5f);
    p.add(w, "output_norm.weight", m + "norm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
    p.add(w, "output.weight", "lm_head.weight", {kVocab, kCtx}, kGgmlQ8_0);
    for (int64_t l = 0; l < kTeLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", L = m + "layers." + std::to_string(l) + ".";
        p.add(w, b + "attn_q.weight", L + "self_attn.q_proj.weight", {kTeHeads * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_k.weight", L + "self_attn.k_proj.weight", {kTeKv * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_v.weight", L + "self_attn.v_proj.weight", {kTeKv * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_output.weight", L + "self_attn.o_proj.weight", {kCtx, kTeHeads * kTeHeadDim}, kGgmlQ8_0);
        p.add(w, b + "attn_q_norm.weight", L + "self_attn.q_norm.weight", {kTeHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "attn_k_norm.weight", L + "self_attn.k_norm.weight", {kTeHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "attn_norm.weight", L + "input_layernorm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "ffn_norm.weight", L + "post_attention_layernorm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "ffn_gate.weight", L + "mlp.gate_proj.weight", {kTeFfn, kCtx}, kGgmlQ8_0);
        p.add(w, b + "ffn_up.weight", L + "mlp.up_proj.weight", {kTeFfn, kCtx}, kGgmlQ8_0);
        p.add(w, b + "ffn_down.weight", L + "mlp.down_proj.weight", {kCtx, kTeFfn}, kGgmlQ8_0);
    }
    return w;
}

}  // namespace xs::test::qwen_image_gguf

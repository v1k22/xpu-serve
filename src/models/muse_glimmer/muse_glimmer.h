#pragma once

// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B): dense causal transformer with
//   - weightless RMSNorm on token embeddings,
//   - 3:1 sliding-window / full attention with NoPE on full-attention layers (layer_rope_theta[i] == 0),
//   - Gemma-style (1 + w) sandwich norms (rms_norm_eps=1e-5 pre, post_norm_eps=1e-8 post),
//   - weightless QK-norm with Q scaled by qk_scale_factor (3.87),
//   - sigmoid output gate before o_proj (reading pre-attention normed hidden state),
//   - SwiGLU MLP, standard final RMSNorm (no +1), output_multiplier, and final_logit_softcapping,
//   - optional external DFlash / DFlash2 block drafter (--drafter / -hfd).

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/model.h"

namespace xs::muse_glimmer {

struct Config {
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_layers = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t max_position = 0;
    int64_t sliding_window = 0;

    double rms_norm_eps = 1e-5;
    double post_norm_eps = 1e-8;
    double qk_scale_factor = 1.0;
    double output_multiplier = 1.0;
    double final_logit_softcapping = 0.0;
    double rope_theta = 500000.0;

    bool tie_word_embeddings = false;
    bool rope_interleaved = false;  // true for llama.cpp GGUF imports whose Q/K were unpermuted for NORM RoPE

    std::vector<bool> sliding;            // true = sliding_attention, false = full_attention
    std::vector<double> layer_rope_theta; // per-layer RoPE theta (0 = NoPE)
};

// Parses config.json (either top-level "muse_glimmer" with nested "text_config" or standalone "muse_glimmer_text").
Config parse_config(const nlohmann::json& config);

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config,
                            const LoadOptions& options = {});

}  // namespace xs::muse_glimmer

#pragma once

// SmolVLA (LeRobot policy type "smolvla", lerobot/smolvla_base). Reference: lerobot src/lerobot/policies/smolvla/
// (modeling_smolvla.py, smolvlm_with_expert.py, processor_smolvla.py) and transformers' SmolVLM.
//
// A SmolVLM2 prefix and an action expert of the same depth. Each camera, resized with padding to 512 x 512, goes
// through SmolVLM's SigLIP tower (16-pixel patches, 1024 tokens), whose pixel shuffle (4 x 4 neighbours into one
// token) and projection give 64 tokens; then the prompt (the instruction ending in a newline, padded) and one token of
// the robot state (state_proj). The first num_vlm_layers layers of SmolLM2 run over them: the cameras and the prompt
// see each other, the state token sees them and itself. The expert, narrower (expert_width_multiplier), runs once per
// flow step over the action tokens: every self_attn_every_n_layers-th layer attends to the prefix's keys of that layer
// and to the action tokens before it (causal); the others cross-attend to the prefix alone, through keys and values
// the expert projects from the prefix layer's own (computed once per call). The flow time enters with the noisy
// actions through action_time_mlp. Processors (models/lerobot): the state's and the actions' normalization, by the
// statistics the checkpoint carries for them (smolvla_base carries none: its values pass as they are). Serving: the
// checkpoint as LeRobot writes it, plus SmolVLM2's tokenizer.json in the same directory.

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/lerobot/lerobot.h"
#include "models/policy.h"

namespace xs::smolvla {

// A Llama-style text stack (SmolLM2, and the expert cut from its config).
struct LlamaDims {
    int64_t width = 0;
    int64_t depth = 0;
    int64_t mlp = 0;
    int64_t heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
};

// SmolVLM's SigLIP vision tower.
struct VisionDims {
    int64_t width = 0;
    int64_t depth = 0;
    int64_t mlp = 0;
    int64_t heads = 0;
    int64_t patch = 0;
    int64_t image = 0;  // the square side it reads
};

struct Config {
    std::vector<CameraSpec> cameras;
    int64_t state_dim = 0;
    int64_t action_dim = 0;
    int64_t max_state_dim = 32;
    int64_t max_action_dim = 32;
    int64_t horizon = 50;  // chunk_size
    int steps = 10;        // num_steps
    double min_period = 4e-3;
    double max_period = 4.0;
    int64_t prompt_tokens = 48;  // tokenizer_max_length
    std::string vlm_name;        // vlm_model_name: where the tokenizer comes from
    VisionDims vision;
    int64_t scale_factor = 4;  // the connector's pixel shuffle: scale_factor^2 patches a token
    LlamaDims vlm;             // the first num_vlm_layers of the text model
    LlamaDims expert;
    int64_t self_attn_every = 2;  // the expert layers that attend to the action tokens too: l % self_attn_every == 0
    float rms_eps = 1e-5f;
    float vision_eps = 1e-6f;
    double rope_base = 10000.0;       // smolvlm_with_expert.py apply_rope (not the text config's rope_theta)
    lerobot::Normalizer state_norm;   // observation.state
    lerobot::Normalizer action_norm;  // action
};

// Parses config.json (`feature_order` as lerobot::parse_features takes it). The VLM's dimensions are the ones of the
// release config.json names (vlm_model_name), which the checkpoint's weights are checked against.
Config parse_config(const nlohmann::json& config, std::span<const std::string> feature_order = {});

std::unique_ptr<Policy> load(const std::filesystem::path& dir, const nlohmann::json& config);

}  // namespace xs::smolvla

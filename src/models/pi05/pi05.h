#pragma once

// π0.5 (LeRobot policy type "pi05"). Reference: lerobot src/lerobot/policies/pi05/ (modeling_pi05.py,
// processor_pi05.py) and pi_gemma.py, a port of Physical Intelligence's openpi.
//
// A PaliGemma prefix (SigLIP So400m/14 per camera -> 256 tokens each, then the prompt, through Gemma 2B; bidirectional,
// prompt padding masked) and a Gemma 300M action expert that runs once per flow step over the action tokens, reading
// every prefix layer's keys and values. The flow timestep conditions the expert through adaptive RMSNorm (scale, shift
// and a residual gate per norm), so each step's modulation is a constant of the graph. The robot state enters the
// prompt as 256-bin integers. Serving: the checkpoint as LeRobot writes it, plus the PaliGemma tokenizer.json in the
// same directory. Its processors (policy_preprocessor.json, policy_postprocessor.json) normalize the state before it
// is binned and unnormalize the actions, with the statistics in their state files; a camera of any size is resized
// to the network's square as LeRobot's _preprocess_images does.

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/policy.h"

namespace xs::pi05 {

struct GemmaDims {
    int64_t width = 0;
    int64_t depth = 0;
    int64_t mlp = 0;
    int64_t heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
};

// LeRobot's normalization modes (processor/normalize_processor.py), per feature type.
enum class NormMode { Identity, MeanStd, MinMax, Quantiles, Quantile10 };

// How one feature (the state in, the actions out) maps to the network's range and back, as LeRobot's normalizer and
// unnormalizer steps compute it in float32.
struct Normalizer {
    NormMode mode = NormMode::Identity;
    std::vector<float> low;   // mean (MEAN_STD), min, q01 (QUANTILES) or q10 (QUANTILE10)
    std::vector<float> high;  // std (MEAN_STD), max, q99 or q90
    float eps = 1e-8f;

    std::vector<float> normalize(std::span<const float> x) const;  // the robot's values -> the network's
    void unnormalize(std::span<float> x) const;                    // the network's values -> the robot's, in place
};

struct Config {
    std::vector<CameraSpec> cameras;
    int64_t image_size = 224;
    int64_t state_dim = 0;
    int64_t action_dim = 0;
    int64_t max_action_dim = 32;
    int64_t horizon = 50;  // chunk_size
    int steps = 10;
    double min_period = 4e-3;
    double max_period = 4.0;
    int64_t prompt_tokens = 200;  // tokenizer_max_length: the prompt is padded (and truncated) to this
    GemmaDims vlm;
    GemmaDims expert;
    Normalizer state_norm;   // observation.state, before it is binned into the prompt
    Normalizer action_norm;  // action, after the flow
};

// Parses config.json. `feature_order` lists input_features' names in the file's order, which is the order LeRobot
// reads the cameras in (nlohmann::json sorts keys); empty: the parsed object's order.
Config parse_config(const nlohmann::json& config, std::span<const std::string> feature_order = {});

// Reads the checkpoint's processors beside config.json into `c` (normalization of the state and the actions) and
// refuses a step this runtime does not do by name. A checkpoint without them reads its values as they come.
void read_processors(const std::filesystem::path& dir, Config& c);

std::unique_ptr<Policy> load(const std::filesystem::path& dir, const nlohmann::json& config);

}  // namespace xs::pi05

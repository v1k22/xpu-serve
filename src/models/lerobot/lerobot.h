#pragma once

// What LeRobot's policies share around their networks (lerobot src/lerobot/processor/, policies/common/vla_utils.py):
// the features config.json declares, the processors a checkpoint saves beside it (the normalization of the state and
// of the actions, in policy_preprocessor.json and policy_postprocessor.json with their statistics files), and a
// camera's resize with padding to the network's square. π0.5 (models/pi05) and SmolVLA (models/smolvla) read them;
// each policy's own processor steps stay its own.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "image/image.h"
#include "models/policy.h"

namespace xs::lerobot {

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

// config.json's input and output features: the cameras in the order LeRobot reads them, the state's and the
// action's sizes. A camera is [3, H, W], the state and the action vectors, the action at most `max_action_dim`
// values; any other input feature is refused by name.
struct Features {
    std::vector<CameraSpec> cameras;
    int64_t state_dim = 0;
    int64_t action_dim = 0;
};
// `feature_order` lists input_features' names in the file's order, which is the order LeRobot reads the cameras in
// (nlohmann::json sorts keys); empty: the parsed object's order.
Features parse_features(const nlohmann::json& config, std::span<const std::string> feature_order,
                        int64_t max_action_dim);
// The names of <dir>/config.json's input_features in the file's order; empty when it has none.
std::vector<std::string> feature_order(const std::filesystem::path& dir);

struct Processors {
    Normalizer state;   // observation.state, in the preprocessor
    Normalizer action;  // action, in the postprocessor
};
// A policy's own preprocessor step (`step` as the file has it): true when `name` is one, after refusing by name a
// setting the policy does not run; false for a step it does not know.
using PolicyStep = std::function<bool(const std::string& name, const nlohmann::json& step)>;
// Reads the processors beside config.json (each file optional: a checkpoint without them reads its values as they
// come). LeRobot's own steps are read here: renaming (none), batching and devices, normalization (no camera's, the
// state's), the tokenizer (its max_length must be config.json's `prompt_tokens`), relative actions (refused); any
// other step goes to `policy_step`, and one it does not know is refused by name.
Processors read_processors(const std::filesystem::path& dir, int64_t state_dim, int64_t action_dim,
                           int64_t prompt_tokens, const PolicyStep& policy_step);

// How a camera's image is fitted into the network's square, when its size is not the square's: resized bilinearly
// (torch's interpolate, align_corners false, no antialias) to fit keeping the aspect ratio, then padded with zeros.
enum class Padding {
    Centered,  // openpi's resize_with_pad_torch (π0.5): centred, the resized values clamped to [0, 1]
    TopLeft,   // vla_utils.py resize_with_pad (SmolVLA): the padding on the left and the top
};
// A camera's image as a size x size square of values in [0, 1] (u8 / 255): height x width x 3, row-major.
std::vector<float> fit_square(const image::Image& img, int64_t size, Padding padding);

}  // namespace xs::lerobot

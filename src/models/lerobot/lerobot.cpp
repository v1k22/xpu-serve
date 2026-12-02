#include "models/lerobot/lerobot.h"

#include <algorithm>
#include <fstream>
#include <optional>
#include <utility>

#include "io/safetensors.h"
#include "models/config_util.h"
#include "util/error.h"

namespace xs::lerobot {
namespace {

std::vector<int64_t> feature_shape(const nlohmann::json& feature, const std::string& where) {
    if (!feature.contains("shape") || !feature.at("shape").is_array()) fail(where, ": missing shape");
    return feature.at("shape").get<std::vector<int64_t>>();
}

NormMode norm_mode(const std::string& name, const std::string& where) {
    if (name == "IDENTITY") return NormMode::Identity;
    if (name == "MEAN_STD") return NormMode::MeanStd;
    if (name == "MIN_MAX") return NormMode::MinMax;
    if (name == "QUANTILES") return NormMode::Quantiles;
    if (name == "QUANTILE10") return NormMode::Quantile10;
    fail(where, ": normalization mode '", name,
         "' is not supported (IDENTITY, MEAN_STD, MIN_MAX, QUANTILES, QUANTILE10)");
}

// The statistics a mode reads (normalize_processor.py _apply_transform).
std::pair<const char*, const char*> mode_stats(NormMode mode) {
    switch (mode) {
        case NormMode::MeanStd:
            return {"mean", "std"};
        case NormMode::MinMax:
            return {"min", "max"};
        case NormMode::Quantiles:
            return {"q01", "q99"};
        case NormMode::Quantile10:
            return {"q10", "q90"};
        case NormMode::Identity:
            break;
    }
    return {nullptr, nullptr};
}

std::vector<float> stat_values(const SafetensorsFile& file, const std::string& name, int64_t dim,
                               const std::string& where) {
    const auto it = file.tensors().find(name);
    if (it == file.tensors().end()) fail(where, ": the statistics have no '", name, "'");
    const TensorView& t = it->second;
    XS_CHECK(t.dtype == DType::F32 && t.numel() == dim, where, ": '", name, "' is ", dtype_name(t.dtype), " ",
             dims_to_string(t.shape), "; want ", dim, " f32 values");
    const auto* v = static_cast<const float*>(t.data);
    return {v, v + dim};
}

// One normalizer or unnormalizer step: the normalizer of feature `key` (type `type`, `dim` values), or nullopt when
// the step lists no such feature. LeRobot leaves a feature without statistics as it is.
std::optional<Normalizer> step_normalizer(const std::filesystem::path& dir, const nlohmann::json& step,
                                          const std::string& key, const std::string& type, int64_t dim,
                                          const std::string& where) {
    const nlohmann::json config = step.value("config", nlohmann::json::object());
    const nlohmann::json features = config.value("features", nlohmann::json::object());
    if (!features.contains(key)) return std::nullopt;
    Normalizer n;
    n.eps = static_cast<float>(config.value("eps", 1e-8));
    const nlohmann::json norm_map = config.value("norm_map", nlohmann::json::object());
    const NormMode mode =
        norm_mode(norm_map.contains(type) ? norm_map.at(type).get<std::string>() : "IDENTITY", where + " norm_map");
    if (mode == NormMode::Identity || !step.contains("state_file")) return n;
    const SafetensorsFile stats(dir / step.at("state_file").get<std::string>());
    const std::string prefix = key + ".";
    const bool any = std::any_of(stats.tensors().begin(), stats.tensors().end(),
                                 [&](const auto& t) { return t.first.rfind(prefix, 0) == 0; });
    if (!any) return n;
    const auto [low, high] = mode_stats(mode);
    n.mode = mode;
    n.low = stat_values(stats, prefix + low, dim, where);
    n.high = stat_values(stats, prefix + high, dim, where);
    return n;
}

bool enabled(const nlohmann::json& step) {
    return step.value("config", nlohmann::json::object()).value("enabled", false);
}

}  // namespace

std::vector<float> Normalizer::normalize(std::span<const float> x) const {
    std::vector<float> out(x.begin(), x.end());
    if (mode == NormMode::Identity) return out;
    XS_CHECK(x.size() == low.size(), "lerobot: normalizing ", x.size(), " values with statistics of ", low.size());
    for (size_t i = 0; i < out.size(); ++i) {
        if (mode == NormMode::MeanStd) {
            out[i] = (x[i] - low[i]) / (high[i] + eps);
        } else {
            const float range = high[i] - low[i];
            const float denom = range == 0.0f ? eps : range;
            out[i] = 2.0f * (x[i] - low[i]) / denom - 1.0f;
        }
    }
    return out;
}

void Normalizer::unnormalize(std::span<float> x) const {
    if (mode == NormMode::Identity) return;
    XS_CHECK(x.size() == low.size(), "lerobot: unnormalizing ", x.size(), " values with statistics of ", low.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (mode == NormMode::MeanStd) {
            x[i] = x[i] * high[i] + low[i];
            continue;
        }
        const float range = high[i] - low[i];
        const float denom = range == 0.0f ? eps : range;
        x[i] = mode == NormMode::MinMax ? (x[i] + 1.0f) / 2.0f * denom + low[i] : (x[i] + 1.0f) * denom / 2.0f + low[i];
    }
}

Features parse_features(const nlohmann::json& j, std::span<const std::string> feature_order, int64_t max_action_dim) {
    const std::string where = "config.json";
    if (!j.contains("input_features") || !j.at("input_features").is_object()) fail(where, ": missing input_features");
    std::vector<std::string> names(feature_order.begin(), feature_order.end());
    if (names.empty()) {
        for (const auto& [name, feature] : j.at("input_features").items())
            names.push_back(name);
    }
    XS_CHECK(names.size() == j.at("input_features").size(), where, ": input_features order lists ", names.size(),
             " features, the object has ", j.at("input_features").size());
    Features f;
    for (const std::string& name : names) {
        const nlohmann::json& feature = j.at("input_features").at(name);
        const std::string type = cfg::get_string(feature, "type", where + " input_features." + name);
        const auto shape = feature_shape(feature, where + " input_features." + name);
        if (type == "VISUAL") {
            XS_CHECK(shape.size() == 3 && shape[0] == 3, where, ": camera ", name, " must be [3, H, W]");
            f.cameras.push_back(CameraSpec{name, shape[1], shape[2]});
        } else if (type == "STATE") {
            XS_CHECK(shape.size() == 1, where, ": ", name, " must be a vector");
            f.state_dim = shape[0];
        } else {
            fail(where, ": input feature ", name, " of type ", type, " is not supported");
        }
    }
    XS_CHECK(!f.cameras.empty(), where, ": no camera (VISUAL) input feature");
    XS_CHECK(f.state_dim > 0, where, ": no observation.state input feature");
    if (!j.contains("output_features") || !j.at("output_features").contains("action")) {
        fail(where, ": missing output_features.action");
    }
    const auto action = feature_shape(j.at("output_features").at("action"), where + " output_features.action");
    XS_CHECK(action.size() == 1 && action[0] <= max_action_dim, where, ": action must be a vector of at most ",
             max_action_dim, " values");
    f.action_dim = action[0];
    return f;
}

std::vector<std::string> feature_order(const std::filesystem::path& dir) {
    std::vector<std::string> order;
    std::ifstream in(dir / "config.json");
    const auto ordered = nlohmann::ordered_json::parse(in, nullptr, false);
    if (ordered.is_object() && ordered.contains("input_features") && ordered.at("input_features").is_object()) {
        for (const auto& [name, feature] : ordered.at("input_features").items())
            order.push_back(name);
    }
    return order;
}

Processors read_processors(const std::filesystem::path& dir, int64_t state_dim, int64_t action_dim,
                           int64_t prompt_tokens, const PolicyStep& policy_step) {
    Processors p;
    const std::filesystem::path pre_path = dir / "policy_preprocessor.json";
    if (std::filesystem::exists(pre_path)) {
        const std::string where = "policy_preprocessor.json";
        const nlohmann::json pre = cfg::read_json(pre_path);
        for (const auto& step : pre.value("steps", nlohmann::json::array())) {
            const std::string name = step.value("registry_name", "");
            const nlohmann::json config = step.value("config", nlohmann::json::object());
            if (name == "to_batch_processor" || name == "device_processor") continue;
            if (name == "rename_observations_processor") {
                if (!config.value("rename_map", nlohmann::json::object()).empty()) {
                    fail(where, ": rename_map (renaming observations) is not supported");
                }
            } else if (name == "relative_actions_processor") {
                if (enabled(step)) fail(where, ": relative actions (relative_actions_processor) are not supported");
            } else if (name == "normalizer_processor") {
                const nlohmann::json features = config.value("features", nlohmann::json::object());
                for (const auto& [key, feature] : features.items()) {
                    const std::string type = feature.value("type", "");
                    if (type == "VISUAL") {
                        const auto n = step_normalizer(dir, step, key, type, 3, where);
                        if (n && n->mode != NormMode::Identity) {
                            fail(where, ": normalizing camera images (", key, ") is not supported");
                        }
                    }
                }
                if (auto n = step_normalizer(dir, step, "observation.state", "STATE", state_dim, where)) {
                    p.state = std::move(*n);
                }
                // The action's normalization in the preprocessor is the training target's; the postprocessor's
                // unnormalizer is what a call reads.
            } else if (name == "tokenizer_processor") {
                const int64_t max_length = config.value("max_length", prompt_tokens);
                XS_CHECK(max_length == prompt_tokens, where, ": the tokenizer's max_length ", max_length,
                         " is not config.json's tokenizer_max_length ", prompt_tokens);
            } else if (!policy_step || !policy_step(name, step)) {
                fail(where, ": processor step '", name, "' is not supported");
            }
        }
    }
    const std::filesystem::path post_path = dir / "policy_postprocessor.json";
    if (std::filesystem::exists(post_path)) {
        const std::string where = "policy_postprocessor.json";
        const nlohmann::json post = cfg::read_json(post_path);
        for (const auto& step : post.value("steps", nlohmann::json::array())) {
            const std::string name = step.value("registry_name", "");
            if (name == "device_processor") continue;
            if (name == "absolute_actions_processor") {
                if (enabled(step)) fail(where, ": relative actions (absolute_actions_processor) are not supported");
            } else if (name == "unnormalizer_processor") {
                if (auto n = step_normalizer(dir, step, "action", "ACTION", action_dim, where)) {
                    p.action = std::move(*n);
                }
            } else {
                fail(where, ": processor step '", name, "' is not supported");
            }
        }
    }
    return p;
}

std::vector<float> fit_square(const image::Image& img, int64_t size, Padding padding) {
    std::vector<float> out(static_cast<size_t>(size * size * 3), 0.0f);
    if (img.width == size && img.height == size) {
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = static_cast<float>(img.rgb[i]) / 255.0f;
        return out;
    }
    const double ratio = std::max(static_cast<double>(img.width) / static_cast<double>(size),
                                  static_cast<double>(img.height) / static_cast<double>(size));
    const auto height = static_cast<int64_t>(static_cast<double>(img.height) / ratio);
    const auto width = static_cast<int64_t>(static_cast<double>(img.width) / ratio);
    XS_CHECK(height > 0 && width > 0, "lerobot: a ", img.width, "x", img.height, " image leaves nothing at ", size, "x",
             size);
    const std::vector<float> resized = image::resize_bilinear_unit(img, width, height);
    const bool centered = padding == Padding::Centered;
    const int64_t top = centered ? (size - height) / 2 : size - height;
    const int64_t left = centered ? (size - width) / 2 : size - width;
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            for (int ch = 0; ch < 3; ++ch) {
                const float v = resized[static_cast<size_t>((y * width + x) * 3 + ch)];
                out[static_cast<size_t>(((y + top) * size + x + left) * 3 + ch)] =
                    centered ? std::clamp(v, 0.0f, 1.0f) : v;
            }
        }
    }
    return out;
}

}  // namespace xs::lerobot

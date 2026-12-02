#include <algorithm>
#include <optional>
#include <utility>

#include "io/safetensors.h"
#include "models/config_util.h"
#include "models/pi05/pi05.h"
#include "util/error.h"

namespace xs::pi05 {
namespace {

// openpi gemma.py get_config.
GemmaDims gemma_variant(const std::string& name, const std::string& where) {
    if (name == "gemma_2b") return GemmaDims{2048, 18, 16384, 8, 1, 256};
    if (name == "gemma_300m") return GemmaDims{1024, 18, 4096, 8, 1, 256};
    fail(where, ": Gemma variant '", name, "' is not supported (gemma_2b, gemma_300m)");
}

}  // namespace

void read_processors(const std::filesystem::path& dir, Config& c) {
    lerobot::Processors p = lerobot::read_processors(
        dir, c.state_dim, c.action_dim, c.prompt_tokens, [](const std::string& name, const nlohmann::json& step) {
            if (name != "pi05_prepare_state_tokenizer_processor_step") return false;
            const nlohmann::json config = step.value("config", nlohmann::json::object());
            if (!config.value("include_state_in_prompt", true)) {
                fail(
                    "policy_preprocessor.json: a prompt without the state "
                    "(include_state_in_prompt false) is not supported");
            }
            return true;
        });
    c.state_norm = std::move(p.state);
    c.action_norm = std::move(p.action);
}

Config parse_config(const nlohmann::json& j, std::span<const std::string> feature_order) {
    const std::string where = "config.json";
    if (cfg::get_string(j, "type", where) != "pi05") fail(where, ": type is not pi05");
    for (const char* flag : {"use_visual_memory", "use_proprioceptive_memory", "use_relative_actions"}) {
        if (cfg::get_bool_or(j, flag, false, where)) fail(where, ": ", flag, " is not supported yet");
    }
    if (cfg::get_int_or(j, "n_obs_steps", 1, where) != 1) fail(where, ": n_obs_steps other than 1 is not supported");

    Config c;
    c.vlm = gemma_variant(cfg::get_string(j, "paligemma_variant", where), where);
    c.expert = gemma_variant(cfg::get_string(j, "action_expert_variant", where), where);
    XS_CHECK(c.vlm.depth == c.expert.depth && c.vlm.head_dim == c.expert.head_dim &&
                 c.vlm.kv_heads == c.expert.kv_heads && c.vlm.heads == c.expert.heads,
             where, ": the action expert must match the VLM's depth and attention layout");
    c.horizon = cfg::get_int(j, "chunk_size", where);
    c.max_action_dim = cfg::get_int(j, "max_action_dim", where);
    c.steps = static_cast<int>(cfg::get_int(j, "num_inference_steps", where));
    c.min_period = cfg::get_float(j, "min_period", where);
    c.max_period = cfg::get_float(j, "max_period", where);
    c.prompt_tokens = cfg::get_int(j, "tokenizer_max_length", where);
    if (j.contains("image_resolution")) {
        const auto res = j.at("image_resolution").get<std::vector<int64_t>>();
        XS_CHECK(res.size() == 2 && res[0] == res[1], where, ": image_resolution must be square");
        c.image_size = res[0];
    }
    XS_CHECK(c.image_size % 14 == 0, where, ": image_resolution ", c.image_size,
             " is not a multiple of the 14-pixel patch");

    lerobot::Features f = lerobot::parse_features(j, feature_order, c.max_action_dim);
    c.cameras = std::move(f.cameras);
    c.state_dim = f.state_dim;
    c.action_dim = f.action_dim;
    XS_CHECK(c.horizon > 0 && c.steps > 0 && c.prompt_tokens > 0, where,
             ": chunk_size, num_inference_steps and "
             "tokenizer_max_length must be positive");
    return c;
}

}  // namespace xs::pi05

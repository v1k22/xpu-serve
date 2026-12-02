#include <cmath>
#include <utility>

#include "models/config_util.h"
#include "models/smolvla/smolvla.h"
#include "util/error.h"

namespace xs::smolvla {
namespace {

// The VLMs a SmolVLA checkpoint can name (vlm_model_name), from their releases' config.json: the text model's
// dimensions before num_vlm_layers cuts it, the vision tower's, the connector's pixel shuffle.
struct Vlm {
    LlamaDims text;
    VisionDims vision;
    int64_t scale_factor = 0;
    float rms_eps = 0.0f;
    float vision_eps = 0.0f;
};

Vlm known_vlm(const std::string& name, const std::string& where) {
    if (name == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct") {
        return Vlm{LlamaDims{960, 32, 2560, 15, 5, 64}, VisionDims{768, 12, 3072, 12, 16, 512}, 4, 1e-5f, 1e-6f};
    }
    fail(where, ": vlm_model_name '", name, "' is not supported (HuggingFaceTB/SmolVLM2-500M-Video-Instruct)");
}

// smolvlm_with_expert.py get_intermediate_size.
int64_t intermediate_size(int64_t hidden) {
    int64_t h = 2 * hidden / 3;
    h = 4 * h;
    return 256 * ((h + 255) / 256);
}

}  // namespace

Config parse_config(const nlohmann::json& j, std::span<const std::string> feature_order) {
    const std::string where = "config.json";
    if (cfg::get_string(j, "type", where) != "smolvla") fail(where, ": type is not smolvla");
    if (cfg::get_int_or(j, "n_obs_steps", 1, where) != 1) fail(where, ": n_obs_steps other than 1 is not supported");
    for (const char* flag : {"adapt_to_pi_aloha", "use_delta_joint_actions_aloha", "add_image_special_tokens"}) {
        if (cfg::get_bool_or(j, flag, false, where)) fail(where, ": ", flag, " is not supported yet");
    }
    if (cfg::get_string(j, "attention_mode", where) != "cross_attn") {
        fail(where, ": attention_mode '", cfg::get_string(j, "attention_mode", where),
             "' is not supported (cross_attn)");
    }
    if (cfg::get_int_or(j, "prefix_length", 0, where) > 0)
        fail(where, ": prefix_length (a padded prefix) is not supported");
    if (j.contains("rtc_config") && j.at("rtc_config").is_object() && j.at("rtc_config").value("enabled", false)) {
        fail(where, ": real-time chunking (rtc_config) is not supported");
    }

    Config c;
    c.vlm_name = cfg::get_string(j, "vlm_model_name", where);
    const Vlm vlm = known_vlm(c.vlm_name, where);
    c.vision = vlm.vision;
    c.scale_factor = vlm.scale_factor;
    c.rms_eps = vlm.rms_eps;
    c.vision_eps = vlm.vision_eps;
    c.vlm = vlm.text;
    const int64_t layers = cfg::get_int_or(j, "num_vlm_layers", -1, where);
    XS_CHECK(layers <= vlm.text.depth, where, ": num_vlm_layers ", layers, " past the VLM's ", vlm.text.depth);
    if (layers > 0) c.vlm.depth = layers;
    const int64_t expert_layers = cfg::get_int_or(j, "num_expert_layers", -1, where);
    if (expert_layers > 0 && expert_layers != c.vlm.depth) {
        fail(where, ": num_expert_layers ", expert_layers, " other than num_vlm_layers (", c.vlm.depth,
             ") is not supported");
    }
    const double multiplier = cfg::get_float(j, "expert_width_multiplier", where);
    c.expert = c.vlm;
    c.expert.width = static_cast<int64_t>(static_cast<double>(c.vlm.width) * multiplier);
    c.expert.mlp = intermediate_size(c.expert.width);
    c.self_attn_every = cfg::get_int_or(j, "self_attn_every_n_layers", -1, where);

    c.horizon = cfg::get_int(j, "chunk_size", where);
    c.max_state_dim = cfg::get_int(j, "max_state_dim", where);
    c.max_action_dim = cfg::get_int(j, "max_action_dim", where);
    c.steps = static_cast<int>(cfg::get_int(j, "num_steps", where));
    c.min_period = cfg::get_float(j, "min_period", where);
    c.max_period = cfg::get_float(j, "max_period", where);
    c.prompt_tokens = cfg::get_int(j, "tokenizer_max_length", where);
    // resize_imgs_with_padding is (width, height); without it the cameras come at the tower's size
    if (j.contains("resize_imgs_with_padding") && !j.at("resize_imgs_with_padding").is_null()) {
        const auto size = j.at("resize_imgs_with_padding").get<std::vector<int64_t>>();
        XS_CHECK(size.size() == 2 && size[0] == c.vision.image && size[1] == c.vision.image, where,
                 ": resize_imgs_with_padding must be the vision tower's square, [", c.vision.image, ", ",
                 c.vision.image, "]");
    }

    lerobot::Features f = lerobot::parse_features(j, feature_order, c.max_action_dim);
    c.cameras = std::move(f.cameras);
    c.state_dim = f.state_dim;
    c.action_dim = f.action_dim;
    XS_CHECK(c.state_dim <= c.max_state_dim, where, ": the state has ", c.state_dim, " values, past max_state_dim ",
             c.max_state_dim);
    if (!j.contains("resize_imgs_with_padding") || j.at("resize_imgs_with_padding").is_null()) {
        for (const CameraSpec& cam : c.cameras) {
            XS_CHECK(cam.height == c.vision.image && cam.width == c.vision.image, where, ": camera ", cam.name,
                     " is not the vision tower's ", c.vision.image, " x ", c.vision.image,
                     " and resize_imgs_with_padding is off");
        }
    }
    XS_CHECK(c.horizon > 0 && c.steps > 0 && c.prompt_tokens > 0, where,
             ": chunk_size, num_steps and tokenizer_max_length must be positive");
    XS_CHECK(c.vision.image % (c.vision.patch * c.scale_factor) == 0, where, ": the tower's ", c.vision.image,
             " pixels are not whole tokens of ", c.vision.patch * c.scale_factor);
    return c;
}

}  // namespace xs::smolvla

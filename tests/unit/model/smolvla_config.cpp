// SmolVLA's config.json (smolvla::parse_config): lerobot/smolvla_base's as the expert's dimensions follow from it, the
// cameras in the file's order, and what it refuses by name; a camera fitted into the vision tower's square with the
// padding on the left and the top (lerobot::fit_square, vla_utils.py resize_with_pad), against π0.5's centred one.
#include <doctest/doctest.h>

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/lerobot/lerobot.h"
#include "models/smolvla/smolvla.h"
#include "util/error.h"

namespace {

using nlohmann::json;

// lerobot/smolvla_base's config.json, the fields xpu-serve reads.
json base_config() {
    return json::parse(R"({"type": "smolvla", "n_obs_steps": 1,
        "input_features": {"observation.state": {"type": "STATE", "shape": [6]},
                           "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
                           "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
                           "observation.images.camera3": {"type": "VISUAL", "shape": [3, 256, 256]}},
        "output_features": {"action": {"type": "ACTION", "shape": [6]}},
        "chunk_size": 50, "n_action_steps": 50, "max_state_dim": 32, "max_action_dim": 32,
        "resize_imgs_with_padding": [512, 512], "empty_cameras": 0, "adapt_to_pi_aloha": false,
        "use_delta_joint_actions_aloha": false, "tokenizer_max_length": 48, "num_steps": 10,
        "vlm_model_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "add_image_special_tokens": false,
        "attention_mode": "cross_attn", "prefix_length": 0, "pad_language_to": "max_length",
        "num_expert_layers": 0, "num_vlm_layers": 16, "self_attn_every_n_layers": 2,
        "expert_width_multiplier": 0.75, "min_period": 0.004, "max_period": 4.0})");
}

}  // namespace

TEST_CASE("smolvla reads lerobot/smolvla_base's config: the VLM cut to 16 layers, a 720-wide expert beside it") {
    const std::vector<std::string> order = {"observation.state", "observation.images.camera1",
                                            "observation.images.camera2", "observation.images.camera3"};
    const xs::smolvla::Config c = xs::smolvla::parse_config(base_config(), order);
    REQUIRE(c.cameras.size() == 3);
    CHECK(c.cameras[0].name == "observation.images.camera1");
    CHECK(c.cameras[2].height == 256);
    CHECK(c.state_dim == 6);
    CHECK(c.action_dim == 6);
    CHECK(c.horizon == 50);
    CHECK(c.steps == 10);
    CHECK(c.prompt_tokens == 48);
    CHECK(c.vlm.depth == 16);
    CHECK(c.vlm.width == 960);
    CHECK(c.expert.depth == 16);
    CHECK(c.expert.width == 720);
    CHECK(c.expert.mlp == 2048);  // get_intermediate_size(720)
    CHECK(c.expert.heads == 15);
    CHECK(c.expert.kv_heads == 5);
    CHECK(c.self_attn_every == 2);
    CHECK(c.vision.image == 512);
    CHECK(c.scale_factor == 4);
    CHECK(c.rope_base == 10000.0);
}

TEST_CASE("smolvla refuses what it does not run, by name") {
    const auto refused = [](const std::string& key, const json& value, const std::string& words) {
        CAPTURE(key);
        json j = base_config();
        j[key] = value;
        CHECK_THROWS_WITH_AS(xs::smolvla::parse_config(j), doctest::Contains(words), xs::Error);
    };
    refused("attention_mode", "self_attn", "attention_mode 'self_attn'");
    refused("add_image_special_tokens", true, "add_image_special_tokens");
    refused("adapt_to_pi_aloha", true, "adapt_to_pi_aloha");
    refused("num_expert_layers", 8, "num_expert_layers 8");
    refused("num_vlm_layers", 40, "num_vlm_layers 40");
    refused("vlm_model_name", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "vlm_model_name");
    refused("resize_imgs_with_padding", json::array({384, 384}), "resize_imgs_with_padding");
    refused("prefix_length", 64, "prefix_length");
    refused("n_obs_steps", 2, "n_obs_steps");
    refused("type", "pi05", "type is not smolvla");
    refused("rtc_config", json{{"enabled", true}}, "rtc_config");
    json j = base_config();
    j["resize_imgs_with_padding"] = nullptr;  // without a resize, the cameras must come at the tower's size
    CHECK_THROWS_WITH_AS(xs::smolvla::parse_config(j), doctest::Contains("is not the vision tower's 512 x 512"),
                         xs::Error);
}

TEST_CASE("a camera fitted into the network's square: SmolVLA pads left and top, π0.5 centres") {
    xs::image::Image img;  // 4 wide, 2 high: fits 4 x 4 as 4 x 2, two rows of padding
    img.width = 4;
    img.height = 2;
    for (int i = 0; i < 4 * 2 * 3; ++i)
        img.rgb.push_back(static_cast<uint8_t>(51 + i));
    const auto value = [](const std::vector<float>& sq, int y, int x, int ch) {
        return sq[static_cast<size_t>((y * 4 + x) * 3 + ch)];
    };
    const std::vector<float> top_left = xs::lerobot::fit_square(img, 4, xs::lerobot::Padding::TopLeft);
    const std::vector<float> centred = xs::lerobot::fit_square(img, 4, xs::lerobot::Padding::Centered);
    CHECK(value(top_left, 0, 0, 0) == 0.0f);
    CHECK(value(top_left, 1, 3, 2) == 0.0f);
    CHECK(value(top_left, 2, 0, 0) == 51.0f / 255.0f);  // the image's first pixel, two rows down
    CHECK(value(top_left, 3, 3, 2) == 74.0f / 255.0f);
    CHECK(value(centred, 0, 0, 0) == 0.0f);
    CHECK(value(centred, 1, 0, 0) == 51.0f / 255.0f);  // one row down
    CHECK(value(centred, 3, 3, 2) == 0.0f);
    img.width = img.height = 4;  // already the square's size: as it is, u8 / 255
    img.rgb.resize(4 * 4 * 3, 200);
    CHECK(xs::lerobot::fit_square(img, 4, xs::lerobot::Padding::TopLeft)[47] == 200.0f / 255.0f);
}

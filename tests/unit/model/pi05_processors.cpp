// pi0.5's LeRobot processors: normalization of the state and the actions in each mode, what a checkpoint's processor
// files turn into, and the steps refused by name.
#include <doctest/doctest.h>

#include <cstring>
#include <fstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "io/safetensors.h"
#include "io/safetensors_writer.h"
#include "models/pi05/pi05.h"
#include "tiny_checkpoints.h"
#include "util/error.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using xs::lerobot::Normalizer;
using xs::lerobot::NormMode;

// One f32 statistics file: "<key>.<stat>" -> values.
void write_stats(const fs::path& path, const std::vector<std::pair<std::string, std::vector<float>>>& stats) {
    std::vector<xs::OutUnit> units;
    for (const auto& [name, values] : stats) {
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{name, xs::DType::F32, {static_cast<int64_t>(values.size())}}};
        u.write = [&values](std::ostream& out) {
            out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * 4));
        };
        units.push_back(std::move(u));
    }
    xs::write_safetensors(path, units);
}

json normalizer_step(const std::string& name, const json& features, const json& norm_map, const std::string& file) {
    json step = {{"registry_name", name}, {"config", {{"eps", 1e-8}, {"features", features}, {"norm_map", norm_map}}}};
    if (!file.empty()) step["state_file"] = file;
    return step;
}

// A LIBERO-like checkpoint's processors: state 2 values, action 2 values.
struct Processors {
    xs::test::TempDir dir{"xs_pi05_processors"};
    json pre, post;
    Processors() { reset(); }
    // Back to the files above (a test case changes them one refusal at a time).
    void reset() {
        fs::create_directories(dir.path);
        const json features = {{"observation.images.image", {{"type", "VISUAL"}, {"shape", {3, 256, 256}}}},
                               {"observation.state", {{"type", "STATE"}, {"shape", {2}}}},
                               {"action", {{"type", "ACTION"}, {"shape", {2}}}}};
        const json norm_map = {{"VISUAL", "IDENTITY"}, {"STATE", "MEAN_STD"}, {"ACTION", "QUANTILES"}};
        pre = {{"steps",
                {{{"registry_name", "rename_observations_processor"}, {"config", {{"rename_map", json::object()}}}},
                 {{"registry_name", "to_batch_processor"}, {"config", json::object()}},
                 normalizer_step("normalizer_processor", features, norm_map, "pre_stats.safetensors"),
                 {{"registry_name", "pi05_prepare_state_tokenizer_processor_step"}, {"config", json::object()}},
                 {{"registry_name", "tokenizer_processor"}, {"config", {{"max_length", 200}}}},
                 {{"registry_name", "device_processor"}, {"config", {{"device", "cuda"}}}}}}};
        post = {{"steps",
                 {normalizer_step("unnormalizer_processor", {{"action", features["action"]}}, norm_map,
                                  "post_stats.safetensors"),
                  {{"registry_name", "device_processor"}, {"config", json::object()}}}}};
        const std::vector<std::pair<std::string, std::vector<float>>> stats = {
            {"observation.state.mean", {1.0f, -2.0f}},
            {"observation.state.std", {0.5f, 4.0f}},
            {"action.q01", {-1.0f, 0.0f}},
            {"action.q99", {3.0f, 0.0f}},
            {"action.mean", {9.0f, 9.0f}},
            {"action.std", {9.0f, 9.0f}}};
        write_stats(dir.path / "pre_stats.safetensors", stats);
        write_stats(dir.path / "post_stats.safetensors", stats);
    }
    xs::pi05::Config read() const {
        std::ofstream(dir.path / "policy_preprocessor.json") << pre.dump();
        std::ofstream(dir.path / "policy_postprocessor.json") << post.dump();
        xs::pi05::Config c;
        c.state_dim = 2;
        c.action_dim = 2;
        xs::pi05::read_processors(dir.path, c);
        return c;
    }
};

}  // namespace

TEST_CASE("LeRobot normalizers compute LeRobot's float32 formulas and invert them") {
    Normalizer mean_std{NormMode::MeanStd, {1.0f, -2.0f}, {0.5f, 4.0f}};
    const std::vector<float> state = {2.0f, 6.0f};
    CHECK(mean_std.normalize(state) ==
          std::vector<float>{(2.0f - 1.0f) / (0.5f + 1e-8f), (6.0f + 2.0f) / (4.0f + 1e-8f)});
    std::vector<float> back = {2.0f, 2.0f};
    mean_std.unnormalize(back);
    CHECK(back == std::vector<float>{2.0f * 0.5f + 1.0f, 2.0f * 4.0f - 2.0f});

    for (const NormMode mode : {NormMode::MinMax, NormMode::Quantiles, NormMode::Quantile10}) {
        CAPTURE(static_cast<int>(mode));
        Normalizer n{mode, {-1.0f, 5.0f}, {3.0f, 5.0f}};  // the second range is empty: eps stands in for it
        const std::vector<float> x = {1.0f, 5.0f};
        const std::vector<float> y = n.normalize(x);
        CHECK(y[0] == 2.0f * (1.0f + 1.0f) / 4.0f - 1.0f);
        CHECK(y[1] == -1.0f);
        std::vector<float> z = {0.0f, 1.0f};
        n.unnormalize(z);
        CHECK(z[0] == 1.0f);
        CHECK(z[1] == doctest::Approx(5.0f));
    }
    Normalizer identity;
    CHECK(identity.normalize(state) == state);
}

TEST_CASE("pi05 reads its processors: the state's and the actions' normalization") {
    Processors p;
    const xs::pi05::Config c = p.read();
    CHECK(c.state_norm.mode == NormMode::MeanStd);
    CHECK(c.state_norm.low == std::vector<float>{1.0f, -2.0f});
    CHECK(c.state_norm.high == std::vector<float>{0.5f, 4.0f});
    CHECK(c.action_norm.mode == NormMode::Quantiles);  // the postprocessor's mode, its q01 and q99
    CHECK(c.action_norm.low == std::vector<float>{-1.0f, 0.0f});
    CHECK(c.action_norm.high == std::vector<float>{3.0f, 0.0f});

    SUBCASE("no statistics file: the values as they come") {
        p.pre["steps"][2].erase("state_file");
        p.post["steps"][0].erase("state_file");
        const xs::pi05::Config none = p.read();
        CHECK(none.state_norm.mode == NormMode::Identity);
        CHECK(none.action_norm.mode == NormMode::Identity);
    }
    SUBCASE("a checkpoint without processors") {
        xs::test::TempDir empty("xs_pi05_no_processors");
        fs::create_directories(empty.path);
        xs::pi05::Config none;
        xs::pi05::read_processors(empty.path, none);
        CHECK(none.state_norm.mode == NormMode::Identity);
    }
}

TEST_CASE("pi05 refuses processor steps it does not run, by name") {
    Processors p;
    const auto refused = [&](const std::string& what) {
        CHECK_THROWS_WITH_AS(p.read(), doctest::Contains(what), xs::Error);
        p.reset();
    };
    p.pre["steps"][0]["config"]["rename_map"] = {{"a", "b"}};
    refused("rename_map");
    p.pre["steps"][2]["config"]["norm_map"]["VISUAL"] = "MEAN_STD";
    write_stats(p.dir.path / "pre_stats.safetensors",
                {{"observation.images.image.mean", {0.5f, 0.5f, 0.5f}}, {"observation.images.image.std", {1, 1, 1}}});
    refused("normalizing camera images (observation.images.image)");
    p.pre["steps"][2]["config"]["norm_map"]["STATE"] = "ZSCORE";
    refused("normalization mode 'ZSCORE'");
    p.pre["steps"][4]["config"]["max_length"] = 48;
    refused("max_length 48");
    p.pre["steps"].push_back({{"registry_name", "image_crop_processor"}, {"config", json::object()}});
    refused("processor step 'image_crop_processor'");
    p.post["steps"].push_back({{"registry_name", "absolute_actions_processor"}, {"config", {{"enabled", true}}}});
    refused("absolute_actions_processor");
    write_stats(p.dir.path / "pre_stats.safetensors",
                {{"observation.state.mean", {1.0f, 2.0f, 3.0f}}, {"observation.state.std", {1.0f, 2.0f, 3.0f}}});
    refused("'observation.state.mean' is f32 [3]; want 2 f32 values");
    write_stats(p.dir.path / "pre_stats.safetensors", {{"observation.state.mean", {1.0f, 2.0f}}});
    refused("the statistics have no 'observation.state.std'");
}

TEST_CASE("a policy's processor state files are side files, not weights") {
    CHECK(xs::is_processor_state_file("ckpt/policy_preprocessor_step_2_normalizer_processor.safetensors"));
    CHECK(xs::is_processor_state_file("policy_postprocessor_step_0_unnormalizer_processor.safetensors"));
    CHECK_FALSE(xs::is_processor_state_file("model.safetensors"));
    CHECK_FALSE(xs::is_processor_state_file("policy_preprocessor.json"));
}

TEST_CASE("pi05 reads the cameras in config.json's order") {
    const json config = json::parse(R"({"type": "pi05", "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m", "chunk_size": 50, "max_action_dim": 32, "num_inference_steps": 10,
        "min_period": 0.004, "max_period": 4.0, "tokenizer_max_length": 200, "image_resolution": [224, 224],
        "input_features": {"observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
                           "observation.state": {"type": "STATE", "shape": [8]},
                           "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 224, 224]}},
        "output_features": {"action": {"type": "ACTION", "shape": [7]}}})");
    const std::vector<std::string> order = {"observation.images.image", "observation.state",
                                            "observation.images.empty_camera_0"};
    const xs::pi05::Config c = xs::pi05::parse_config(config, order);
    REQUIRE(c.cameras.size() == 2);
    CHECK(c.cameras[0].name == "observation.images.image");
    CHECK(c.cameras[0].width == 256);
    CHECK(c.cameras[1].name == "observation.images.empty_camera_0");
    CHECK(xs::pi05::parse_config(config).cameras[0].name == "observation.images.empty_camera_0");  // sorted keys
    CHECK(c.state_dim == 8);
    CHECK(c.action_dim == 7);
}

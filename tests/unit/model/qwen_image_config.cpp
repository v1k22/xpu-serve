// Qwen-Image 2.1's configs and flow schedule: the release's settings read, every variant the model code does not
// implement refused by name, the scheduler's sigmas as diffusers' FlowMatchEulerDiscreteScheduler.set_timesteps
// computes them (dynamic exponential shift, stretched to the terminal shift), and the pipeline's prompt template.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "models/qwen_image/qwen_image.h"
#include "util/error.h"

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

// The release's configs, trimmed to what the parser reads.
Json model_index() {
    return Json::parse(R"({"_class_name": "QwenImage21Pipeline", "_diffusers_version": "0.37.0.dev0",
        "processor": ["transformers", "Qwen3VLProcessor"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
        "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKLQwenImage21"]})");
}
Json text_encoder() {
    return Json::parse(R"({"model_type": "qwen3_vl", "text_config": {"attention_bias": false, "head_dim": 128,
        "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 12288, "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text", "num_attention_heads": 32, "num_hidden_layers": 36, "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06, "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20],
        "rope_type": "default"}, "rope_theta": 5000000, "vocab_size": 151936}})");
}
Json transformer() {
    return Json::parse(R"({"_class_name": "QwenImage21Transformer2DModel", "attention_head_dim": 128,
        "axes_dims_rope": [16, 56, 56], "context_in_dim": 4096, "in_channels": 64, "num_attention_heads": 32,
        "num_layers": 32, "out_channels": 64, "patch_size": 1, "mlp_ratio": 3, "eps": 1e-06,
        "causal_condition": true})");
}
Json vae() {
    Json v = Json::parse(R"({"_class_name": "AutoencoderKLQwenImage21", "attn_scales": [], "base_dim": 96,
        "decoder_base_dim": 144, "dim_mult": [1, 2, 4, 8, 8], "dropout": 0.0, "in_channels": 4, "is_residual": true,
        "num_res_blocks": 2, "out_channels": 4, "patch_size": null, "scale_factor_spatial": 16,
        "scale_factor_temporal": 8, "temperal_downsample": [false, true, true, true], "z_dim": 64})");
    v["latents_mean"] = std::vector<double>(64, 0.5);
    v["latents_std"] = std::vector<double>(64, 3.0);
    return v;
}
Json scheduler() {
    return Json::parse(R"({"_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256,
        "base_shift": 0.5, "invert_sigmas": false, "max_image_seq_len": 8192, "max_shift": 0.9,
        "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": 0.02, "stochastic_sampling": false,
        "time_shift_type": "exponential", "use_beta_sigmas": false, "use_dynamic_shifting": true,
        "use_exponential_sigmas": false, "use_karras_sigmas": false})");
}

struct Pipeline {
    Json index = model_index(), te = text_encoder(), dit = transformer(), ae = vae(), sch = scheduler();
};

void write(const fs::path& p, const Json& j) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << j.dump();
}

xs::qwen_image::Config parse(const Pipeline& p) {
    const fs::path dir = fs::temp_directory_path() / "xs_qwen_image_config";
    fs::remove_all(dir);
    write(dir / "model_index.json", p.index);
    write(dir / "text_encoder" / "config.json", p.te);
    write(dir / "transformer" / "config.json", p.dit);
    write(dir / "vae" / "config.json", p.ae);
    write(dir / "scheduler" / "scheduler_config.json", p.sch);
    return xs::qwen_image::parse_config(dir);
}

void refused(const Pipeline& p, const std::string& words) {
    CAPTURE(words);
    CHECK_THROWS_WITH_AS(parse(p), doctest::Contains(words), xs::Error);
}

}  // namespace

TEST_CASE("qwen-image 2.1: the release's configs") {
    const xs::qwen_image::Config c = parse(Pipeline{});
    CHECK(c.text.hidden_size == 4096);
    CHECK(c.text.num_layers == 36);
    CHECK(c.dit.layers == 32);
    CHECK(c.dit.hidden() == 4096);
    CHECK(c.dit.axes_dims == std::array<int64_t, 3>{16, 56, 56});
    CHECK(c.vae.scale == 16);
    CHECK(c.vae.temporal_upsample == std::vector<bool>{true, true, true, false});
    // the decoder's up blocks: 1152 -> 1152 -> 1152 -> 576 -> 288 -> 144
    const std::vector<int64_t> in{1152, 1152, 1152, 576, 288}, out{1152, 1152, 576, 288, 144};
    for (size_t i = 0; i < 5; ++i) {
        CHECK(c.vae.up_in(i) == in[i]);
        CHECK(c.vae.up_out(i) == out[i]);
    }
    CHECK(c.scheduler.dynamic_shifting);
    CHECK(c.scheduler.max_seq_len == 8192);
}

TEST_CASE("qwen-image 2.1: variants the model code does not implement are refused by name") {
    Pipeline p;
    p.index["_class_name"] = "QwenImagePipeline";
    refused(p, "QwenImagePipeline");
    p = Pipeline{};
    p.index["vae"][1] = "AutoencoderKLWan";
    refused(p, "the vae is AutoencoderKLWan");
    p = Pipeline{};
    p.index["lora"] = 1;
    refused(p, "'lora' is not supported");
    p = Pipeline{};
    p.dit["causal_condition"] = false;
    refused(p, "causal_condition");
    p = Pipeline{};
    p.dit["patch_size"] = 2;
    refused(p, "patch_size");
    p = Pipeline{};
    p.dit["guidance_embeds"] = true;
    refused(p, "'guidance_embeds' is not supported");
    p = Pipeline{};
    p.dit["axes_dims_rope"] = {16, 56, 48};
    refused(p, "axes_dims_rope");
    p = Pipeline{};
    p.ae["attn_scales"] = {1.0};
    refused(p, "attn_scales");
    p = Pipeline{};
    p.ae["is_residual"] = false;
    refused(p, "is_residual");
    p = Pipeline{};
    p.ae["scale_factor_spatial"] = 8;
    refused(p, "scale_factor_spatial");
    p = Pipeline{};
    p.sch["use_karras_sigmas"] = true;
    refused(p, "use_karras_sigmas");
    p = Pipeline{};
    p.sch["time_shift_type"] = "cosine";
    refused(p, "cosine");
    p = Pipeline{};
    p.te["model_type"] = "qwen2_5_vl";
    refused(p, "qwen2_5_vl");
    p = Pipeline{};
    p.dit["context_in_dim"] = 3584;
    refused(p, "context_in_dim");
}

TEST_CASE("qwen-image 2.1: the flow schedule is diffusers' set_timesteps") {
    const xs::qwen_image::Config c = parse(Pipeline{});
    // diffusers 0.42 FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=np.linspace(1, 1/n, n), mu=calculate_shift(
    // tokens, 256, 8192, 0.5, 0.9)).sigmas
    const std::vector<std::pair<std::pair<int64_t, int>, std::vector<float>>> cases = {
        {{16, 4}, {1.0f, 0.7431312799453735f, 0.42481333017349243f, 0.019999980926513672f, 0.0f}},
        {{384, 3}, {1.0f, 0.5848132371902466f, 0.019999921321868896f, 0.0f}},
        {{4096, 2}, {1.0f, 0.019999980926513672f, 0.0f}},
        {{4096, 40},
         {1.0f,
          0.9869637489318848f,
          0.97359299659729f,
          0.9598749279975891f,
          0.9457955360412598f,
          0.9313406348228455f,
          0.9164948463439941f,
          0.9012421369552612f,
          0.8855656385421753f,
          0.8694472312927246f,
          0.8528681993484497f,
          0.8358084559440613f,
          0.8182465434074402f,
          0.8001601696014404f,
          0.7815254926681519f,
          0.7623172402381897f,
          0.7425084114074707f,
          0.7220702171325684f,
          0.7009725570678711f,
          0.679182767868042f,
          0.6566662788391113f,
          0.6333861351013184f,
          0.6093027591705322f,
          0.5843738913536072f,
          0.5585541129112244f,
          0.5317949056625366f,
          0.5040440559387207f,
          0.4752454161643982f,
          0.4453383684158325f,
          0.41425788402557373f,
          0.3819332718849182f,
          0.3482884168624878f,
          0.31324076652526855f,
          0.2767007350921631f,
          0.2385709285736084f,
          0.19874519109725952f,
          0.1571078896522522f,
          0.11353254318237305f,
          0.06788057088851929f,
          0.019999980926513672f,
          0.0f}},
        {{16384, 20},
         {1.0f,
          0.9836402535438538f,
          0.965990424156189f,
          0.9468915462493896f,
          0.9261575937271118f,
          0.903569221496582f,
          0.8788658380508423f,
          0.8517360687255859f,
          0.821803629398346f,
          0.7886109352111816f,
          0.7515943646430969f,
          0.7100529670715332f,
          0.6631029844284058f,
          0.6096144914627075f,
          0.5481195449829102f,
          0.47667473554611206f,
          0.39265304803848267f,
          0.29241281747817993f,
          0.17075645923614502f,
          0.019999980926513672f,
          0.0f}},
    };
    for (const auto& [shape, expected] : cases) {
        CAPTURE(shape.first);
        CAPTURE(shape.second);
        const std::vector<float> got = xs::qwen_image::flow_sigmas(c.scheduler, shape.first, shape.second);
        REQUIRE(got.size() == expected.size());
        for (size_t i = 0; i < got.size(); ++i)
            CHECK(got[i] == doctest::Approx(expected[i]).epsilon(2e-7));
    }
    // planted: the shift of another image size
    CHECK(xs::qwen_image::flow_sigmas(c.scheduler, 16384, 40)[1] != doctest::Approx(0.9869637489318848f).epsilon(1e-5));
    // a stretch to the terminal shift needs a step to stretch: a single one divides by zero in diffusers
    CHECK_THROWS_WITH_AS(xs::qwen_image::flow_sigmas(c.scheduler, 4096, 1), doctest::Contains("2 steps"), xs::Error);
}

TEST_CASE("qwen-image 2.1: the pipeline's prompt template") {
    CHECK(xs::qwen_image::prompt_template("a cat") ==
          "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\na cat"
          "<|im_end|>\n<|im_start|>assistant\n");
    CHECK(xs::qwen_image::prompt_template("").find("user\n <|im_end|>") != std::string::npos);  // " " for empty
    CHECK(xs::qwen_image::prompt_template("x").rfind(xs::qwen_image::system_turn(), 0) == 0);
}

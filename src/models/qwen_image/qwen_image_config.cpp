#include <cmath>
#include <set>

#include "models/config_util.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"

namespace xs::qwen_image {
namespace {

namespace fs = std::filesystem;

// Every key of a config the model code does not read is refused: one that changes the math must never be ignored.
void known_keys(const nlohmann::json& j, const std::set<std::string>& keys, const std::string& where) {
    for (const auto& [key, value] : j.items()) {
        if (key.empty() || key[0] == '_' || keys.count(key) != 0) continue;
        fail(where, ": '", key, "' is not supported");
    }
}

std::string component_class(const nlohmann::json& index, const char* component) {
    const std::string where = "model_index.json";
    XS_CHECK(index.contains(component) && index.at(component).is_array() && index.at(component).size() == 2, where,
             ": no ", component, " component");
    const auto& c = index.at(component);
    XS_CHECK(c[1].is_string(), where, ": ", component, " has no class");
    return c[1].get<std::string>();
}

void expect_class(const nlohmann::json& index, const char* component, const std::string& expected) {
    const std::string got = component_class(index, component);
    if (got != expected) {
        fail("model_index.json: the ", component, " is ", got, "; Qwen-Image 2.1 reads ", expected);
    }
}

std::vector<float> float_list(const nlohmann::json& j, const char* key, const std::string& where) {
    XS_CHECK(j.contains(key) && j.at(key).is_array(), where, ": ", key, " must be a list of numbers");
    std::vector<float> out;
    for (const auto& v : j.at(key)) {
        XS_CHECK(v.is_number(), where, ": ", key, " must be a list of numbers");
        out.push_back(v.get<float>());
    }
    return out;
}

DitConfig parse_dit(const nlohmann::json& j) {
    const std::string where = "transformer/config.json";
    const std::string cls = cfg::get_string(j, "_class_name", where);
    if (cls != "QwenImage21Transformer2DModel") fail(where, ": ", cls, " is not Qwen-Image 2.1's transformer");
    known_keys(j,
               {"attention_head_dim", "axes_dims_rope", "causal_condition", "context_in_dim", "eps", "in_channels",
                "mlp_ratio", "num_attention_heads", "num_layers", "out_channels", "patch_size"},
               where);
    DitConfig c;
    if (cfg::get_int_or(j, "patch_size", 1, where) != 1) fail(where, ": patch_size other than 1 is not supported");
    c.in_channels = cfg::get_int(j, "in_channels", where);
    if (cfg::get_int_or(j, "out_channels", c.in_channels, where) != c.in_channels) {
        fail(where, ": out_channels other than in_channels is not supported");
    }
    // Text rows modulated from t = 0 are what makes their keys the same every step (the prefix program).
    if (!cfg::get_bool_or(j, "causal_condition", true, where)) fail(where, ": causal_condition false is not supported");
    c.layers = cfg::get_int(j, "num_layers", where);
    c.heads = cfg::get_int(j, "num_attention_heads", where);
    c.head_dim = cfg::get_int(j, "attention_head_dim", where);
    c.context_dim = cfg::get_int(j, "context_in_dim", where);
    c.mlp_ratio = cfg::get_int_or(j, "mlp_ratio", 3, where);
    c.eps = j.contains("eps") ? cfg::get_float(j, "eps", where) : 1e-6;
    const std::vector<int32_t> axes = cfg::get_int_list(j, "axes_dims_rope", where);
    XS_CHECK(axes.size() == 3 && axes[0] % 2 == 0 && axes[1] % 2 == 0 && axes[2] % 2 == 0 &&
                 axes[0] + axes[1] + axes[2] == c.head_dim,
             where, ": axes_dims_rope must be three even widths that add up to attention_head_dim ", c.head_dim);
    for (size_t a = 0; a < 3; ++a)
        c.axes_dims[a] = axes[a];
    XS_CHECK(c.layers > 0 && c.heads > 0 && c.head_dim > 0 && c.in_channels > 0 && c.context_dim > 0 && c.mlp_ratio > 0,
             where, ": sizes must be positive");
    return c;
}

VaeConfig parse_vae(const nlohmann::json& j) {
    const std::string where = "vae/config.json";
    const std::string cls = cfg::get_string(j, "_class_name", where);
    if (cls != "AutoencoderKLQwenImage21") fail(where, ": ", cls, " is not Qwen-Image 2.1's autoencoder");
    known_keys(j,
               {"attn_scales", "base_dim", "decoder_base_dim", "dim_mult", "dropout", "in_channels", "is_residual",
                "latents_mean", "latents_std", "num_res_blocks", "out_channels", "patch_size", "scale_factor_spatial",
                "scale_factor_temporal", "temperal_downsample", "z_dim"},
               where);
    VaeConfig c;
    if (!cfg::get_bool_or(j, "is_residual", true, where)) fail(where, ": is_residual false is not supported");
    if (j.contains("patch_size") && !j.at("patch_size").is_null()) fail(where, ": patch_size is not supported");
    if (j.contains("attn_scales") && !j.at("attn_scales").empty()) fail(where, ": attn_scales are not supported");
    c.z_dim = cfg::get_int(j, "z_dim", where);
    const int64_t base = cfg::get_int(j, "base_dim", where);
    c.base_dim = j.contains("decoder_base_dim") && !j.at("decoder_base_dim").is_null()
                     ? cfg::get_int(j, "decoder_base_dim", where)
                     : base;
    for (const int32_t m : cfg::get_int_list(j, "dim_mult", where))
        c.dim_mult.push_back(m);
    c.res_blocks = cfg::get_int(j, "num_res_blocks", where);
    c.out_channels = cfg::get_int_or(j, "out_channels", 3, where);
    XS_CHECK(c.dim_mult.size() >= 2 && c.res_blocks >= 1 && c.base_dim > 0 && c.z_dim > 0 &&
                 (c.out_channels == 3 || c.out_channels == 4),
             where, ": dim_mult of at least two levels, num_res_blocks, base dims and 3 or 4 out_channels");
    XS_CHECK(j.contains("temperal_downsample") && j.at("temperal_downsample").is_array() &&
                 j.at("temperal_downsample").size() == c.dim_mult.size() - 1,
             where, ": temperal_downsample needs one flag per level but the last");
    std::vector<bool> down;
    for (const auto& v : j.at("temperal_downsample")) {
        XS_CHECK(v.is_boolean(), where, ": temperal_downsample must be booleans");
        down.push_back(v.get<bool>());
    }
    c.temporal_upsample.assign(down.rbegin(), down.rend());
    c.scale = int64_t{1} << (c.dim_mult.size() - 1);
    if (cfg::get_int_or(j, "scale_factor_spatial", c.scale, where) != c.scale) {
        fail(where, ": scale_factor_spatial does not match dim_mult's ", c.dim_mult.size() - 1, " upsamplings");
    }
    c.latents_mean = float_list(j, "latents_mean", where);
    c.latents_std = float_list(j, "latents_std", where);
    XS_CHECK(
        static_cast<int64_t>(c.latents_mean.size()) == c.z_dim && static_cast<int64_t>(c.latents_std.size()) == c.z_dim,
        where, ": latents_mean and latents_std need ", c.z_dim, " values each");
    // The DupUp shortcut spreads each input channel over a whole number of output rows.
    for (size_t i = 0; i + 1 < c.levels(); ++i) {
        const int64_t factor = (c.temporal_upsample[i] ? 2 : 1) * 4;
        XS_CHECK(c.up_out(i) * factor % c.up_in(i) == 0, where, ": up block ", i, " cannot shuffle ", c.up_in(i),
                 " channels into ", c.up_out(i));
    }
    return c;
}

SchedulerConfig parse_scheduler(const nlohmann::json& j) {
    const std::string where = "scheduler/scheduler_config.json";
    const std::string cls = cfg::get_string(j, "_class_name", where);
    if (cls != "FlowMatchEulerDiscreteScheduler") fail(where, ": ", cls, " is not supported");
    known_keys(j,
               {"base_image_seq_len", "base_shift", "invert_sigmas", "max_image_seq_len", "max_shift",
                "num_train_timesteps", "shift", "shift_terminal", "stochastic_sampling", "time_shift_type",
                "use_beta_sigmas", "use_dynamic_shifting", "use_exponential_sigmas", "use_karras_sigmas"},
               where);
    for (const char* key :
         {"invert_sigmas", "stochastic_sampling", "use_beta_sigmas", "use_exponential_sigmas", "use_karras_sigmas"}) {
        if (cfg::get_bool_or(j, key, false, where)) fail(where, ": ", key, " is not supported");
    }
    SchedulerConfig s;
    s.dynamic_shifting = cfg::get_bool_or(j, "use_dynamic_shifting", false, where);
    s.shift = j.contains("shift") ? cfg::get_float(j, "shift", where) : 1.0;
    s.base_shift = j.contains("base_shift") ? cfg::get_float(j, "base_shift", where) : 0.5;
    s.max_shift = j.contains("max_shift") ? cfg::get_float(j, "max_shift", where) : 1.15;
    s.base_seq_len = cfg::get_int_or(j, "base_image_seq_len", 256, where);
    s.max_seq_len = cfg::get_int_or(j, "max_image_seq_len", 4096, where);
    s.shift_terminal = j.contains("shift_terminal") && !j.at("shift_terminal").is_null()
                           ? cfg::get_float(j, "shift_terminal", where)
                           : 0.0;
    s.train_timesteps = cfg::get_int_or(j, "num_train_timesteps", 1000, where);
    const std::string type =
        j.contains("time_shift_type") ? cfg::get_string(j, "time_shift_type", where) : "exponential";
    if (type != "exponential" && type != "linear") fail(where, ": time_shift_type '", type, "' is not supported");
    s.exponential = type == "exponential";
    XS_CHECK(s.max_seq_len > s.base_seq_len && s.shift_terminal < 1.0, where,
             ": max_image_seq_len must exceed "
             "base_image_seq_len and shift_terminal be below 1");
    return s;
}

}  // namespace

Config parse_config(const fs::path& dir) {
    const nlohmann::json index = cfg::read_json(dir / "model_index.json");
    const std::string cls = cfg::get_string(index, "_class_name", "model_index.json");
    if (cls != "QwenImage21Pipeline") fail("model_index.json: the pipeline ", cls, " is not supported");
    known_keys(index, {"processor", "sample_sigmas", "scheduler", "text_encoder", "transformer", "vae"},
               "model_index.json");
    expect_class(index, "processor", "Qwen3VLProcessor");
    expect_class(index, "scheduler", "FlowMatchEulerDiscreteScheduler");
    expect_class(index, "text_encoder", "Qwen3VLForConditionalGeneration");
    expect_class(index, "transformer", "QwenImage21Transformer2DModel");
    expect_class(index, "vae", "AutoencoderKLQwenImage21");

    Config c;
    const nlohmann::json te = cfg::read_json(dir / "text_encoder" / "config.json");
    const std::string te_type = cfg::get_string(te, "model_type", "text_encoder/config.json");
    if (te_type != "qwen3_vl") fail("text_encoder/config.json: model_type '", te_type, "' is not qwen3_vl");
    XS_CHECK(te.contains("text_config") && te.at("text_config").is_object(),
             "text_encoder/config.json: no text_config");
    c.text = qwen3::parse_config(te.at("text_config"), "text_encoder/config.json text_config");
    c.dit = parse_dit(cfg::read_json(dir / "transformer" / "config.json"));
    c.vae = parse_vae(cfg::read_json(dir / "vae" / "config.json"));
    c.scheduler = parse_scheduler(cfg::read_json(dir / "scheduler" / "scheduler_config.json"));
    if (index.contains("sample_sigmas") && !index.at("sample_sigmas").is_null()) {
        c.scheduler.sample_sigmas = float_list(index, "sample_sigmas", "model_index.json");
        XS_CHECK(!c.scheduler.sample_sigmas.empty(), "model_index.json: sample_sigmas is empty");
    }
    XS_CHECK(c.dit.context_dim == c.text.hidden_size, "transformer/config.json: context_in_dim ", c.dit.context_dim,
             " differs from the text encoder's hidden_size ", c.text.hidden_size);
    XS_CHECK(c.dit.in_channels == c.vae.z_dim, "transformer/config.json: in_channels ", c.dit.in_channels,
             " differs from the VAE's z_dim ", c.vae.z_dim);
    return c;
}

std::vector<float> flow_sigmas(const SchedulerConfig& s, int64_t image_tokens, int steps) {
    XS_CHECK(steps >= 1, "qwen_image: a schedule of ", steps, " steps");
    std::vector<float> sig;
    if (!s.sample_sigmas.empty()) {
        XS_CHECK(static_cast<int>(s.sample_sigmas.size()) == steps, "qwen_image: this pipeline samples ",
                 s.sample_sigmas.size(), " fixed steps, not ", steps);
        sig = s.sample_sigmas;
    } else {
        // np.linspace(1.0, 1 / steps, steps) in float64, then float32 (set_timesteps).
        const double end = 1.0 / steps;
        for (int i = 0; i < steps; ++i) {
            const double v = steps == 1 ? 1.0 : 1.0 + (end - 1.0) * static_cast<double>(i) / (steps - 1);
            sig.push_back(static_cast<float>(v));
        }
    }
    if (s.dynamic_shifting) {
        // calculate_shift in float64; time_shift in float32 (numpy's weak python scalars).
        const double m = (s.max_shift - s.base_shift) / static_cast<double>(s.max_seq_len - s.base_seq_len);
        const double b = s.base_shift - m * static_cast<double>(s.base_seq_len);
        const double mu = static_cast<double>(image_tokens) * m + b;
        const auto e = static_cast<float>(s.exponential ? std::exp(mu) : mu);
        for (float& t : sig)
            t = e / (e + (1.0f / t - 1.0f));
    } else {
        const auto shift = static_cast<float>(s.shift);
        for (float& t : sig)
            t = shift * t / (1.0f + (shift - 1.0f) * t);
    }
    if (s.shift_terminal > 0) {
        XS_CHECK(sig.back() < 1.0f, "qwen_image: a schedule stretched to its terminal shift needs at least 2 steps");
        const float scale = (1.0f - sig.back()) / static_cast<float>(1.0 - s.shift_terminal);
        for (float& t : sig)
            t = 1.0f - (1.0f - t) / scale;
    }
    sig.push_back(0.0f);
    return sig;
}

std::string system_turn() {
    return "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
}

std::string prompt_template(std::string_view prompt) {
    // An empty prompt leaves the encoder nothing to read (Qwen has no BOS): the pipeline reads " " instead.
    return system_turn() + "<|im_start|>user\n" + std::string(prompt.empty() ? " " : prompt) +
           "<|im_end|>\n<|im_start|>assistant\n";
}

}  // namespace xs::qwen_image

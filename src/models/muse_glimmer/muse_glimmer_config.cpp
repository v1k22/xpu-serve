#include "models/muse_glimmer/muse_glimmer.h"

#include <string>

#include "models/config_util.h"
#include "util/error.h"

namespace xs::muse_glimmer {

Config parse_config(const nlohmann::json& root) {
    const std::string root_type = cfg::get_string(root, "model_type", "config.json");
    const bool wrapped = root_type == "muse_glimmer";
    XS_CHECK(wrapped || root_type == "muse_glimmer_text", "muse_glimmer: unsupported model_type '", root_type, "'");

    const nlohmann::json& j = wrapped ? root.at("text_config") : root;
    const char* where = wrapped ? "config.json text_config" : "config.json";
    if (wrapped) {
        XS_CHECK(root.contains("text_config") && root.at("text_config").is_object(),
                 "muse_glimmer: config.json has no text_config object");
    }

    Config c;
    c.vocab_size = cfg::get_int(j, "vocab_size", where);
    c.hidden_size = cfg::get_int(j, "hidden_size", where);
    c.intermediate_size = cfg::get_int(j, "intermediate_size", where);
    c.num_layers = cfg::get_int(j, "num_hidden_layers", where);
    c.num_heads = cfg::get_int(j, "num_attention_heads", where);
    c.num_kv_heads = cfg::get_int(j, "num_key_value_heads", where);
    c.head_dim = cfg::get_int_or(j, "head_dim", c.hidden_size / c.num_heads, where);
    c.max_position = cfg::get_int(j, "max_position_embeddings", where);
    c.sliding_window = cfg::get_int_or(j, "sliding_window", 0, where);

    const auto float_or = [&](const nlohmann::json& obj, const char* key, double fallback) {
        return obj.contains(key) && !obj.at(key).is_null() ? cfg::get_float(obj, key, where) : fallback;
    };

    c.rms_norm_eps = float_or(j, "rms_norm_eps", 1e-5);
    c.post_norm_eps = float_or(j, "post_norm_eps", 1e-8);
    c.qk_scale_factor = float_or(j, "qk_scale_factor", 1.0);
    c.output_multiplier = float_or(j, "output_multiplier", 1.0);
    if (j.contains("final_logit_softcapping") && !j.at("final_logit_softcapping").is_null()) {
        c.final_logit_softcapping = cfg::get_float(j, "final_logit_softcapping", where);
    }

    if (j.contains("rope_parameters") && j.at("rope_parameters").is_object()) {
        const nlohmann::json& r = j.at("rope_parameters");
        const std::string rope_type = r.value("rope_type", std::string("default"));
        XS_CHECK(rope_type == "default", "muse_glimmer: rope_type '", rope_type, "' is not supported");
        c.rope_theta = float_or(r, "rope_theta", 500000.0);
    } else {
        c.rope_theta = float_or(j, "rope_theta", 500000.0);
    }

    XS_CHECK(!cfg::get_bool_or(j, "attention_bias", false, where), "muse_glimmer: attention_bias is not supported");
    const std::string act =
        j.contains("hidden_activation") && !j.at("hidden_activation").is_null()
            ? cfg::get_string(j, "hidden_activation", where)
            : (j.contains("hidden_act") && !j.at("hidden_act").is_null() ? cfg::get_string(j, "hidden_act", where)
                                                                         : std::string("silu"));
    XS_CHECK(act == "silu", "muse_glimmer: hidden_activation '", act, "' is not supported (expected silu)");

    c.tie_word_embeddings = cfg::get_bool_or(j, "tie_word_embeddings", false, where);
    c.rope_interleaved = cfg::get_bool_or(j, "rope_interleaved", false, where);

    XS_CHECK(c.num_layers >= 1 && c.num_heads >= 1 && c.num_kv_heads >= 1 && c.num_heads % c.num_kv_heads == 0 &&
                 c.head_dim >= 2 && c.head_dim % 2 == 0,
             "muse_glimmer: invalid geometry (", c.num_layers, " layers, ", c.num_heads, " heads / ", c.num_kv_heads,
             " kv heads, head_dim=", c.head_dim, ")");

    // Per-layer attention types (sliding_attention vs full_attention).
    if (j.contains("layer_types") && j.at("layer_types").is_array()) {
        const auto& types = j.at("layer_types");
        XS_CHECK(static_cast<int64_t>(types.size()) == c.num_layers, "muse_glimmer: layer_types has ", types.size(),
                 " entries for ", c.num_layers, " layers");
        c.sliding.reserve(static_cast<size_t>(c.num_layers));
        for (const auto& t : types) {
            XS_CHECK(t.is_string(), "muse_glimmer: layer_types entry must be a string");
            const std::string s = t.get<std::string>();
            XS_CHECK(s == "sliding_attention" || s == "full_attention", "muse_glimmer: unsupported layer type '", s,
                     "'");
            c.sliding.push_back(s == "sliding_attention");
        }
    } else {
        c.sliding.assign(static_cast<size_t>(c.num_layers), false);
    }

    // Per-layer RoPE theta: 0 means NoPE (full-attention layers in Muse Glimmer 1.5).
    if (j.contains("layer_rope_theta") && j.at("layer_rope_theta").is_array()) {
        const auto& thetas = j.at("layer_rope_theta");
        XS_CHECK(static_cast<int64_t>(thetas.size()) == c.num_layers, "muse_glimmer: layer_rope_theta has ",
                 thetas.size(), " entries for ", c.num_layers, " layers");
        c.layer_rope_theta.reserve(static_cast<size_t>(c.num_layers));
        for (const auto& v : thetas) {
            XS_CHECK(v.is_number(), "muse_glimmer: layer_rope_theta entry must be a number");
            const double th = v.get<double>();
            XS_CHECK(th >= 0.0, "muse_glimmer: negative layer_rope_theta ", th);
            c.layer_rope_theta.push_back(th);
        }
    } else {
        // Default: sliding layers use rope_theta, full layers use NoPE (0.0).
        c.layer_rope_theta.reserve(static_cast<size_t>(c.num_layers));
        for (int64_t i = 0; i < c.num_layers; ++i) {
            c.layer_rope_theta.push_back(c.sliding[static_cast<size_t>(i)] ? c.rope_theta : 0.0);
        }
    }

    for (int64_t i = 0; i < c.num_layers; ++i) {
        if (c.sliding[static_cast<size_t>(i)]) {
            XS_CHECK(c.sliding_window >= 1, "muse_glimmer: sliding_attention layer ", i,
                     " requires positive sliding_window");
        }
    }
    return c;
}

}  // namespace xs::muse_glimmer

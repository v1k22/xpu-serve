#include "models/caramel2/caramel2.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>

#include "models/config_util.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"

namespace xs::caramel2 {

namespace {

std::string trim_ascii(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::string collapse_spaces(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!out.empty()) in_ws = true;
        } else {
            if (in_ws) {
                out.push_back(' ');
                in_ws = false;
            }
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::vector<double> read_double_array(const nlohmann::json& j, const char* key, const std::string& where) {
    XS_CHECK(j.contains(key) && j.at(key).is_array() && !j.at(key).empty(), where, ": missing array '", key, "'");
    std::vector<double> out;
    out.reserve(j.at(key).size());
    for (const auto& v : j.at(key)) {
        XS_CHECK(v.is_number(), where, ": '", key, "' entry must be a number");
        out.push_back(v.get<double>());
    }
    return out;
}

SmallTransformerConfig parse_small_transformer(const nlohmann::json& j, const std::string& where) {
    SmallTransformerConfig s;
    s.hidden_size = j.value("hidden_size", s.hidden_size);
    s.intermediate_size = j.value("intermediate_size", s.intermediate_size);
    s.num_layers = j.value("num_layers", s.num_layers);
    s.num_heads = j.value("num_heads", s.num_heads);
    s.head_dim = j.value("head_dim", s.head_dim);
    XS_CHECK(s.hidden_size > 0 && s.intermediate_size > 0 && s.num_layers > 0 && s.num_heads > 0 && s.head_dim > 0,
             where, ": invalid small transformer dimensions");
    return s;
}

}  // namespace

bool is_checkpoint(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec) || !std::filesystem::exists(dir / "model.safetensors", ec) ||
        !std::filesystem::exists(dir / "vocoder.safetensors", ec) ||
        !std::filesystem::exists(dir / "voices.safetensors", ec)) {
        return false;
    }
    try {
        const auto j = cfg::read_json(dir / "config.json");
        return j.is_object() && j.value("model", std::string()) == "caramel-2";
    } catch (...) {
        return false;
    }
}

Config parse_config(const nlohmann::json& j) {
    XS_CHECK(j.is_object() && j.value("model", std::string()) == "caramel-2",
             "caramel2: config.json must have \"model\": \"caramel-2\"");
    Config c;
    c.sample_rate = j.value("sample_rate", c.sample_rate);
    c.patch_size = j.value("patch_size", c.patch_size);
    c.feat_dim = j.value("feat_dim", c.feat_dim);
    c.max_length = j.value("max_length", c.max_length);
    c.fsq_dim = j.value("fsq_dim", c.fsq_dim);
    c.fsq_scale = j.value("fsq_scale", c.fsq_scale);

    XS_CHECK(j.contains("backbone") && j.at("backbone").is_object(), "caramel2: config.json missing backbone");
    const auto& b = j.at("backbone");
    c.backbone.vocab_size = b.value("vocab_size", c.backbone.vocab_size);
    c.backbone.hidden_size = b.value("hidden_size", c.backbone.hidden_size);
    c.backbone.intermediate_size = b.value("intermediate_size", c.backbone.intermediate_size);
    c.backbone.num_layers = b.value("num_layers", c.backbone.num_layers);
    c.backbone.num_heads = b.value("num_heads", c.backbone.num_heads);
    c.backbone.num_kv_heads = b.value("num_kv_heads", c.backbone.num_kv_heads);
    c.backbone.head_dim = b.value("head_dim", c.backbone.head_dim);
    c.backbone.rms_eps = b.value("rms_eps", c.backbone.rms_eps);
    c.backbone.rope_theta = b.value("rope_theta", c.backbone.rope_theta);
    c.backbone.max_pos = b.value("max_pos", c.backbone.max_pos);
    c.backbone.rope_orig_max_pos = b.value("rope_orig_max_pos", c.backbone.rope_orig_max_pos);
    c.backbone.residual_layers = b.value("residual_layers", c.backbone.residual_layers);
    c.backbone.residual_no_rope = b.value("residual_no_rope", c.backbone.residual_no_rope);
    if (b.contains("rope_short_factor")) {
        c.backbone.rope_short_factor = read_double_array(b, "rope_short_factor", "caramel2.backbone");
    } else {
        c.backbone.rope_short_factor.assign(static_cast<size_t>(c.backbone.head_dim / 2), 1.0);
    }
    if (b.contains("rope_long_factor")) {
        c.backbone.rope_long_factor = read_double_array(b, "rope_long_factor", "caramel2.backbone");
    } else {
        c.backbone.rope_long_factor = c.backbone.rope_short_factor;
    }

    XS_CHECK(j.contains("encoder") && j.at("encoder").is_object(), "caramel2: config.json missing encoder");
    XS_CHECK(j.contains("flow") && j.at("flow").is_object(), "caramel2: config.json missing flow");
    c.encoder = parse_small_transformer(j.at("encoder"), "caramel2.encoder");
    c.flow = parse_small_transformer(j.at("flow"), "caramel2.flow");

    if (j.contains("vocoder_rates") && j.at("vocoder_rates").is_array()) {
        c.vocoder_rates.clear();
        for (const auto& r : j.at("vocoder_rates")) {
            XS_CHECK(r.is_number_integer() && r.get<int64_t>() > 0, "caramel2: invalid vocoder_rates entry");
            c.vocoder_rates.push_back(r.get<int64_t>());
        }
    }
    XS_CHECK(!c.vocoder_rates.empty(), "caramel2: vocoder_rates cannot be empty");
    XS_CHECK(c.backbone.num_heads % c.backbone.num_kv_heads == 0, "caramel2: backbone heads must divide by kv_heads");
    XS_CHECK(c.encoder.num_heads % c.backbone.num_kv_heads == 0 && c.flow.num_heads % c.backbone.num_kv_heads == 0,
             "caramel2: encoder/flow heads must divide by kv_heads");
    XS_CHECK(static_cast<int64_t>(c.backbone.rope_short_factor.size()) == c.backbone.head_dim / 2,
             "caramel2: rope_short_factor length mismatch");
    return c;
}

std::string resolve_tone_prompt(std::string_view text, std::string_view instructions) {
    const std::string inst = trim_ascii(instructions);
    if (inst.empty()) return std::string(text);
    const std::string key = lower_ascii(inst);
    std::string desc;
    if (key == "normal") {
        desc = "";
    } else if (key == "thinking") {
        desc = "thoughtful and warm, speaking clearly with little pauses";
    } else if (key == "happy") {
        desc = "warm, smiling, cheerful tone";
    } else if (key == "excited") {
        desc = "joyful, warm and animated, speaking clearly at an easy pace";
    } else if (key == "serious") {
        desc = "serious, lower pitched, slow and restrained";
    } else if (key == "shout") {
        desc = "shouting loudly, projecting the voice over a long distance";
    } else {
        desc = inst;
    }
    if (desc.empty()) return std::string(text);
    return "(" + desc + ")" + std::string(text);
}

std::vector<int32_t> tokenize_text(const tok::Tokenizer& tokenizer, std::string_view text,
                                   std::string_view instructions) {
    const std::string with_tone = resolve_tone_prompt(text, instructions);
    const std::string norm = collapse_spaces(with_tone);
    if (norm.empty()) throw SpeechRefused("caramel2: input text cannot be empty");

    static constexpr std::pair<std::string_view, int32_t> kPauses[] = {
        {"<p:200>", kPause200Id},
        {"<p:500>", kPause500Id},
        {"<p:900>", kPause900Id},
    };

    std::vector<int32_t> ids;
    ids.push_back(kBosId);

    size_t pos = 0;
    while (pos < norm.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = 0;
        for (const auto& [tag, tid] : kPauses) {
            const size_t found = norm.find(tag, pos);
            if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
                best_pos = found;
                best_len = tag.size();
                best_id = tid;
            }
        }
        const std::string_view chunk =
            best_pos == std::string::npos ? std::string_view(norm).substr(pos)
                                          : std::string_view(norm).substr(pos, best_pos - pos);
        const std::string trimmed = trim_ascii(chunk);
        if (!trimmed.empty()) {
            const std::vector<int32_t> part = tokenizer.encode(trimmed, /*parse_special=*/false);
            ids.insert(ids.end(), part.begin(), part.end());
        }
        if (best_pos == std::string::npos) break;
        ids.push_back(best_id);
        pos = best_pos + best_len;
    }

    ids.push_back(kAudioStartId);
    return ids;
}

void guidance_schedule(int n_steps, std::vector<float>& t_span, std::vector<float>& weights, int& zero_steps) {
    XS_CHECK(n_steps >= 2, "caramel2: flow steps must be >= 2");
    t_span.resize(static_cast<size_t>(n_steps + 1));
    for (int i = 0; i <= n_steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / static_cast<double>(n_steps);
        const double warped = t + (std::cos(std::numbers::pi * 0.5 * t) - 1.0 + t);
        t_span[static_cast<size_t>(i)] = static_cast<float>(warped);
    }
    zero_steps = std::max(1, static_cast<int>(static_cast<double>(n_steps + 1) * 0.04));
    weights.assign(static_cast<size_t>(n_steps), 0.0f);
    // cosine125_180
    constexpr double kLo = 1.25;
    constexpr double kHi = 1.80;
    const int active = n_steps - zero_steps;
    for (int i = 0; i < active; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(std::max(1, active - 1));
        u = (1.0 - std::cos(std::numbers::pi * u)) * 0.5;
        weights[static_cast<size_t>(zero_steps + i)] = static_cast<float>(kLo + (kHi - kLo) * u);
    }
}

std::vector<float> sinusoidal_embedding(float val, int64_t dim) {
    XS_CHECK(dim > 0 && dim % 2 == 0, "caramel2: sinusoidal_embedding dim must be positive even");
    const int64_t half = dim / 2;
    std::vector<float> out(static_cast<size_t>(dim));
    const double coeff = -std::log(10000.0) / static_cast<double>(half - 1);
    for (int64_t i = 0; i < half; ++i) {
        const double freq = std::exp(static_cast<double>(i) * coeff);
        const double ang = 1000.0 * static_cast<double>(val) * freq;
        out[static_cast<size_t>(i)] = static_cast<float>(std::sin(ang));
        out[static_cast<size_t>(half + i)] = static_cast<float>(std::cos(ang));
    }
    return out;
}

HostTensor long_rope_inv_freq(const BackboneConfig& b, int64_t head_dim) {
    const int64_t half = head_dim / 2;
    const auto& ext = (b.max_pos > b.rope_orig_max_pos) ? b.rope_long_factor : b.rope_short_factor;
    XS_CHECK(static_cast<int64_t>(ext.size()) == half, "caramel2: rope factor length ", ext.size(), " != ", half);
    HostTensor t(DType::F32, {half});
    float* f = t.data<float>();
    for (int64_t i = 0; i < half; ++i) {
        const double inv = 1.0 / std::pow(b.rope_theta, static_cast<double>(2 * i) / static_cast<double>(head_dim));
        f[i] = static_cast<float>(inv / ext[static_cast<size_t>(i)]);
    }
    return t;
}

int64_t vocoder_receptive_frames(const std::vector<int64_t>& rates) {
    int64_t full = 1;
    for (int64_t r : rates) full *= r;
    int64_t rate = 1;
    int64_t back = 6 * full;  // in0: k=7, pad=6 at latent rate
    for (int64_t s : rates) {
        back += 1 * (full / rate);  // causal conv_transpose1d reads x[t-1] at pre-upsample rate
        rate *= s;
        // 3 dilated residual units (k=7, dil = 1, 3, 9) -> 6*(1+3+9) = 78 samples at post-upsample rate
        back += 78 * (full / rate);
    }
    back += 6;  // out: k=7 at audio rate
    return (back + full - 1) / full;
}

}  // namespace xs::caramel2

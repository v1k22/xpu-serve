#include "models/tiny_asr/tiny_asr.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <unordered_map>

#include "models/config_util.h"
#include "tokenizer/utf8.h"
#include "util/error.h"

namespace xs::tiny_asr {
namespace {

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::set<char32_t> utf8_chars(std::string_view s) {
    std::set<char32_t> out;
    for (size_t pos = 0; pos < s.size();) {
        out.insert(tok::utf8::decode_at(s, pos));
        pos += tok::utf8::char_length(s, pos);
    }
    return out;
}

bool contains_any(std::string_view s, const std::set<char32_t>& chars) {
    if (chars.empty()) return false;
    for (size_t pos = 0; pos < s.size();) {
        const char32_t c = tok::utf8::decode_at(s, pos);
        if (chars.count(c) != 0) return true;
        pos += tok::utf8::char_length(s, pos);
    }
    return false;
}

int64_t rc_int(const nlohmann::json& rc, const std::string& key, int64_t fallback = 0, bool required = false) {
    if (rc.contains(key) && rc.at(key).is_number()) return rc.at(key).get<int64_t>();
    if (required) fail("tiny_asr: missing runtime_config key '", key, "'");
    return fallback;
}

std::string tc_str(const nlohmann::json& tc, const std::string& key, const std::string& fallback = "") {
    if (tc.contains(key) && tc.at(key).is_string()) return tc.at(key).get<std::string>();
    return fallback;
}

}  // namespace

int64_t Config::max_ds() const {
    int64_t m = 1;
    for (const auto& s : stacks) m = std::max(m, s.downsampling_factor);
    return m;
}

int64_t Config::enc_dim() const {
    if (arch == Arch::Zapformer) return d0() * output_downsampling_factor;
    int64_t m = d0();
    for (const auto& s : stacks) m = std::max(m, s.encoder_dim);
    return m;
}

bool is_checkpoint(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec) || !std::filesystem::exists(dir / "tokens.json", ec)) {
        return false;
    }
    const bool has_weights = std::filesystem::exists(dir / "model.safetensors", ec) ||
                             std::filesystem::exists(dir / "model.dequantized.safetensors", ec);
    if (!has_weights) return false;
    try {
        const nlohmann::json cfg = cfg::read_json(dir / "config.json");
        if (!cfg.is_object() || !cfg.contains("runtime_config") || !cfg.at("runtime_config").is_object()) return false;
        const std::string arch = cfg.value("architecture", "");
        return arch == "zipformer" || arch == "zapformer";
    } catch (...) {
        return false;
    }
}

Config parse_config(const nlohmann::json& config_json, const nlohmann::json& tokens_json) {
    XS_CHECK(config_json.is_object(), "tiny_asr: config.json must be a JSON object");
    XS_CHECK(config_json.contains("runtime_config") && config_json.at("runtime_config").is_object(),
             "tiny_asr: config.json missing runtime_config");
    XS_CHECK(tokens_json.is_array() && !tokens_json.empty(), "tiny_asr: tokens.json must be a non-empty JSON array");

    const auto& rc = config_json.at("runtime_config");
    const nlohmann::json tc =
        config_json.contains("text_config") && config_json.at("text_config").is_object()
            ? config_json.at("text_config")
            : nlohmann::json::object();

    Config cfg;
    cfg.format = config_json.value("format", "");
    const std::string arch_str = config_json.value("architecture", tc_str(tc, "arch", "zipformer"));
    if (arch_str == "zapformer" || rc_int(rc, "arch", 0) == 1) {
        cfg.arch = Arch::Zapformer;
    } else if (arch_str == "zipformer") {
        cfg.arch = Arch::Zipformer;
    } else {
        fail("tiny_asr: unsupported architecture '", arch_str, "'");
    }

    cfg.n_stacks = rc_int(rc, "n_stacks", 0, /*required=*/true);
    XS_CHECK(cfg.n_stacks >= 1 && cfg.n_stacks <= 16, "tiny_asr: invalid n_stacks ", cfg.n_stacks);
    cfg.pos_dim = rc_int(rc, "pos_dim", 48);
    cfg.decoder_dim = rc_int(rc, "decoder_dim", 512);
    cfg.joiner_dim = rc_int(rc, "joiner_dim", 512);
    cfg.context_size = rc_int(rc, "context", 2);
    cfg.dec_conv2_k = rc_int(rc, "dec_conv2_k", 0);
    cfg.output_downsampling_factor = rc_int(rc, "output_downsampling_factor", 2);
    cfg.blank_id = static_cast<int32_t>(rc_int(rc, "blank", 0));
    cfg.shared = rc_int(rc, "shared", 32);
    cfg.lang_size = rc_int(rc, "lang_size", 0);
    cfg.first_block_all = !rc.contains("first_block_all") || rc_int(rc, "first_block_all", 1) != 0;

    cfg.pieces.reserve(tokens_json.size());
    for (const auto& item : tokens_json) {
        XS_CHECK(item.is_string(), "tiny_asr: tokens.json entries must be strings");
        cfg.pieces.push_back(item.get<std::string>());
    }
    cfg.vocab_size = static_cast<int64_t>(cfg.pieces.size());

    cfg.stacks.resize(static_cast<size_t>(cfg.n_stacks));
    for (int64_t s = 0; s < cfg.n_stacks; ++s) {
        const std::string idx = std::to_string(s);
        StackConfig& sc = cfg.stacks[static_cast<size_t>(s)];
        sc.num_layers = rc_int(rc, "num_encoder_layers." + idx, 0, /*required=*/true);
        sc.downsampling_factor = rc_int(rc, "downsampling_factor." + idx, 1, /*required=*/true);
        sc.encoder_dim = rc_int(rc, "encoder_dim." + idx, 0, /*required=*/true);
        sc.feedforward_dim = rc_int(rc, "feedforward_dim." + idx, 0);
        sc.num_heads = rc_int(rc, "num_heads." + idx, 4, /*required=*/true);
        sc.query_head_dim = rc_int(rc, "query_head_dim." + idx, 32, /*required=*/true);
        sc.value_head_dim = rc_int(rc, "value_head_dim." + idx, 12, /*required=*/true);
        sc.pos_head_dim = rc_int(rc, "pos_head_dim." + idx, 4, /*required=*/true);
        sc.cnn_module_kernel = rc_int(rc, "cnn_module_kernel." + idx, 0);
    }

    const int64_t n_langs = rc_int(rc, "n_langs", 1, /*required=*/true);
    XS_CHECK(n_langs >= 1 && n_langs <= 256, "tiny_asr: invalid n_langs ", n_langs);
    cfg.langs.resize(static_cast<size_t>(n_langs));
    for (int64_t k = 0; k < n_langs; ++k) {
        const std::string key = "lang." + std::to_string(k);
        LangInfo& li = cfg.langs[static_cast<size_t>(k)];
        li.code = tc_str(tc, key, "lang" + std::to_string(k));
        li.full_stop = tc_str(tc, key + ".full_stop", ".");
        li.own = tc_str(tc, key + ".own", "");
        li.ends = tc_str(tc, key + ".ends", "");
        li.trim = tc_str(tc, key + ".trim", "");
        if (rc_int(rc, key + ".syllables", 0) != 0) li.units = Units::Khmer;
        const std::string units_str = tc_str(tc, key + ".units", "");
        if (units_str == "char") li.units = Units::Char;
        else if (units_str == "khmer") li.units = Units::Khmer;
        else if (units_str == "word") li.units = Units::Word;
    }

    // Build per-language allowed token ID tables (exact match to tinyasr model.rs).
    for (size_t k = 0; k < cfg.langs.size(); ++k) {
        const std::set<char32_t> mine = utf8_chars(cfg.langs[k].own);
        std::set<char32_t> theirs;
        for (size_t j = 0; j < cfg.langs.size(); ++j) {
            if (j == k) continue;
            for (char32_t c : utf8_chars(cfg.langs[j].own)) {
                if (mine.count(c) == 0) theirs.insert(c);
            }
        }
        const int64_t first = (cfg.first_block_all || k == 0) ? (cfg.shared + cfg.lang_size) : cfg.shared;
        std::vector<int32_t> ids;
        ids.reserve(static_cast<size_t>(first + cfg.lang_size));
        for (int64_t i = 0; i < first && i < cfg.vocab_size; ++i) ids.push_back(static_cast<int32_t>(i));
        if (k != 0 && cfg.lang_size > 0) {
            const int64_t lo = cfg.shared + static_cast<int64_t>(k) * cfg.lang_size;
            const int64_t hi = std::min(cfg.vocab_size, lo + cfg.lang_size);
            for (int64_t i = lo; i < hi; ++i) ids.push_back(static_cast<int32_t>(i));
        }
        if (!theirs.empty()) {
            std::erase_if(ids, [&](int32_t id) {
                if (id == cfg.blank_id) return false;
                return id >= 0 && static_cast<size_t>(id) < cfg.pieces.size() &&
                       contains_any(cfg.pieces[static_cast<size_t>(id)], theirs);
            });
        }
        XS_CHECK(!ids.empty() && ids[0] == cfg.blank_id,
                 "tiny_asr: blank token ", cfg.blank_id, " must be first allowed token for language '",
                 cfg.langs[k].code, "'");
        cfg.langs[k].allowed_ids = std::move(ids);
    }

    return cfg;
}

size_t resolve_language(const Config& cfg, std::string_view language) {
    XS_CHECK(!cfg.langs.empty(), "tiny_asr: model defines no languages");
    if (language.empty()) return 0;

    static const std::unordered_map<std::string, std::string> kAliases = {
        {"english", "en"},    {"russian", "ru"},    {"ukrainian", "uk"}, {"spanish", "es"},  {"italian", "it"},
        {"portuguese", "pt"}, {"french", "fr"},     {"german", "de"},    {"arabic", "ar"},   {"chinese", "zh"},
        {"mandarin", "zh"},   {"japanese", "ja"},   {"korean", "ko"},    {"hindi", "hi"},    {"marathi", "mr"},
        {"urdu", "ur"},       {"vietnamese", "vi"}, {"dutch", "nl"},     {"swedish", "sv"},  {"norwegian", "no"},
        {"danish", "da"},     {"polish", "pl"},     {"czech", "cs"},     {"slovak", "sk"},   {"turkish", "tr"},
        {"uzbek", "uz"},      {"persian", "fa"},    {"farsi", "fa"},     {"khmer", "km"},    {"indonesian", "id"},
        {"malay", "ms"},      {"greek", "el"},      {"hebrew", "he"},    {"bengali", "bn"},  {"tamil", "ta"},
        {"telugu", "te"},     {"thai", "th"},       {"amharic", "am"},
    };

    std::string req = to_lower(language);
    if (const auto it = kAliases.find(req); it != kAliases.end()) req = it->second;

    // 1. Exact case-insensitive match.
    for (size_t i = 0; i < cfg.langs.size(); ++i) {
        if (to_lower(cfg.langs[i].code) == req) return i;
    }
    // 2. Prefix match before '-' (e.g. "zh" -> "zh-Hans", "uz" -> "uz-Latn", "no" -> "no-Bokmål").
    for (size_t i = 0; i < cfg.langs.size(); ++i) {
        const std::string code = to_lower(cfg.langs[i].code);
        if (code.size() > req.size() && code.compare(0, req.size(), req) == 0 && code[req.size()] == '-') {
            return i;
        }
    }

    std::string supported;
    for (size_t i = 0; i < cfg.langs.size(); ++i) {
        if (i > 0) supported += ", ";
        supported += cfg.langs[i].code;
    }
    fail("tiny_asr: language '", language, "' is not in this language pack (supported: ", supported, ")");
}

}  // namespace xs::tiny_asr

#include <algorithm>
#include <cmath>

#include "models/common/blocks.h"
#include "models/config_util.h"
#include "models/qwen3_5/qwen3_5.h"
#include "util/error.h"

namespace xs::qwen3_5 {
namespace {

// SenseNova Loop's loop_settings and mhc (config.json's root), checked as its execution_plan() checks them.
void parse_loop(const nlohmann::json& root, Config& c) {
    const std::string type = root.contains("model_type") && root.at("model_type").is_string()
                                 ? root.at("model_type").get<std::string>()
                                 : "";
    const bool loop = root.contains("loop_settings") && !root.at("loop_settings").is_null();
    const bool mhc = root.contains("mhc") && !root.at("mhc").is_null();
    if (type != "sensenova_loop") {
        if (loop || mhc) fail("config.json: loop_settings and mhc are SenseNova Loop's (model_type sensenova_loop)");
        return;
    }
    if (!loop) fail("config.json: a sensenova_loop checkpoint needs loop_settings");
    const nlohmann::json& l = root.at("loop_settings");
    const std::string lw = "config.json loop_settings";
    const int64_t start = cfg::get_int(l, "start", lw), end = cfg::get_int(l, "end", lw);
    const int64_t count = cfg::get_int(l, "eval_count", lw);
    XS_CHECK(0 <= start && start < end && end <= c.num_layers && count >= 1, lw, ": start ", start, ", end ", end,
             " and eval_count ", count, " do not fit ", c.num_layers, " layers");
    if (!l.contains("counts") || l.at("counts") != nlohmann::json::array({count})) {
        fail(lw, ": counts must be [eval_count] (a fixed loop count; others are not supported)");
    }
    std::vector<int64_t>& plan = c.plan;
    for (int64_t i = 0; i < start; ++i) plan.push_back(i);
    for (int64_t pass = 0; pass < count; ++pass)
        for (int64_t i = start; i < end; ++i) plan.push_back(i);
    for (int64_t i = end; i < c.num_layers; ++i) plan.push_back(i);

    if (!mhc) return;
    const nlohmann::json& m = root.at("mhc");
    const std::string mw = "config.json mhc";
    for (const auto& [key, value] : m.items()) {
        static const std::vector<std::string> known = {"start", "end", "streams", "iterations", "fixed_identity",
                                                       "pre_scale"};
        if (std::find(known.begin(), known.end(), key) == known.end()) fail(mw, ": unknown key '", key, "'");
    }
    c.mhc.start = cfg::get_int(m, "start", mw);
    c.mhc.end = cfg::get_int(m, "end", mw);
    c.mhc.streams = cfg::get_int(m, "streams", mw);
    c.mhc.iterations = static_cast<int>(cfg::get_int(m, "iterations", mw));
    c.mhc.pre_scale = static_cast<float>(m.contains("pre_scale") ? cfg::get_float(m, "pre_scale", mw) : 1.0);
    XS_CHECK(0 <= c.mhc.start && c.mhc.start < c.mhc.end && c.mhc.end <= c.num_layers, mw, ": layers [", c.mhc.start,
             ", ", c.mhc.end, ") do not fit ", c.num_layers);
    XS_CHECK(c.mhc.streams == 2 || c.mhc.streams == 4, mw, ": streams ", c.mhc.streams, " (2 or 4)");
    XS_CHECK(c.mhc.iterations >= 1, mw, ": iterations ", c.mhc.iterations);
    XS_CHECK(std::isfinite(c.mhc.pre_scale) && c.mhc.pre_scale > 0, mw, ": pre_scale ", c.mhc.pre_scale);
    if (!m.contains("fixed_identity") || !m.at("fixed_identity").is_boolean()) {
        fail(mw, ": fixed_identity must be a boolean");
    }
    if (m.at("fixed_identity").get<bool>()) fail(mw, ": fixed_identity (no stream mix) is not supported yet");
    // Inside one phase of the plan: before the loop, inside it or after it.
    const int64_t bounds[] = {0, start, end, c.num_layers};
    bool inside = false;
    for (int b = 0; b < 3; ++b) inside = inside || (bounds[b] <= c.mhc.start && c.mhc.end <= bounds[b + 1]);
    XS_CHECK(inside, mw, ": layers [", c.mhc.start, ", ", c.mhc.end, ") cross a boundary of the loop [", start, ", ",
             end, ")");
}

// The layer kinds of Qwen4's MTP head (`what`, an array of `layers` names): sparse attention, the only kind it has.
void check_mtp_layer_types(const nlohmann::json& types, int64_t layers, const std::string& what) {
    XS_CHECK(types.is_array() && static_cast<int64_t>(types.size()) == layers, what, " must list the ", layers,
             " layers of the MTP head");
    for (const auto& lt : types) {
        const std::string s = lt.is_string() ? lt.get<std::string>() : lt.dump();
        if (s != "full_attention" && s != "indexed_attention") {
            fail(what, ": layer type '", s, "' is not supported (the MTP head's layers are sparse attention)");
        }
    }
}

// Qwen4's MTP head settings: its layer count (mtp_num_hidden_layers, the release's; num_mtp_layers, as transformers
// writes it) and text_config's mtp (the release's) or mtp_layer_types (transformers'): layers of sparse attention
// reading the last layer's streams, at the decoder's rotary base.
void parse_qwen4_mtp(const nlohmann::json& t, const std::string& where, Config& c) {
    const auto given = [&](const char* key) { return t.contains(key) && !t.at(key).is_null(); };
    if (given("num_mtp_layers")) {
        const int64_t n = cfg::get_int(t, "num_mtp_layers", where);
        XS_CHECK(!given("mtp_num_hidden_layers") || n == c.mtp_layers, where, ": num_mtp_layers ", n,
                 " but mtp_num_hidden_layers ", c.mtp_layers);
        c.mtp_layers = n;
    }
    if (given("mtp_layer_types")) {
        check_mtp_layer_types(t.at("mtp_layer_types"), c.mtp_layers, where + " mtp_layer_types");
    }
    if (!given("mtp")) return;
    const nlohmann::json& m = t.at("mtp");
    const std::string mw = where + " mtp";
    XS_CHECK(m.is_object(), mw, " must be an object");
    static const std::vector<std::string> known = {"hybrid", "layer_types", "mtp_use_hidden_state_from_layer",
                                                   "num_hidden_layers", "rope_theta"};
    for (const auto& [key, value] : m.items()) {
        if (std::find(known.begin(), known.end(), key) == known.end()) fail(mw, ": unknown key '", key, "'");
    }
    if (!cfg::get_bool_or(m, "hybrid", true, mw)) fail(mw, ": hybrid false is not supported");
    if (m.contains("mtp_use_hidden_state_from_layer") && !m.at("mtp_use_hidden_state_from_layer").is_null()) {
        fail(mw, ": mtp_use_hidden_state_from_layer is not supported (the head reads the last layer's streams)");
    }
    const int64_t layers = cfg::get_int_or(m, "num_hidden_layers", c.mtp_layers, mw);
    if (!given("mtp_num_hidden_layers") && !given("num_mtp_layers")) c.mtp_layers = layers;
    XS_CHECK(layers == c.mtp_layers, mw, ": num_hidden_layers ", layers, " but the config's MTP layers ", c.mtp_layers);
    if (m.contains("layer_types")) check_mtp_layer_types(m.at("layer_types"), layers, mw + " layer_types");
    // llama.cpp's head and SGLang's rotate at the decoder's base.
    const double theta = m.contains("rope_theta") && !m.at("rope_theta").is_null()
                             ? cfg::get_float(m, "rope_theta", mw)
                             : c.rope_theta;
    if (theta != c.rope_theta) {
        fail(mw, ": rope_theta ", theta, " is not the decoder's ", c.rope_theta, " (not supported)");
    }
}

// Qwen4's settings (qwen4_moe): the gated residual, the n-gram embedding, the sparse attention's indexer. Every key of
// theirs is refused by name in a model of another type.
void parse_qwen4(const nlohmann::json& t, const std::string& where, bool qwen4, Config& c) {
    static const char* const keys[] = {
        "hc_count",         "hc_lowrank",      "ple_layer_ids",         "ple_embed_dim",   "ple_conv_kernel_size",
        "ngram_size",       "heads_per_ngram", "ngram_vocab_size_base", "indexer_n_heads", "indexer_kv_heads",
        "indexer_head_dim", "indexer_budget",  "indexer_compress_ratio"};
    if (!qwen4) {
        for (const char* k : keys) {
            if (t.contains(k) && !t.at(k).is_null()) fail(where, ": ", k, " is Qwen4's (model_type qwen4_moe)");
        }
        return;
    }
    c.residual.streams = cfg::get_int(t, "hc_count", where);
    c.residual.rank = cfg::get_int(t, "hc_lowrank", where);
    XS_CHECK(c.residual.streams >= 1 && c.residual.rank >= 1, where, ": hc_count ", c.residual.streams,
             " and hc_lowrank ", c.residual.rank, " must be positive");
    c.final_norm = false;

    if (t.contains("ple_layer_ids") && !t.at("ple_layer_ids").is_null() && !t.at("ple_layer_ids").empty()) {
        const std::vector<int32_t> ids = cfg::get_int_list(t, "ple_layer_ids", where);
        if (ids.size() != 1) fail(where, ": ple_layer_ids lists ", ids.size(), " layers; one is supported");
        Ngram& n = c.ngram;
        n.layer = ids[0] - 1;  // one-indexed
        XS_CHECK(n.layer >= 0 && n.layer < c.num_layers, where, ": ple_layer_ids [", ids[0], "] is not a layer of ",
                 c.num_layers);
        n.size = cfg::get_int(t, "ngram_size", where);
        n.heads_per_ngram = cfg::get_int(t, "heads_per_ngram", where);
        n.embed_dim = cfg::get_int_or(t, "ple_embed_dim", c.hidden_size, where);
        n.conv_kernel = cfg::get_int(t, "ple_conv_kernel_size", where);
        n.vocab_base = cfg::get_int(t, "ngram_vocab_size_base", where);
        n.divisible_by = cfg::get_int_or(t, "make_ngram_vocab_size_divisible_by", 128, where);
        n.shards = cfg::get_int_or(t, "split_ngram_parts", 512, where);
        n.seed = static_cast<uint64_t>(cfg::get_int_or(t, "seed", 1234, where));
        const std::vector<int32_t> eos = cfg::get_int_list(t, "eos_token_id", where);
        XS_CHECK(!eos.empty(), where, ": the n-gram embedding needs eos_token_id (where a segment ends)");
        n.eos = eos[0];
        XS_CHECK(n.size >= 2 && n.heads_per_ngram >= 1 && n.conv_kernel >= 1 && n.vocab_base > 1 &&
                     n.divisible_by >= 1 && n.shards >= 1,
                 where, ": ngram_size ", n.size, ", heads_per_ngram ", n.heads_per_ngram, ", ple_conv_kernel_size ",
                 n.conv_kernel, ", ngram_vocab_size_base ", n.vocab_base, " or split_ngram_parts ", n.shards,
                 " out of range");
        XS_CHECK(n.embed_dim % n.heads() == 0, where, ": ple_embed_dim ", n.embed_dim, " is not a multiple of the ",
                 n.heads(), " n-gram heads");
    }

    if (t.contains("indexer_n_heads") && !t.at("indexer_n_heads").is_null()) {
        Qsa& q = c.qsa;
        q.heads = cfg::get_int(t, "indexer_n_heads", where);
        if (cfg::get_int_or(t, "indexer_kv_heads", 1, where) != 1) fail(where, ": indexer_kv_heads must be 1");
        q.head_dim = cfg::get_int(t, "indexer_head_dim", where);
        q.budget = cfg::get_int(t, "indexer_budget", where);
        q.group = cfg::get_int(t, "indexer_compress_ratio", where);
        XS_CHECK(q.heads >= 1 && q.group >= 1 && q.budget >= q.group && q.budget % q.group == 0, where,
                 ": indexer_n_heads ", q.heads, ", indexer_budget ", q.budget, " and indexer_compress_ratio ", q.group,
                 " do not fit (the budget a whole number of groups)");
        XS_CHECK(q.head_dim >= c.rotary_dim && q.head_dim % 2 == 0, where, ": indexer_head_dim ", q.head_dim,
                 " is smaller than the rotary dims ", c.rotary_dim);
    }
    if (t.contains("mamba_ssm_dtype") && cfg::get_string(t, "mamba_ssm_dtype", where) != "float32") {
        fail(where, ": mamba_ssm_dtype '", cfg::get_string(t, "mamba_ssm_dtype", where), "' (the state is float32)");
    }
    parse_qwen4_mtp(t, where, c);
}


}  // namespace

Config parse_config(const nlohmann::json& config_json) {
    const bool nested = config_json.contains("text_config");
    const nlohmann::json& t = nested ? config_json.at("text_config") : config_json;
    const std::string where = nested ? "config.json text_config" : "config.json";
    const auto type_of = [](const nlohmann::json& j) {
        return j.contains("model_type") && j.at("model_type").is_string() ? j.at("model_type").get<std::string>() : "";
    };
    const bool qwen4 = type_of(config_json).rfind("qwen4_moe", 0) == 0 || type_of(t).rfind("qwen4_moe", 0) == 0;

    if (t.contains("num_local_experts")) fail(where, ": num_local_experts is not a Qwen3.5 MoE key");
    if (cfg::get_bool_or(t, "attention_bias", false, where)) fail(where, ": attention_bias is not supported");
    const std::string act = cfg::get_string(t, "hidden_act", where);
    if (act != "silu") fail(where, ": hidden_act '", act, "' is not supported");
    // The gate of linear attention's output norm (Qwen3.8 names it; earlier checkpoints imply it): SiLU; Qwen4's a
    // sigmoid.
    const std::string gate = t.contains("output_gate_type") && !t.at("output_gate_type").is_null()
                                 ? cfg::get_string(t, "output_gate_type", where)
                                 : "swish";
    if (gate != "swish" && gate != "silu" && gate != "sigmoid") {
        fail(where, ": output_gate_type '", gate, "' is not supported (supported: swish, silu, sigmoid)");
    }
    if (t.contains("mlp_only_layers") && t.at("mlp_only_layers").is_array() && !t.at("mlp_only_layers").empty()) {
        fail(where, ": mlp_only_layers is not supported");
    }

    Config c;
    c.linear_gate = gate == "sigmoid" ? LinearGate::Sigmoid : LinearGate::Silu;
    c.vocab_size = cfg::get_int(t, "vocab_size", where);
    c.hidden_size = cfg::get_int(t, "hidden_size", where);
    if (t.contains("num_experts")) {
        c.num_experts = cfg::get_int(t, "num_experts", where);
        c.experts_per_token = cfg::get_int(t, "num_experts_per_tok", where);
        c.moe_intermediate_size = cfg::get_int(t, "moe_intermediate_size", where);
        c.shared_expert_intermediate_size = cfg::get_int_or(t, "shared_expert_intermediate_size", 0, where);
        c.norm_topk_prob = cfg::get_bool_or(t, "norm_topk_prob", true, where);
        XS_CHECK(c.experts_per_token >= 1 && c.experts_per_token <= c.num_experts, where, ": num_experts_per_tok ",
                 c.experts_per_token, " of ", c.num_experts, " experts");
        if (cfg::get_int_or(t, "decoder_sparse_step", 1, where) != 1) fail(where, ": decoder_sparse_step is not supported");
    } else {
        c.intermediate_size = cfg::get_int(t, "intermediate_size", where);
    }
    c.num_layers = cfg::get_int(t, "num_hidden_layers", where);
    c.rms_norm_eps = cfg::get_float(t, "rms_norm_eps", where);
    c.max_position = cfg::get_int(t, "max_position_embeddings", where);
    c.num_heads = cfg::get_int(t, "num_attention_heads", where);
    c.num_kv_heads = cfg::get_int(t, "num_key_value_heads", where);
    c.head_dim = cfg::get_int_or(t, "head_dim", c.hidden_size / c.num_heads, where);
    c.attn_output_gate = cfg::get_bool_or(t, "attn_output_gate", true, where);
    c.linear_key_heads = cfg::get_int(t, "linear_num_key_heads", where);
    c.linear_value_heads = cfg::get_int(t, "linear_num_value_heads", where);
    c.linear_key_dim = cfg::get_int(t, "linear_key_head_dim", where);
    c.linear_value_dim = cfg::get_int(t, "linear_value_head_dim", where);
    c.conv_kernel = cfg::get_int(t, "linear_conv_kernel_dim", where);
    const std::string order =
        t.contains("linear_value_head_order") ? cfg::get_string(t, "linear_value_head_order", where) : "grouped";
    if (order == "tiled") {
        c.value_head_order = ValueHeadOrder::Tiled;
    } else if (order != "grouped") {
        fail(where, ": linear_value_head_order '", order, "' is not supported (supported: grouped, tiled)");
    }
    c.mtp_layers = cfg::get_int_or(t, "mtp_num_hidden_layers", 0, where);
    if (cfg::get_bool_or(t, "mtp_use_dedicated_embeddings", false, where)) {
        fail(where, ": mtp_use_dedicated_embeddings is not supported (the MTP head reads the target's embedding)");
    }

    if (!t.contains("layer_types") || !t.at("layer_types").is_array()) fail(where, ": missing layer_types");
    for (const auto& lt : t.at("layer_types")) {
        const std::string s = lt.get<std::string>();
        if (s == "linear_attention") {
            c.layer_kinds.push_back(LayerKind::Linear);
        } else if (s == "full_attention" || (qwen4 && s == "indexed_attention")) {
            // Qwen4's sparse-attention layers: "full_attention" in the release, "indexed_attention" as transformers
            // writes them.
            c.layer_kinds.push_back(LayerKind::Full);
        } else {
            fail(where, ": unknown layer type '", s, "'");
        }
    }
    XS_CHECK(static_cast<int64_t>(c.layer_kinds.size()) == c.num_layers, where, ": layer_types has ",
             c.layer_kinds.size(), " entries for ", c.num_layers, " layers");

    if (!t.contains("rope_parameters")) fail(where, ": missing rope_parameters");
    const nlohmann::json& rope = t.at("rope_parameters");
    const std::string rw = where + " rope_parameters";
    const std::string rope_type = cfg::get_string(rope, "rope_type", rw);
    if (rope_type != "default") fail(rw, ": rope_type '", rope_type, "' is not supported (supported: default)");
    c.rope_theta = cfg::get_float(rope, "rope_theta", rw);
    const double partial = rope.contains("partial_rotary_factor") ? cfg::get_float(rope, "partial_rotary_factor", rw) : 1.0;
    c.rotary_dim = static_cast<int64_t>(static_cast<double>(c.head_dim) * partial);
    // Multimodal RoPE gives text tokens the same position on all three axes, which is plain RoPE: only an image's
    // tokens read the axes the sections assign. Sections that do not cover the rotated frequencies, or that run in
    // turn (no mrope_interleaved), leave none, which the vision tower refuses (Decoder).
    if (rope.contains("mrope_section") && cfg::get_bool_or(rope, "mrope_interleaved", false, rw)) {
        const std::vector<int32_t> section = cfg::get_int_list(rope, "mrope_section", rw);
        const int64_t pairs = c.rotary_dim / 2;
        if (section.size() == 3 && section[0] + section[1] + section[2] == pairs) {
            c.mrope_axes = blocks::interleaved_mrope_axes(section, pairs, rw);
        }
    }

    XS_CHECK(c.num_heads % c.num_kv_heads == 0, where, ": num_attention_heads ", c.num_heads,
             " is not a multiple of num_key_value_heads ", c.num_kv_heads);
    XS_CHECK(c.linear_value_heads % c.linear_key_heads == 0, where, ": linear_num_value_heads ", c.linear_value_heads,
             " is not a multiple of linear_num_key_heads ", c.linear_key_heads);
    XS_CHECK(c.rotary_dim > 0 && c.rotary_dim % 2 == 0 && c.rotary_dim <= c.head_dim, where, ": rotary dim ",
             c.rotary_dim, " does not fit head_dim ", c.head_dim);
    XS_CHECK(c.conv_kernel > 1, where, ": linear_conv_kernel_dim must be at least 2");
    parse_loop(config_json, c);
    if (config_json.contains("loopres") && !config_json.at("loopres").is_null()) {
        parse_loopres(config_json.at("loopres"), c, "config.json loopres");
    } else if (nested && t.contains("loopres") && !t.at("loopres").is_null()) {
        parse_loopres(t.at("loopres"), c, "config.json text_config.loopres");
    }
    parse_qwen4(t, where, qwen4, c);
    if (qwen4 && (c.looped() || c.mhc.streams > 0)) fail(where, ": Qwen4 with SenseNova Loop's loop or mhc");
    if (c.loopres.enabled() && (!c.plan.empty() || c.mhc.streams > 0)) {
        fail(where, ": LoopRes cannot be combined with SenseNova Loop loop_settings/mhc");
    }
    return c;
}

void parse_loopres(const nlohmann::json& j, Config& c, const std::string& where) {
    XS_CHECK(j.is_object(), where, " must be a JSON object");
    const int64_t num_loops = cfg::get_int_or(j, "num_loops", 1, where);
    if (num_loops < 2) return;

    if (j.contains("mixer_type") && j.at("mixer_type").is_string()) {
        std::string mt = j.at("mixer_type").get<std::string>();
        std::transform(mt.begin(), mt.end(), mt.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        XS_CHECK(mt == "loopres", where, ": unsupported mixer_type '", mt, "' (expected 'loopres')");
    }
    if (j.contains("state_policy") && j.at("state_policy").is_string()) {
        std::string sp = j.at("state_policy").get<std::string>();
        std::transform(sp.begin(), sp.end(), sp.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
        XS_CHECK(sp == "A_FULL", where, ": unsupported state_policy '", sp, "' (expected 'A_FULL')");
    }
    XS_CHECK(cfg::get_int_or(j, "lora_rank", 0, where) == 0 && cfg::get_int_or(j, "coda_lora_rank", 0, where) == 0,
             where, ": non-zero LoRA rank in LoopRes adapter is not supported");

    const auto int_either = [&](const char* a, const char* b, int64_t fallback) {
        if (j.contains(a) && !j.at(a).is_null()) return cfg::get_int(j, a, where);
        if (j.contains(b) && !j.at(b).is_null()) return cfg::get_int(j, b, where);
        return fallback;
    };
    const auto bool_either = [&](const char* a, const char* b, bool fallback) {
        if (j.contains(a) && !j.at(a).is_null()) return cfg::get_bool_or(j, a, fallback, where);
        if (j.contains(b) && !j.at(b).is_null()) return cfg::get_bool_or(j, b, fallback, where);
        return fallback;
    };

    LoopRes lr;
    lr.num_loops = num_loops;
    lr.max_loops = std::max(num_loops, cfg::get_int_or(j, "max_loops", num_loops, where));
    lr.loop_start = cfg::get_int(j, "loop_start", where);
    lr.loop_end = cfg::get_int(j, "loop_end", where);
    lr.window = int_either("window", "loopres_window", 1);
    lr.query_rank = int_either("query_rank", "loopres_query_rank", 0);
    lr.num_heads = int_either("num_heads", "loopres_num_heads", 1);
    lr.include_prelude = bool_either("include_prelude", "loopres_include_prelude", true);
    lr.exit_attn = bool_either("exit_attn", "loopres_exit_attn", true);

    std::string gran = "superblock";
    if (j.contains("granularity") && j.at("granularity").is_string()) {
        gran = j.at("granularity").get<std::string>();
    } else if (j.contains("loopres_granularity") && j.at("loopres_granularity").is_string()) {
        gran = j.at("loopres_granularity").get<std::string>();
    }
    if (gran == "superblock") {
        lr.granularity_loop = false;
    } else if (gran == "loop") {
        lr.granularity_loop = true;
    } else {
        fail(where, ": unsupported granularity '", gran, "' (expected 'superblock' or 'loop')");
    }

    XS_CHECK(0 <= lr.loop_start && lr.loop_start < lr.loop_end && lr.loop_end <= c.num_layers, where,
             ": invalid loop slice [", lr.loop_start, ", ", lr.loop_end, ") for ", c.num_layers, " layers");
    XS_CHECK((lr.loop_end - lr.loop_start) % 4 == 0, where, ": loop slice length ", lr.loop_end - lr.loop_start,
             " must be a multiple of 4");
    XS_CHECK(lr.num_heads >= 1 && c.hidden_size % lr.num_heads == 0, where, ": hidden_size ", c.hidden_size,
             " must be divisible by num_heads ", lr.num_heads);
    XS_CHECK(lr.query_rank >= 0 && lr.window >= 0, where, ": query_rank and window must be non-negative");
    c.loopres = lr;
}

}  // namespace xs::qwen3_5

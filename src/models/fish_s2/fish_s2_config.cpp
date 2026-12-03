#include "models/config_util.h"
#include "models/fish_s2/fish_s2.h"
#include "util/error.h"

namespace xs::fish_s2 {

namespace {

// The settings fish-speech's BaseModelArgs reads that change the math, held to what the model code implements.
void refuse_variants(const nlohmann::json& t, const std::string& where, bool qk_norm) {
    for (const char* key : {"attention_qkv_bias", "attention_o_bias"}) {
        if (cfg::get_bool_or(t, key, false, where)) fail(where, ": ", key, " is not supported");
    }
    if (cfg::get_bool_or(t, "use_moe", false, where)) fail(where, ": use_moe (a mixture of experts) is not supported");
    if (cfg::get_bool_or(t, "attention_qk_norm", false, where) != qk_norm) {
        fail(where, ": attention_qk_norm ", qk_norm ? "false" : "true", " is not supported");
    }
}

int64_t heads_of(const nlohmann::json& t, const std::string& where) {
    const int64_t n = cfg::get_int(t, "n_head", where);
    const int64_t kv = cfg::get_int_or(t, "n_local_heads", -1, where);
    return kv == -1 ? n : kv;
}

}  // namespace

int64_t CodecConfig::hop() const {
    int64_t h = 1;
    for (const int64_t r : encoder_rates)
        h *= r;
    return h;
}

int64_t CodecConfig::samples_per_frame() const {
    int64_t s = hop();
    for (const int64_t r : quantizer_rates)
        s *= r;
    return s;
}

Config parse_config(const nlohmann::json& j, const std::string& where) {
    const std::string type = cfg::get_string(j, "model_type", where);
    if (type != "fish_qwen3_omni") fail(where, ": model_type '", type, "' is not Fish Audio S2 Pro's fish_qwen3_omni");
    XS_CHECK(j.contains("text_config") && j.contains("audio_decoder_config"), where,
             ": fish_qwen3_omni needs text_config and audio_decoder_config");
    const nlohmann::json& t = j.at("text_config");
    const nlohmann::json& a = j.at("audio_decoder_config");
    const std::string tw = where + " text_config", aw = where + " audio_decoder_config";
    refuse_variants(t, tw, true);
    refuse_variants(a, aw, false);

    Config c;
    qwen3::Config& q = c.text;
    q.vocab_size = cfg::get_int(t, "vocab_size", tw);
    q.hidden_size = cfg::get_int(t, "dim", tw);
    q.intermediate_size = cfg::get_int(t, "intermediate_size", tw);
    q.num_layers = cfg::get_int(t, "n_layer", tw);
    q.num_heads = cfg::get_int(t, "n_head", tw);
    q.num_kv_heads = heads_of(t, tw);
    q.head_dim = cfg::get_int_or(t, "head_dim", q.hidden_size / q.num_heads, tw);
    q.rms_norm_eps = cfg::get_float(t, "norm_eps", tw);
    q.rope_theta = cfg::get_float(t, "rope_base", tw);
    q.max_position = cfg::get_int(t, "max_seq_len", tw);
    q.tie_word_embeddings = cfg::get_bool_or(t, "tie_word_embeddings", true, tw);
    if (!q.tie_word_embeddings) fail(tw, ": tie_word_embeddings false (an output layer of its own) is not supported");
    XS_CHECK(q.num_heads % q.num_kv_heads == 0, tw, ": n_head ", q.num_heads, " is not a multiple of n_local_heads ",
             q.num_kv_heads);

    PredictorConfig& p = c.predictor;
    p.hidden_size = cfg::get_int(a, "dim", aw);
    p.num_layers = cfg::get_int(a, "n_layer", aw);
    p.num_heads = cfg::get_int(a, "n_head", aw);
    p.num_kv_heads = heads_of(a, aw);
    p.head_dim = cfg::get_int_or(a, "head_dim", p.hidden_size / p.num_heads, aw);
    p.intermediate_size = cfg::get_int(a, "intermediate_size", aw);
    p.rms_norm_eps = cfg::get_float(a, "norm_eps", aw);
    p.rope_theta = cfg::get_float(a, "rope_base", aw);
    p.codebook_size = cfg::get_int(a, "vocab_size", aw);
    p.num_codebooks = cfg::get_int(a, "num_codebooks", aw);
    // fast_project_in is the identity only when the two widths agree (llama.cpp's converter assumes the same).
    if (p.hidden_size != q.hidden_size || cfg::get_int_or(a, "text_dim", q.hidden_size, aw) != q.hidden_size) {
        fail(aw, ": a code predictor of another width than the backbone (fast_project_in) is not supported");
    }
    XS_CHECK(p.num_heads % p.num_kv_heads == 0, aw, ": n_head ", p.num_heads, " is not a multiple of n_local_heads ",
             p.num_kv_heads);
    XS_CHECK(cfg::get_int_or(a, "max_seq_len", p.num_codebooks + 1, aw) >= p.num_codebooks, aw,
             ": max_seq_len below num_codebooks");

    c.semantic_begin = static_cast<int32_t>(cfg::get_int(j, "semantic_start_token_id", where));
    const int64_t end = cfg::get_int(j, "semantic_end_token_id", where);
    c.semantic_codes = end - c.semantic_begin + 1;
    const std::vector<int32_t> eos = cfg::get_int_list(j, "eos_token_id", where);
    XS_CHECK(eos.size() == 1, where, ": one eos_token_id (<|im_end|>) expected, got ", eos.size());
    c.im_end = eos[0];
    c.rope_rotate_half = cfg::get_bool_or(j, "xs_rope_rotate_half", false, where);
    q.rope_interleaved = !c.rope_rotate_half;

    const CodecConfig& k = c.codec;
    XS_CHECK(c.semantic_codes == p.codebook_size && p.codebook_size == k.semantic_codes, where, ": ", c.semantic_codes,
             " semantic tokens, a predictor table of ", p.codebook_size, " and a codec of ", k.semantic_codes,
             " semantic codes: they must agree");
    XS_CHECK(p.num_codebooks == 1 + k.residual_codebooks, aw, ": num_codebooks ", p.num_codebooks,
             " is not the codec's semantic codebook and its ", k.residual_codebooks, " residual ones");
    XS_CHECK(c.semantic_begin > 0 && end < q.vocab_size && c.im_end >= 0 && c.im_end < q.vocab_size &&
                 (c.im_end < c.semantic_begin || c.im_end > end),
             where, ": semantic tokens ", c.semantic_begin, "..", end, " and eos ", c.im_end, " in a vocabulary of ",
             q.vocab_size);
    return c;
}

}  // namespace xs::fish_s2

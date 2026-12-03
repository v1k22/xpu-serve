// Fish Audio S2 Pro's config.json (fishaudio/s2-pro, fish_qwen3_omni): the backbone, the code predictor and the speech
// tokens read, every variant the model code does not implement refused by name, a GGUF import's rotate-half RoPE, and
// the codec's receptive field the runtime's windows are sized by.

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>

#include "models/fish_s2/fish_s2.h"
#include "util/error.h"

namespace {

nlohmann::json release_config() {
    return nlohmann::json::parse(R"({
  "audio_decoder_config": {"attention_o_bias": false, "attention_qk_norm": false, "attention_qkv_bias": false,
    "audio_hidden_dim": 5120, "dim": 2560, "dropout": 0.0, "head_dim": 128, "intermediate_size": 9728,
    "max_seq_len": 11, "model_type": "fish_qwen3_audio_decoder", "n_head": 32, "n_layer": 4, "n_local_heads": 8,
    "norm_eps": 1e-06, "num_codebooks": 10, "rope_base": 1000000, "text_dim": 2560, "tie_word_embeddings": false,
    "use_moe": false, "vocab_size": 4096},
  "audio_pad_token_id": 151677, "dtype": "bfloat16", "eos_token_id": 151645, "model_type": "fish_qwen3_omni",
  "pad_token_id": 151669, "semantic_end_token_id": 155773, "semantic_start_token_id": 151678,
  "text_config": {"attention_o_bias": false, "attention_qk_norm": true, "attention_qkv_bias": false, "dim": 2560,
    "head_dim": 128, "intermediate_size": 9728, "max_seq_len": 32768, "model_type": "fish_qwen3", "n_head": 32,
    "n_layer": 36, "n_local_heads": 8, "norm_eps": 1e-06, "rope_base": 1000000, "tie_word_embeddings": true,
    "use_moe": false, "vocab_size": 155776}
})");
}

void refused(nlohmann::json j, const std::string& words) {
    CAPTURE(words);
    CHECK_THROWS_WITH_AS(xs::fish_s2::parse_config(j, "config.json"), doctest::Contains(words), xs::Error);
}

}  // namespace

TEST_SUITE("fish_s2 config") {
    TEST_CASE("fishaudio/s2-pro: a Qwen3 backbone, a 4-layer code predictor, 4096 semantic tokens") {
        const xs::fish_s2::Config c = xs::fish_s2::parse_config(release_config(), "config.json");
        CHECK(c.text.num_layers == 36);
        CHECK(c.text.hidden_size == 2560);
        CHECK(c.text.num_kv_heads == 8);
        CHECK(c.text.rope_interleaved);  // the release rotates pairs of adjacent channels
        CHECK(c.predictor.num_layers == 4);
        CHECK(c.predictor.num_codebooks == 10);
        CHECK(c.predictor.codebook_size == 4096);
        CHECK(c.semantic_begin == 151678);
        CHECK(c.semantic_codes == 4096);
        CHECK(c.im_end == 151645);
        CHECK_FALSE(c.rope_rotate_half);
        CHECK(c.codec.samples_per_frame() == 2048);
        CHECK(c.codec.hop() == 512);
        // The decoder's causal layers read 18730 samples back: 9.15 frames, ten whole ones.
        CHECK(xs::fish_s2::codec_receptive_rows(c.codec) == 10);

        nlohmann::json gguf = release_config();
        gguf["xs_rope_rotate_half"] = true;
        const xs::fish_s2::Config g = xs::fish_s2::parse_config(gguf, "config.json");
        CHECK(g.rope_rotate_half);
        CHECK_FALSE(g.text.rope_interleaved);
    }

    TEST_CASE("variants the model code does not implement are refused by name") {
        nlohmann::json j = release_config();
        j["model_type"] = "fish_omni";
        refused(j, "fish_qwen3_omni");
        j = release_config();
        j["text_config"]["use_moe"] = true;
        refused(j, "use_moe");
        j = release_config();
        j["text_config"]["attention_qkv_bias"] = true;
        refused(j, "attention_qkv_bias");
        j = release_config();
        j["text_config"]["tie_word_embeddings"] = false;
        refused(j, "tie_word_embeddings");
        j = release_config();
        j["audio_decoder_config"]["attention_qk_norm"] = true;
        refused(j, "attention_qk_norm");
        j = release_config();
        j["audio_decoder_config"]["dim"] = 1024;
        refused(j, "fast_project_in");
        j = release_config();
        j["semantic_end_token_id"] = 155000;
        refused(j, "must agree");
        j = release_config();
        j["audio_decoder_config"]["num_codebooks"] = 8;
        refused(j, "residual ones");
        j = release_config();
        j["eos_token_id"] = nlohmann::json::array({151645, 151643});
        refused(j, "one eos_token_id");
    }
}

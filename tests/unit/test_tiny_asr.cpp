#include <doctest/doctest.h>

#include <cmath>
#include <vector>

#include "hub/select.h"
#include "models/tiny_asr/tiny_asr.h"

namespace {

nlohmann::json make_zipformer_config() {
    return nlohmann::json{
        {"format", "TZF3"},
        {"architecture", "zipformer"},
        {"runtime_config",
         {
             {"shared", 32},
             {"lang_size", 4},
             {"n_langs", 3},
             {"vocab", 44},
             {"pos_dim", 48},
             {"decoder_dim", 512},
             {"joiner_dim", 512},
             {"context", 2},
             {"blank", 0},
             {"n_stacks", 2},
             {"num_encoder_layers.0", 2},
             {"num_encoder_layers.1", 2},
             {"downsampling_factor.0", 1},
             {"downsampling_factor.1", 2},
             {"encoder_dim.0", 192},
             {"encoder_dim.1", 256},
             {"num_heads.0", 4},
             {"num_heads.1", 4},
             {"query_head_dim.0", 32},
             {"query_head_dim.1", 32},
             {"value_head_dim.0", 12},
             {"value_head_dim.1", 12},
             {"pos_head_dim.0", 4},
             {"pos_head_dim.1", 4},
             {"cnn_module_kernel.0", 31},
             {"cnn_module_kernel.1", 15},
         }},
        {"text_config",
         {
             {"lang.0", "en"},
             {"lang.1", "ru"},
             {"lang.2", "uk"},
             {"lang.2.own", "ґҐ"},
         }},
    };
}

nlohmann::json make_tokens_44() {
    nlohmann::json arr = nlohmann::json::array();
    arr.push_back("<blk>");
    arr.push_back("<sos/eos>");
    arr.push_back("<unk>");
    arr.push_back("\xE2\x96\x81");
    for (int i = 4; i < 32; ++i) arr.push_back(".");
    arr.push_back("\xE2\x96\x81hello");  // 32 (en)
    arr.push_back("\xE2\x96\x81world");  // 33 (en)
    arr.push_back("!");                  // 34 (en)
    arr.push_back("\xE2\x96\x81ґ");      // 35 (en block, contains uk-own char)
    arr.push_back("\xE2\x96\x81привет"); // 36 (ru)
    arr.push_back("\xE2\x96\x81мир");    // 37 (ru)
    arr.push_back("ru2");                // 38
    arr.push_back("ru3");                // 39
    arr.push_back("\xE2\x96\x81привіт"); // 40 (uk)
    arr.push_back("\xE2\x96\x81ґрунт");  // 41 (uk)
    arr.push_back("uk2");                // 42
    arr.push_back("uk3");                // 43
    return arr;
}

}  // namespace

TEST_CASE("tiny_asr: config parsing and per-language token filtering") {
    const auto cfg = xs::tiny_asr::parse_config(make_zipformer_config(), make_tokens_44());
    CHECK(cfg.arch == xs::tiny_asr::Arch::Zipformer);
    CHECK(cfg.n_stacks == 2);
    CHECK(cfg.d0() == 192);
    CHECK(cfg.enc_dim() == 256);
    CHECK(cfg.langs.size() == 3);
    CHECK(xs::tiny_asr::resolve_language(cfg, "") == 0);
    CHECK(xs::tiny_asr::resolve_language(cfg, "English") == 0);
    CHECK(xs::tiny_asr::resolve_language(cfg, "ru") == 1);
    CHECK(xs::tiny_asr::resolve_language(cfg, "uk") == 2);
    CHECK_THROWS(xs::tiny_asr::resolve_language(cfg, "fr"));

    // Token 35 contains 'ґ' (uk.own) so en (lang 0) and ru (lang 1) must exclude it, while uk (lang 2) keeps it.
    const auto has = [](const std::vector<int32_t>& ids, int32_t id) {
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    CHECK(has(cfg.langs[0].allowed_ids, 0));
    CHECK(has(cfg.langs[0].allowed_ids, 32));
    CHECK_FALSE(has(cfg.langs[0].allowed_ids, 35));
    CHECK_FALSE(has(cfg.langs[0].allowed_ids, 36));
    CHECK(has(cfg.langs[1].allowed_ids, 36));
    CHECK_FALSE(has(cfg.langs[1].allowed_ids, 35));
    CHECK(has(cfg.langs[2].allowed_ids, 35));
    CHECK(has(cfg.langs[2].allowed_ids, 41));
}

TEST_CASE("tiny_asr: kaldi fbank frame count and finite output") {
    std::vector<float> sine(16000);
    for (size_t i = 0; i < sine.size(); ++i) {
        sine[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    int64_t frames = 0;
    const std::vector<float> fb = xs::tiny_asr::extract_fbank(sine, &frames);
    CHECK(frames == 100);
    CHECK(fb.size() == static_cast<size_t>(frames * xs::tiny_asr::kMelBins));
    bool all_finite = true;
    for (float v : fb) all_finite = all_finite && std::isfinite(v);
    CHECK(all_finite);
}

TEST_CASE("tiny_asr: detokenize words and timestamps") {
    const auto cfg = xs::tiny_asr::parse_config(make_zipformer_config(), make_tokens_44());
    const std::vector<xs::tiny_asr::EmittedToken> toks = {
        {32, 12, -0.1f},  // ▁hello
        {33, 25, -0.2f},  // ▁world
        {34, 26, -0.05f}, // !
    };
    const auto seg = xs::tiny_asr::detokenize_segment(cfg, 0, toks, 0.0, 2.0);
    CHECK(seg.text == "hello world!");
    REQUIRE(seg.words.size() == 2);
    CHECK(seg.words[0].word == "hello");
    CHECK(seg.words[1].word == "world!");
    CHECK(seg.words[0].start < seg.words[0].end);
    CHECK(seg.words[1].start >= seg.words[0].end);
}

TEST_CASE("tiny_asr: hub select picks default and named language pack") {
    xs::hub::RepoListing l;
    l.repo = "TelegramMessenger/TinyASR";
    l.files = {
        {"checkpoints/manifest.json", 100, "", ""},
        {"checkpoints/float32/en-ru-uk/config.json", 100, "", ""},
        {"checkpoints/float32/en-ru-uk/tokens.json", 100, "", ""},
        {"checkpoints/float32/en-ru-uk/model.safetensors", 264000000, "", ""},
        {"checkpoints/float32/ja/config.json", 100, "", ""},
        {"checkpoints/float32/ja/tokens.json", 100, "", ""},
        {"checkpoints/float32/ja/model.dequantized.safetensors", 266000000, "", ""},
    };
    const auto def = xs::hub::select_files(l, xs::hub::parse_hub_spec("TelegramMessenger/TinyASR"),
                                           xs::hub::FileRole::Model);
    CHECK(def.subpath == "checkpoints/float32/en-ru-uk");
    CHECK(def.paths.size() == 3);

    const auto ja = xs::hub::select_files(l, xs::hub::parse_hub_spec("TelegramMessenger/TinyASR:ja"),
                                          xs::hub::FileRole::Model);
    CHECK(ja.subpath == "checkpoints/float32/ja");
    CHECK(ja.paths.size() == 3);
    CHECK_THROWS(xs::hub::select_files(l, xs::hub::parse_hub_spec("TelegramMessenger/TinyASR:nope"),
                                       xs::hub::FileRole::Model));
}

TEST_CASE("tiny_asr: zapformer config parsing with shared-only vocab") {
    const nlohmann::json zcfg = {
        {"format", "TZF7"},
        {"architecture", "zapformer"},
        {"runtime_config",
         {
             {"arch", 1},
             {"n_stacks", 2},
             {"output_downsampling_factor", 2},
             {"context", 6},
             {"dec_conv2_k", 4},
             {"n_langs", 2},
             {"shared", 8},
             {"lang_size", 0},
             {"first_block_all", 1},
             {"encoder_dim.0", 256},
             {"num_encoder_layers.0", 3},
             {"downsampling_factor.0", 1},
             {"num_heads.0", 4},
             {"query_head_dim.0", 48},
             {"value_head_dim.0", 64},
             {"pos_head_dim.0", 4},
             {"cnn_module_kernel.0", 31},
             {"encoder_dim.1", 512},
             {"num_encoder_layers.1", 12},
             {"downsampling_factor.1", 4},
             {"num_heads.1", 4},
             {"query_head_dim.1", 48},
             {"value_head_dim.1", 64},
             {"pos_head_dim.1", 4},
             {"cnn_module_kernel.1", 0},
         }},
        {"text_config",
         {
             {"arch", "zapformer"},
             {"lang.0", "ja"},
             {"lang.0.units", "char"},
             {"lang.1", "ja-Hira"},
         }},
    };
    const nlohmann::json toks = {"<blk>", "<sos/eos>", "<unk>", "\xE2\x96\x81", "あ", "い", "う", "。"};
    const auto cfg = xs::tiny_asr::parse_config(zcfg, toks);
    CHECK(cfg.arch == xs::tiny_asr::Arch::Zapformer);
    CHECK(cfg.d0() == 256);
    CHECK(cfg.enc_dim() == 512);
    CHECK(cfg.max_ds() == 4);
    CHECK(cfg.context_size == 6);
    CHECK(cfg.dec_conv2_k == 4);
    CHECK(cfg.langs[0].units == xs::tiny_asr::Units::Char);
    CHECK(cfg.langs[0].allowed_ids.size() == 8);
    CHECK(cfg.langs[1].allowed_ids.size() == 8);
}

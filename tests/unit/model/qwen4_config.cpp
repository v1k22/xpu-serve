// Qwen4 (qwen4_moe) in the qwen3_5 family: its config (Qwen/Qwen4-35B-A3B's text_config), what it refuses by name,
// and the n-gram embedding's hashing against transformers' (models/qwen4_moe/modeling_qwen4_moe.py).
#include <doctest/doctest.h>

#include <cstring>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>

#include "backend/backend_test_util.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_5/qwen4_ngram.h"
#include "quant/quant.h"
#include "util/error.h"

namespace {

using nlohmann::json;

// Qwen/Qwen4-35B-A3B's config.json, trimmed to what the parser reads.
json qwen4_config() {
    json t = {{"vocab_size", 248320},
              {"hidden_size", 2048},
              {"num_hidden_layers", 40},
              {"rms_norm_eps", 1e-6},
              {"max_position_embeddings", 1048576},
              {"num_attention_heads", 16},
              {"num_key_value_heads", 2},
              {"head_dim", 256},
              {"linear_num_key_heads", 16},
              {"linear_num_value_heads", 32},
              {"linear_key_head_dim", 128},
              {"linear_value_head_dim", 128},
              {"linear_conv_kernel_dim", 4},
              {"hidden_act", "silu"},
              {"output_gate_type", "sigmoid"},
              {"num_experts", 256},
              {"num_experts_per_tok", 8},
              {"moe_intermediate_size", 512},
              {"shared_expert_intermediate_size", 512},
              {"mtp_num_hidden_layers", 1},
              {"hc_count", 4},
              {"hc_lowrank", 256},
              {"ple_layer_ids", {2}},
              {"ple_embed_dim", 2048},
              {"ple_conv_kernel_size", 4},
              {"ngram_size", 3},
              {"heads_per_ngram", 8},
              {"ngram_vocab_size_base", 10000000},
              {"make_ngram_vocab_size_divisible_by", 512},
              {"split_ngram_parts", 128},
              {"indexer_n_heads", 4},
              {"indexer_kv_heads", 1},
              {"indexer_head_dim", 128},
              {"indexer_budget", 2048},
              {"indexer_compress_ratio", 4},
              {"eos_token_id", 248044},
              {"mamba_ssm_dtype", "float32"},
              {"model_type", "qwen4_moe_text"},
              {"rope_parameters",
               {{"mrope_interleaved", true},
                {"mrope_section", {11, 11, 10}},
                {"partial_rotary_factor", 0.25},
                {"rope_theta", 10000000},
                {"rope_type", "default"}}}};
    json types = json::array();
    for (int i = 0; i < 40; ++i)
        types.push_back((i + 1) % 4 == 0 ? "full_attention" : "linear_attention");
    t["layer_types"] = types;
    return {{"model_type", "qwen4_moe"}, {"text_config", t}};
}

}  // namespace

TEST_CASE("qwen4 config: Qwen4-35B-A3B's gated residual, n-gram embedding and sparse attention") {
    const xs::qwen3_5::Config c = xs::qwen3_5::parse_config(qwen4_config());
    CHECK(c.qwen4());
    CHECK(c.residual.streams == 4);
    CHECK(c.residual.rank == 256);
    CHECK_FALSE(c.final_norm);
    CHECK(c.linear_gate == xs::qwen3_5::LinearGate::Sigmoid);
    CHECK(c.ngram.layer == 1);  // ple_layer_ids is one-indexed
    CHECK(c.ngram.heads() == 16);
    CHECK(c.ngram.embed_dim == 2048);
    CHECK(c.ngram.eos == 248044);
    CHECK(c.ngram.seed == 1234);
    CHECK(c.qsa.heads == 4);
    CHECK(c.qsa.budget == 2048);
    CHECK(c.qsa.group == 4);
    CHECK(c.rotary_dim == 64);
    // transformers writes the sparse-attention layers as "indexed_attention".
    json saved = qwen4_config();
    saved["text_config"]["layer_types"][3] = "indexed_attention";
    CHECK(xs::qwen3_5::parse_config(saved).layer_kinds[3] == xs::qwen3_5::LayerKind::Full);
}

TEST_CASE("qwen4 config: its keys elsewhere, and what it does not implement, refused by name") {
    json other = qwen4_config();
    other["model_type"] = "qwen3_5_moe";
    other["text_config"]["model_type"] = "qwen3_5_moe_text";
    CHECK_THROWS_WITH_AS(xs::qwen3_5::parse_config(other), doctest::Contains("hc_count"), xs::Error);
    struct Case {
        const char* key;
        json value;
    };
    for (const Case& k : {Case{"ple_layer_ids", {2, 3}}, Case{"indexer_kv_heads", 2}, Case{"indexer_budget", 2047},
                          Case{"mamba_ssm_dtype", "bfloat16"}}) {
        CAPTURE(k.key);
        json config = qwen4_config();
        config["text_config"][k.key] = k.value;
        CHECK_THROWS_WITH_AS(xs::qwen3_5::parse_config(config), doctest::Contains(k.key), xs::Error);
    }
}

TEST_CASE("qwen4 config: the MTP head's settings in the release's spelling and transformers', refusals by name") {
    json release = qwen4_config();
    release["text_config"]["mtp"] = {{"hybrid", true},
                                     {"layer_types", {"full_attention"}},
                                     {"mtp_use_hidden_state_from_layer", nullptr},
                                     {"num_hidden_layers", 1},
                                     {"rope_theta", 10000000}};
    CHECK(xs::qwen3_5::parse_config(release).mtp_layers == 1);
    // transformers' Qwen4MoeTextConfig writes num_mtp_layers and mtp_layer_types (null without a head).
    json saved = qwen4_config();
    saved["text_config"].erase("mtp_num_hidden_layers");
    saved["text_config"]["num_mtp_layers"] = nullptr;
    saved["text_config"]["mtp_layer_types"] = nullptr;
    CHECK(xs::qwen3_5::parse_config(saved).mtp_layers == 0);
    saved["text_config"]["num_mtp_layers"] = 1;
    saved["text_config"]["mtp_layer_types"] = {"indexed_attention"};
    CHECK(xs::qwen3_5::parse_config(saved).mtp_layers == 1);
    struct Case {
        const char* key;
        json value;
        const char* error;
    };
    for (const Case& k : {Case{"hybrid", false, "hybrid"}, Case{"layer_types", {"linear_attention"}, "layer type"},
                          Case{"mtp_use_hidden_state_from_layer", 20, "mtp_use_hidden_state_from_layer"},
                          Case{"num_hidden_layers", 2, "num_hidden_layers"}, Case{"rope_theta", 10000, "rope_theta"},
                          Case{"share_lm_head", true, "share_lm_head"}}) {
        CAPTURE(k.key);
        json config = release;
        config["text_config"]["mtp"][k.key] = k.value;
        CHECK_THROWS_WITH_AS(xs::qwen3_5::parse_config(config), doctest::Contains(k.error), xs::Error);
    }
    saved["text_config"]["mtp_layer_types"] = {"linear_attention"};
    CHECK_THROWS_WITH_AS(xs::qwen3_5::parse_config(saved), doctest::Contains("mtp_layer_types"), xs::Error);
}

TEST_CASE("qwen4 n-gram hashing: transformers' constants and row ids, across an end-of-text and a history") {
    const xs::qwen3_5::Config c = xs::qwen3_5::parse_config(qwen4_config());
    const xs::qwen3_5::NgramHash hash(c.ngram, c.vocab_size);
    // transformers' _build_layer_multipliers(248320, 3, 0, 1234) and _find_nth_prime_after(9999999, h + 1).
    CHECK(hash.multipliers() == std::vector<int64_t>{23703573157769, 20109073645365, 8052911324071});
    CHECK(hash.head_sizes() == std::vector<int64_t>{10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
                                                    10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
                                                    10000261, 10000271, 10000303, 10000339});
    CHECK(hash.rows() == 160003584);  // per_layer_token_embd: 128 x 160,003,584 values
    // Qwen4MoeTextNGramEmbedding's ids of 9707 11 1879 <|endoftext|> 576 3437 13 at the start of a sequence.
    const std::vector<std::vector<int64_t>> want = {
        {3759915, 10772454, 21318655, 34880915, 41145073, 52748765, 67589494, 72350923, 87531061, 97761344, 107615620,
         117288475, 127746522, 135470464, 146917604, 150053842},
        {320016, 19666582, 25340825, 33572389, 43068975, 59758013, 65041150, 74974686, 85778204, 92765055, 101523920,
         113709963, 125313089, 138066346, 149137929, 154534283},
        {1493539, 13961334, 29850523, 39605645, 49650693, 51895832, 63703312, 76852533, 89714991, 98277137, 104443735,
         113326305, 121960922, 130454388, 147128418, 156109795},
        {2027728, 13371938, 25747361, 31717575, 45563674, 50551292, 69475066, 70531920, 81947796, 90294048, 100581766,
         115761041, 125879234, 136547379, 149237165, 159089301},
        {3545338, 11148696, 26469720, 35564938, 46892393, 57918549, 64064774, 71920032, 88919368, 97551206, 102919675,
         111200437, 129882869, 135515946, 141235294, 159682436},
        {9962668, 14397634, 21671340, 32689063, 44188844, 56607621, 61092978, 76439709, 83979017, 92077665, 104680601,
         118317561, 121986862, 137535104, 149132896, 159253721},
        {4778786, 13957380, 25016737, 31331681, 48092858, 59982890, 67019366, 76992087, 84845866, 96803239, 102953023,
         115095982, 121358509, 131802713, 148089662, 154239331}};
    const std::vector<int32_t> tokens = {9707, 11, 1879, 248044, 576, 3437, 13};
    const std::vector<int64_t> ids = hash.ids({}, tokens, 0);
    REQUIRE(ids.size() == want.size() * 16);
    for (size_t t = 0; t < want.size(); ++t) {
        CAPTURE(t);
        CHECK(std::vector<int64_t>(ids.begin() + static_cast<long>(t * 16),
                                   ids.begin() + static_cast<long>(t * 16 + 16)) == want[t]);
    }
    // A later step: the last two tokens with the five before them as history give the same rows.
    const std::vector<int64_t> later =
        hash.ids(std::span<const int32_t>(tokens).first(5), std::span<const int32_t>(tokens).subspan(5), 0);
    CHECK(later == std::vector<int64_t>(ids.begin() + 5 * 16, ids.end()));
}

TEST_CASE(
    "qwen4 n-gram table: a step's rows are the table's rows at its ids, read on one thread or many, bit for bit") {
    xs::qwen3_5::Ngram cfg;
    cfg.layer = 0;
    cfg.size = 3;
    cfg.heads_per_ngram = 2;
    cfg.embed_dim = 128;  // 4 heads of 32
    cfg.conv_kernel = 4;
    cfg.vocab_base = 50;
    cfg.divisible_by = 4;
    cfg.shards = 2;
    cfg.eos = 0;
    const int64_t vocab = 300, head_dim = 32;
    const xs::qwen3_5::NgramHash hash(cfg, vocab);
    REQUIRE(hash.rows() % 2 == 0);
    const int64_t shard_rows = hash.rows() / 2;
    const std::string prefix = "ple.";
    xs::test::MemoryWeights weights;
    xs::test::TensorRng rng(5);
    for (int s = 0; s < 2; ++s) {
        const xs::HostTensor f = rng.uniform(xs::DType::F32, {shard_rows, head_dim});
        weights.add_quantized(prefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight",
                              xs::quant::quantize(f.view(), xs::DType::Q8, 32));
    }
    const xs::qwen3_5::NgramTable table(cfg, vocab, weights, prefix);
    std::mt19937 pick(3);
    std::vector<int32_t> tokens(400), history = {7, 0, 12};
    for (int32_t& t : tokens)
        t = static_cast<int32_t>(pick() % (vocab - 1)) + 1;
    // a decode step, a verify, and a prefill whose 1,600 rows go to the pool
    for (const size_t n : {size_t{1}, size_t{3}, size_t{400}}) {
        CAPTURE(n);
        const std::span<const int32_t> step(tokens.data(), n);
        const xs::HostTensor rows = table.rows(history, step, 0);
        const std::vector<int64_t> ids = hash.ids(history, step, 0);
        REQUIRE(rows.shape() == xs::Dims{static_cast<int64_t>(n), cfg.embed_dim});
        std::vector<float> want(static_cast<size_t>(head_dim));
        int64_t differ = 0;
        for (size_t k = 0; k < ids.size(); ++k) {
            const xs::TensorView& shard =
                *weights.find(prefix + "ngram_embedding.shard_" + std::to_string(ids[k] / shard_rows) + ".weight");
            xs::quant::read_rows(shard, ids[k] % shard_rows, 1, want.data());
            differ += std::memcmp(rows.data<float>() + k * static_cast<size_t>(head_dim), want.data(),
                                  want.size() * sizeof(float)) != 0;
        }
        CHECK(differ == 0);
    }
}

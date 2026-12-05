// GGUF import of Qwen4 (qwen4exp) end to end, hermetically: a tiny qwen4exp GGUF written the way llama.cpp's converter
// writes one (tiny_qwen4_gguf.h), in two parts as unsloth publishes its quants (the n-gram table alone in the second),
// imports as the checkpoint its blocks decode to in the release's layout: config.json with its text_config (the
// gated residual's, the indexer's and the n-gram embedding's fields; the hash constants transformers derives from
// them, also as the release's int64 buffers), the Qwen4 tokenizer, every weight with the twin's values (the merged
// rows cut, the indexer's projection and the expert banks apart, the table one shard in its format), the same logits
// with sparse attention choosing among groups and greedy tokens on cpu-ref. Tensors a name map could exchange are
// planted; the table from a file of its own (--ple) replaces the file's; what the importer does not implement is
// refused by name.
#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "chat/chat_template.h"
#include "convert/gguf/gguf_import.h"
#include "convert/import_test_util.h"
#include "convert/real_gguf.h"
#include "convert/tiny_qwen4_gguf.h"
#include "engine/types.h"
#include "io/gguf.h"
#include "io/safetensors.h"
#include "models/model.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_5/qwen4_ngram.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/half.h"

using namespace xs;
namespace fs = std::filesystem;
using xs::test::GgufWriter;
using xs::test::has;
using xs::test::relative_gap;
using xs::test::TempDir;
using xs::test::values;

namespace {

// Longer than the indexer's budget (16 tokens) and a group, so that sparse attention drops groups; an end of text
// (265) in the middle, where the n-gram hashing starts over.
const std::vector<int32_t> kPrompt{3,  17,  42,  99, 5,   250, 7,  8,  64, 128, 260, 33,  71,  265, 9,   12,
                                   44, 101, 202, 19, 77,  88,  21, 13, 14, 15,  16,  150, 151, 152, 153, 154,
                                   40, 41,  42,  43, 200, 201, 66, 67, 68, 69,  70,  31,  32,  259, 258, 257};
const std::vector<int32_t> kSteps{11, 200, 1};

// The logits of a prefill of kPrompt and of one decode step per token of kSteps after it, on cpu-ref, each step given
// the tokens before it (the n-gram rows hash them), as the engine does; or with `greedy` tokens, each step fed the one
// before's most likely token: those tokens.
std::vector<std::vector<float>> run(const Model& model, int greedy = 0) {
    const auto session = make_cpu_ref_backend()->compile(model.graph(), model.weights(), xs::test::f32_session());
    std::vector<int32_t> history;
    std::vector<int32_t> feed = kPrompt;
    std::vector<std::vector<float>> out;
    const size_t steps = greedy > 0 ? static_cast<size_t>(greedy) : kSteps.size() + 1;
    for (size_t s = 0; s < steps; ++s) {
        const auto start = static_cast<int64_t>(history.size());
        const auto n = static_cast<int64_t>(feed.size());
        const size_t keep = std::min<size_t>(history.size(), static_cast<size_t>(model.token_history()));
        TensorMap inputs, outputs;
        model.prepare_step_inputs(std::span<const int32_t>(history).last(keep), feed, start,
                                  consecutive_positions(start, n), {}, inputs);
        session->run(inputs, outputs);
        const HostTensor& l = outputs.at("logits");
        out.emplace_back(l.data<float>(), l.data<float>() + l.numel());
        history.insert(history.end(), feed.begin(), feed.end());
        if (greedy > 0) {
            feed = {static_cast<int32_t>(std::max_element(out.back().begin(), out.back().end()) - out.back().begin())};
        } else if (s < kSteps.size()) {
            feed = {kSteps[s]};
        }
    }
    return out;
}

std::vector<std::vector<float>> step_logits(const Model& model) {
    return run(model);
}

// The greedy tokens after kPrompt.
std::vector<int32_t> greedy(const Model& model, int tokens) {
    std::vector<int32_t> out;
    for (const std::vector<float>& l : run(model, tokens))
        out.push_back(static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin()));
    return out;
}

// The tiny file in two parts under `dir`, imported into `dir`/`out` (with the table of `ple` when given).
gguf_import::ImportReport import_parts(const fs::path& dir, const GgufWriter& file, const std::string& out,
                                       const fs::path& ple = {}) {
    gguf_import::ImportOptions o;
    o.source = xs::test::write_tiny_qwen4_parts(file, (dir / ("tiny-" + out)).string());
    o.output = dir / out;
    o.ple = ple;
    return gguf_import::import_gguf(o);
}

// Rows [first, first + rows) of `v`'s values, a matrix of `cols` columns.
std::vector<float> rows_of(const std::vector<float>& v, int64_t cols, int64_t first, int64_t rows) {
    return {v.begin() + first * cols, v.begin() + (first + rows) * cols};
}

// Columns [first, first + n) of a [rows, cols] matrix's values.
std::vector<float> columns_of(const std::vector<float>& v, int64_t cols, int64_t first, int64_t n) {
    std::vector<float> out;
    for (size_t r = 0; r < v.size() / static_cast<size_t>(cols); ++r) {
        const auto at = v.begin() + static_cast<std::ptrdiff_t>(r) * cols + first;
        out.insert(out.end(), at, at + n);
    }
    return out;
}

std::vector<int64_t> int64_values(const TensorView& v) {
    REQUIRE(v.dtype == DType::I64);
    std::vector<int64_t> out(static_cast<size_t>(v.numel()));
    std::memcpy(out.data(), v.data, out.size() * sizeof(int64_t));
    return out;
}

nlohmann::json read_json(const fs::path& path) {
    return nlohmann::json::parse(std::ifstream(path));
}

// The tiny file with `change` applied, imported from its two parts into a fresh directory: the error it gives, or ""
// when it imports.
template <typename Change>
std::string refusal(const fs::path& dir, Change change) {
    GgufWriter w = xs::test::build_tiny_qwen4_gguf(dir / "src", 7);
    change(w);
    fs::remove_all(dir / "variant");
    try {
        import_parts(dir, w, "variant");
    } catch (const Error& e) {
        return e.what();
    }
    return "";
}

// A file of the n-gram table alone, as unsloth's engram/*.gguf_file are: the split numbering of a file of one part
// and the table, here BF16 of `rows` x 32 values.
fs::path write_table_file(const fs::path& path, int64_t rows, int64_t tensors_in_model) {
    GgufWriter t;
    t.u16("split.no", 0).u16("split.count", 1).i32("split.tensors.count", static_cast<int32_t>(tensors_in_model));
    std::string bytes;
    for (int64_t i = 0; i < rows * 32; ++i)
        bytes += xs::test::pod_bytes(f32_to_bf16(0.3f * std::sin(0.37f * static_cast<float>(i))));
    t.tensor("per_layer_token_embd.weight", {32, rows}, xs::test::kGgmlBF16, bytes);
    t.write(path);
    return path;
}

}  // namespace

TEST_SUITE("gguf import qwen4") {
    TEST_CASE("a tiny qwen4exp GGUF in two parts imports as the Qwen4 checkpoint its blocks decode to") {
        const TempDir work("xs_gguf_import_qwen4_test");
        const GgufWriter file = xs::test::build_tiny_qwen4_gguf(work.path, 7);
        const gguf_import::ImportReport report = import_parts(work.path, file, "pack");
        CHECK(report.architecture == "qwen4exp");
        CHECK(report.model_name == "Tiny Qwen4");
        const fs::path pack = work.path / "pack";

        // config.json in the release's layout: the stop token at the root, the n-gram hashing's end of text in
        // text_config, and the settings that derive the file's hash constants.
        const nlohmann::json config = read_json(pack / "config.json");
        CHECK(config["architectures"] == nlohmann::json::array({"Qwen4MoeForConditionalGeneration"}));
        CHECK(config["model_type"] == "qwen4_moe");
        CHECK(config["image_token_id"] == xs::test::tiny_qwen4_image_token());
        CHECK(config["eos_token_id"] == xs::test::tiny_eos());
        const nlohmann::json& t = config["text_config"];
        CHECK(t["model_type"] == "qwen4_moe_text");
        CHECK(t["eos_token_id"] == xs::test::tiny_qwen4_text_end());
        CHECK(t["hc_count"] == 4);
        CHECK(t["hc_lowrank"] == 32);
        CHECK(t["indexer_n_heads"] == 2);
        CHECK(t["indexer_head_dim"] == 8);
        CHECK(t["indexer_budget"] == 16);
        CHECK(t["indexer_compress_ratio"] == 4);
        CHECK(t["ple_layer_ids"] == nlohmann::json::array({2}));
        CHECK(t["ple_embed_dim"] == 128);
        CHECK(t["ngram_vocab_size_base"] == 53);
        CHECK(t["make_ngram_vocab_size_divisible_by"] == 256);
        CHECK(t["split_ngram_parts"] == 1);
        CHECK(t["output_gate_type"] == "sigmoid");
        CHECK(t["linear_value_head_order"] == "tiled");
        CHECK(t["mtp_num_hidden_layers"] == 1);
        const nlohmann::json twin_config = read_json(work.path / "twin" / "config.json");
        const qwen3_5::Config ours = qwen3_5::parse_config(config), theirs = qwen3_5::parse_config(twin_config);
        CHECK(ours.qwen4());
        CHECK(ours.layer_kinds == theirs.layer_kinds);
        CHECK(ours.residual.streams == theirs.residual.streams);
        CHECK(ours.residual.rank == theirs.residual.rank);
        CHECK(ours.qsa.heads == theirs.qsa.heads);
        CHECK(ours.qsa.budget == theirs.qsa.budget);
        CHECK(ours.ngram.layer == theirs.ngram.layer);
        CHECK(ours.ngram.eos == theirs.ngram.eos);
        CHECK(ours.rotary_dim == theirs.rotary_dim);
        const qwen3_5::NgramHash a(ours.ngram, ours.vocab_size), b(theirs.ngram, theirs.vocab_size);
        CHECK(a.multipliers() == b.multipliers());
        CHECK(a.head_sizes() == b.head_sizes());
        CHECK(a.head_offsets() == b.head_offsets());
        CHECK(a.rows() == b.rows());

        // The tokenizer: Qwen4's class, the release's tokenizer.json settings, every token as the twin's.
        const nlohmann::json tokenizer_config = read_json(pack / "tokenizer_config.json");
        CHECK(tokenizer_config["tokenizer_class"] == "Qwen4Tokenizer");
        CHECK(tokenizer_config["eos_token"] == "<|im_end|>");
        CHECK(tokenizer_config["pad_token"] == "<|endoftext|>");
        const nlohmann::json tokenizer = read_json(pack / "tokenizer.json");
        CHECK(tokenizer["normalizer"].is_null());
        CHECK(tokenizer["model"]["ignore_merges"] == true);
        const auto imported = tok::Tokenizer::load(pack), original = tok::Tokenizer::load(work.path / "twin");
        CHECK(xs::test::differing_tokens(*imported, *original) == 0);
        for (const char* text : {"the theory of the inn", "<|im_start|>user\nhi<|im_end|>", "<think>x</think> on"}) {
            CHECK(imported->encode(text, true) == original->encode(text, true));
            CHECK(imported->encode_ordinary(text) == original->encode_ordinary(text));
        }
        CHECK(chat::ChatTemplate::load(pack) != nullptr);  // tokenizer_class Qwen4Tokenizer: the reference's encoding

        // The table one shard in the file's format; the indexer's key rows too, its query rows BF16 as stored.
        const nlohmann::json manifest = read_json(pack / kPackManifest);
        CHECK(manifest["source"]["general.architecture"] == "qwen4exp");
        CHECK(manifest["source"]["name"] == "tiny-pack.gguf");
        const std::string E = "model.language_model.layers.1.ple.ple_embedding.";
        CHECK(manifest["tensors"][E + "ngram_embedding.weight"] ==
              nlohmann::json{{"format", "Q8_0"}, {"shape", {256, 32}}});
        const std::string I = "model.language_model.layers.3.self_attn.indexer.";
        CHECK(manifest["tensors"][I + "index_k_proj.weight"] == nlohmann::json{{"format", "Q8_0"}, {"shape", {8, 64}}});
        CHECK(manifest["tensors"]["mtp.fc.weight"]["shape"] == nlohmann::json{64, 128});

        // Every weight of the twin with the same values (value heads in the file's order), under its name or as the
        // pack keeps it: the fused banks, the indexer's projection, the MTP head's fc and the table's shards as the
        // file stores them.
        const auto model = load_model(pack);
        const auto twin = load_model(work.path / "twin");
        const WeightStore& w = model->weights();
        std::vector<std::string> expected;
        const auto beside = [](const std::string& name, const char* part) {
            return name.substr(0, name.rfind('.') + 1) + part;
        };
        for (const std::string& name : twin->weights().names()) {
            CAPTURE(name);
            const TensorView& v = twin->weights().get(name);
            if (name.ends_with("experts.gate_up_proj")) {
                const std::string gate = beside(name, "gate_proj"), up = beside(name, "up_proj");
                expected.insert(expected.end(), {gate, up});
                const std::vector<float> g = values(w.get(gate)), u = values(w.get(up)), fused = values(v);
                const int64_t half = 32 * 64;
                for (int64_t e = 0; e < 8; ++e) {
                    CHECK(rows_of(fused, half, 2 * e, 1) == rows_of(g, half, e, 1));
                    CHECK(rows_of(fused, half, 2 * e + 1, 1) == rows_of(u, half, e, 1));
                }
            } else if (name.ends_with("index_qk_proj.weight")) {
                const std::string at = name.substr(0, name.size() - std::string("index_qk_proj.weight").size());
                expected.insert(expected.end(), {at + "index_q_proj.weight", at + "index_k_proj.weight"});
                std::vector<float> joined = values(w.get(at + "index_q_proj.weight"));
                const std::vector<float> key_rows = values(w.get(at + "index_k_proj.weight"));
                joined.insert(joined.end(), key_rows.begin(), key_rows.end());
                CHECK(joined == values(v));
            } else if (name.starts_with("mtp.fc_")) {
                if (name == "mtp.fc_embedding.weight") expected.push_back("mtp.fc.weight");
                const std::vector<float> fc = values(w.get("mtp.fc.weight"));
                CHECK(columns_of(fc, 128, name == "mtp.fc_embedding.weight" ? 0 : 64, 64) == values(v));
            } else if (name.find("ngram_embedding.shard_") != std::string::npos) {
                if (name.find("shard_0") != std::string::npos) expected.push_back(E + "ngram_embedding.weight");
                const int64_t shard = name.find("shard_0") != std::string::npos ? 0 : 1;
                CHECK(rows_of(values(w.get(E + "ngram_embedding.weight")), 32, 128 * shard, 128) == values(v));
            } else if (v.dtype == DType::I64) {
                expected.push_back(name);
                CHECK(int64_values(w.get(name)) == int64_values(v));
            } else {
                expected.push_back(name);
                REQUIRE(w.contains(name));
                REQUIRE(w.get(name).shape == v.shape);
                CHECK(xs::test::qwen4_grouped_values(name, w.get(name)) == values(v));
            }
        }
        std::sort(expected.begin(), expected.end());
        CHECK(w.names() == expected);
        CHECK(model->host_tables() == std::vector<std::string>{E + "ngram_embedding.weight"});
        CHECK(model->info().stop_token_ids == twin->info().stop_token_ids);
        CHECK(model->info().dialect == "qwen4");

        // The same logits, sparse attention choosing among groups and the n-gram rows read from the table.
        const auto reference = step_logits(*twin);
        const double gap = relative_gap(step_logits(*model), reference);
        MESSAGE("imported pack against its twin: largest logit difference " << gap << " of the largest logit");
        CHECK(gap < 1e-6);
        CHECK(greedy(*model, 8) == greedy(*twin, 8));
        // The MTP head drafts alike: its input projection whole (mtp.fc, the file's eh_proj) and the twin's two.
        const LoadOptions spec{.speculation = true, .draft_shortlist = 0};
        const xs::test::Drafts drafted = xs::test::drafts(*load_model(pack, spec), kPrompt);
        const xs::test::Drafts twin_drafts = xs::test::drafts(*load_model(work.path / "twin", spec), kPrompt);
        MESSAGE("drafts: " << drafted.tokens[0] << " " << drafted.tokens[1] << " " << drafted.tokens[2]);
        CHECK(relative_gap({drafted.logits}, {twin_drafts.logits}) < 1e-6);
        CHECK(drafted.tokens == twin_drafts.tokens);
        // The prompt is long enough for the indexer's choice to matter: the twin read as causal attention differs.
        LoadOptions dense;
        dense.max_context = 19;
        MESSAGE("dense vs sparse: " << relative_gap(step_logits(*load_model(work.path / "twin", dense)), reference));

        // Planted: the same pack read in Hugging Face's head order is another model.
        fs::create_directories(work.path / "grouped");
        for (const auto& e : fs::directory_iterator(pack))
            fs::copy_file(e.path(), work.path / "grouped" / e.path().filename());
        nlohmann::json grouped = config;
        grouped["text_config"].erase("linear_value_head_order");
        std::ofstream(work.path / "grouped" / "config.json") << grouped.dump(1);
        CHECK(relative_gap(step_logits(*load_model(work.path / "grouped")), reference) > 1e-2);
    }

    TEST_CASE("planted: a qwen4exp file whose tensors of one shape are exchanged is another model") {
        const TempDir work("xs_gguf_import_qwen4_swap_test");
        const GgufWriter right = xs::test::build_tiny_qwen4_gguf(work.path, 7);
        const auto twin = load_model(work.path / "twin");
        const auto reference = step_logits(*twin);
        // The file with `a` and `b` under each other's name, imported: the gap of its logits from the twin's.
        int variants = 0;
        const auto exchanged = [&](const std::string& a, const std::string& b) {
            GgufWriter w = right;
            w.swap_tensors(a, b);
            const std::string out = "swap" + std::to_string(variants++);
            import_parts(work.path, w, out);
            return relative_gap(step_logits(*load_model(work.path / out)), reference);
        };
        CHECK(exchanged("none", "none") < 1e-6);
        for (const auto& [first, second] :
             {std::pair{"blk.0.hc_attn_norm.weight", "blk.0.hc_ffn_norm.weight"},
              std::pair{"blk.0.hc_attn_up.weight", "blk.0.hc_ffn_up.weight"},
              std::pair{"blk.1.hc_attn_down_inject.weight", "blk.1.hc_ffn_down_inject.weight"},
              std::pair{"blk.2.hc_attn_inject.weight", "blk.2.hc_ffn_inject.weight"},
              // (norm_key and norm_query weigh the two sides of one dot product: exchanged, they give it again.)
              std::pair{"blk.1.ple_norm_query.weight", "blk.1.ple_norm_conv.weight"},
              std::pair{"blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight"},
              std::pair{"blk.3.indexer.q_norm.weight", "blk.3.indexer.k_norm.weight"},
              std::pair{"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"},
              std::pair{"blk.2.ssm_beta.weight", "blk.2.ssm_alpha.weight"},
              std::pair{"output_hc_down.weight", "blk.3.hc_ffn_down_inject.weight"}}) {
            const std::string a = first, b = second;
            CAPTURE(a);
            CAPTURE(b);
            // A pair of other shapes is refused instead.
            std::string error;
            double gap = 0.0;
            try {
                gap = exchanged(a, b);
            } catch (const Error& e) {
                error = e.what();
            }
            if (!error.empty()) {
                CHECK(has(error, "has shape"));
                continue;
            }
            MESSAGE(a << " <-> " << b << ": " << gap);
            CHECK(gap > 1e-3);
        }
    }

    TEST_CASE("qwen4exp: the n-gram table from a file of its own (--ple) in place of the file's") {
        const TempDir work("xs_gguf_import_qwen4_ple_test");
        const GgufWriter file = xs::test::build_tiny_qwen4_gguf(work.path, 7);
        const fs::path table = write_table_file(work.path / "engram-BF16.gguf_file", 256, 106);
        import_parts(work.path, file, "pack", table);
        const nlohmann::json manifest = read_json(work.path / "pack" / kPackManifest);
        CHECK(manifest["source"]["ple"] == "engram-BF16.gguf_file");
        const std::string E = "model.language_model.layers.1.ple.ple_embedding.";
        CHECK_FALSE(manifest["tensors"].contains(E + "ngram_embedding.weight"));
        const auto model = load_model(work.path / "pack");
        const TensorView& v = model->weights().get(E + "ngram_embedding.weight");
        CHECK(v.dtype == DType::BF16);
        CHECK(v.shape == Dims{256, 32});
        const gguf::File engram(table);
        CHECK(std::memcmp(v.data, engram.tensors().front().data, engram.tensors().front().nbytes) == 0);
        // The rest is the file's: the same pack but the table.
        import_parts(work.path, file, "plain");
        const auto plain = load_model(work.path / "plain");
        for (const std::string& name : plain->weights().names()) {
            if (name == E + "ngram_embedding.weight") continue;
            CAPTURE(name);
            const TensorView &x = plain->weights().get(name), &y = model->weights().get(name);
            REQUIRE(x.nbytes() == y.nbytes());
            CHECK(std::memcmp(x.data, y.data, x.nbytes()) == 0);
        }
        CHECK(relative_gap(step_logits(*model), step_logits(*plain)) > 1e-3);

        // Refused by name: a table of another shape, a file of more than the table, a model whose import reads none.
        const auto refused = [&](const fs::path& ple, const std::string& source = {}) {
            fs::remove_all(work.path / "refused");
            try {
                if (source.empty()) {
                    import_parts(work.path, file, "refused", ple);
                } else {
                    gguf_import::ImportOptions o;
                    o.source = source;
                    o.output = work.path / "refused";
                    o.ple = ple;
                    gguf_import::import_gguf(o);
                }
            } catch (const Error& e) {
                return std::string(e.what());
            }
            return std::string();
        };
        CHECK(has(refused(write_table_file(work.path / "small.gguf_file", 128, 106)),
                  "qwen4exp: --ple: 'small.gguf_file' holds a table of shape [128, 32]; the model's is [256, 32]"));
        GgufWriter two;
        two.f32_tensor("per_layer_token_embd.weight", {32, 256}, std::vector<float>(256 * 32))
            .f32_tensor("token_embd.weight", {64, 288}, std::vector<float>(288 * 64));
        two.write(work.path / "two.gguf");
        CHECK(has(refused(work.path / "two.gguf"), "'two.gguf' holds 2 tensors"));
        xs::test::build_tiny_gguf(work.path / "qwen35", 11).write(work.path / "qwen35.gguf");
        CHECK(has(refused(table, (work.path / "qwen35.gguf").string()),
                  "qwen35: a table from a file of its own (--ple) is not supported for this architecture"));
    }

    TEST_CASE("qwen4exp: refusals name what is wrong") {
        const TempDir work("xs_gguf_import_qwen4_refusal_test");
        using W = GgufWriter;
        const auto refused = [&](auto change) { return refusal(work.path, change); };
        const auto zeros = [](W& w, const char* name, std::vector<int64_t> dims) {
            int64_t n = 1;
            for (const int64_t d : dims)
                n *= d;
            w.drop_tensor(name).f32_tensor(name, std::move(dims), std::vector<float>(static_cast<size_t>(n)));
        };
        const auto u64s = [](W& w, const char* key, std::vector<int64_t> v) {
            w.drop_value(key).array(key, gguf::ValueType::U64, v.size(), xs::test::u64_array(v));
        };
        CHECK(refused([](W&) {}).empty());

        // Metadata: a key the importer does not know, one it needs, settings the model code does not implement.
        CHECK(has(refused([](W& w) { w.f32("qwen4exp.expert_weights_scale", 2.0f); }),
                  "qwen4exp: metadata 'qwen4exp.expert_weights_scale' is not read by this importer"));
        CHECK(has(refused([](W& w) { w.drop_value("qwen4exp.hyper_connection.low_rank"); }),
                  "has no metadata 'qwen4exp.hyper_connection.low_rank'"));
        CHECK(has(refused([](W& w) {
                      w.drop_value("qwen4exp.hyper_connection.count").u32("qwen4exp.hyper_connection.count", 1);
                  }),
                  "qwen4exp: hyper_connection.count 1"));
        CHECK(has(refused([](W& w) { w.drop_value("qwen4exp.expert_count"); }),
                  "qwen4exp: the file has no qwen4exp.expert_count: a Qwen4 without experts is not supported"));
        CHECK(has(refused([](W& w) {
                      w.drop_value("qwen4exp.attention.compress_ratios")
                          .i32s("qwen4exp.attention.compress_ratios", {0, 0, 0, 4, 8});
                  }),
                  "is not one ratio for every full-attention block and 0 for linear attention"));
        CHECK(has(refused([](W& w) {
                      w.drop_value("qwen4exp.attention.indexer.top_k").u32("qwen4exp.attention.indexer.top_k", 18);
                  }),
                  "attention.indexer.top_k 18 is not a whole number of groups of 4"));
        CHECK(has(refused([](W& w) { w.drop_value("qwen4exp.ple.layers").i32s("qwen4exp.ple.layers", {1, 2}); }),
                  "qwen4exp.ple.layers lists 2 layers; one n-gram embedding is supported"));
        CHECK(has(refused([](W& w) { w.drop_value("qwen4exp.ple.layers"); }), "without qwen4exp.ple.layers"));
        // Hash constants transformers would not derive: another seed's multipliers, primes that do not follow.
        CHECK(has(refused([&](W& w) { u64s(w, "qwen4exp.ple.layer_multipliers", {3, 5, 7}); }),
                  "qwen4exp.ple.layer_multipliers [3, 5, 7] are not the multipliers for seed 1234 and 288 tokens"));
        CHECK(has(refused([&](W& w) { u64s(w, "qwen4exp.ple.head_vocab_sizes", {53, 61, 59, 67}); }),
                  "qwen4exp.ple.head_vocab_sizes [53, 61, 59, 67] are not the primes from 53 on"));
        CHECK(has(refused([&](W& w) { u64s(w, "qwen4exp.ple.head_offsets", {0, 53, 112, 200}); }),
                  "qwen4exp.ple.head_offsets [0, 53, 112, 200] are not the heads' first rows side by side"));
        CHECK(has(refused([&](W& w) { u64s(w, "qwen4exp.ple.head_offsets", {0, 53}); }),
                  "qwen4exp.ple.head_offsets has 2 entries, expected 4"));
        CHECK(has(refused([&](W& w) { zeros(w, "per_layer_token_embd.weight", {32, 384}); }),
                  "per_layer_token_embd.weight has 384 rows; the n-gram heads hold 240"));

        // Tensors: a merged tensor beside its parts, one of another shape, one missing, one the layout does not know.
        CHECK(has(refused([&](W& w) { zeros(w, "blk.0.hc_attn_down.weight", {256, 32}); }),
                  "'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight' comes from "
                  "more than one tensor of the file"));
        CHECK(has(refused([&](W& w) { zeros(w, "blk.3.indexer.k_proj.weight", {64, 16}); }),
                  "tensor 'blk.3.indexer.k_proj.weight' has shape [16, 64]; the metadata gives [8, 64]"));
        CHECK(has(refused([](W& w) { w.drop_tensor("blk.1.ple_norm_conv.weight"); }),
                  "the file has no tensor for 'model.language_model.layers.1.ple.norm_conv.weight' (block 1, linear "
                  "attention with the n-gram embedding)"));
        CHECK(has(refused([](W& w) { w.drop_tensor("blk.4.nextn.eh_proj.weight"); }),
                  "the file has no tensor for 'mtp.fc.weight' (block 4, the MTP head)"));
        CHECK(has(refused([&](W& w) { zeros(w, "blk.0.ffn_gate_up_exps.weight", {64, 64, 8}); }),
                  "tensor 'blk.0.ffn_gate_up_exps.weight' has no counterpart in block 0 (linear attention)"));
        CHECK(has(refused([&](W& w) { zeros(w, "blk.0.ple_key.weight", {128, 256}); }),
                  "tensor 'blk.0.ple_key.weight' has no counterpart in block 0 (linear attention)"));
        CHECK(has(refused([&](W& w) { zeros(w, "per_layer_token_embd.scale", {1}); }),
                  "tensor 'per_layer_token_embd.scale' has no counterpart in the model"));
        // The table's part missing: the reader names it.
        GgufWriter whole = xs::test::build_tiny_qwen4_gguf(work.path / "src", 7);
        const fs::path first = xs::test::write_tiny_qwen4_parts(whole, (work.path / "lost").string());
        fs::remove(gguf::split_path((work.path / "lost").string(), 2, 2));
        std::string error;
        try {
            xs::test::import_into(first, work.path / "lost-pack");
        } catch (const Error& e) {
            error = e.what();
        }
        CHECK(has(error, "part 2, "));
        CHECK(has(error, "is missing"));
    }
}

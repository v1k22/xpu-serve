// A real qwen4exp GGUF (XS_GGUF_FILE: one of unsloth/Qwen4-35B-A3B-GGUF's quants, by its first part) against the
// release it was converted from (XS_QWEN4_DIR: Qwen/Qwen4-35B-A3B; its config.json and tokenizer-compat/, and with
// XS_QWEN4_WEIGHTS=1 its weights). The tokenizer written from the file is the release's tokenizer-compat/ copy token by
// token and passes Qwen4's parity cases, with its chat encoding; config.json gives the model code what the release's
// does (the n-gram hashing's constants included); with the weights, every tensor the import makes from the file is
// the release's within its format's rounding (relative RMS error per tensor, worst and mean by format), and the hash
// constants' buffers are the release's. The pack's logits: model_parity.cpp on the imported pack. Each case skips
// unless XS_GGUF_FILE is a qwen4exp file and XS_QWEN4_DIR is set.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "chat/chat_template.h"
#include "convert/gguf/architecture.h"
#include "convert/real_gguf.h"
#include "io/gguf.h"
#include "io/safetensors.h"
#include "model/tiny_checkpoints.h"
#include "models/config_util.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_5/qwen4_ngram.h"
#include "quant/quant.h"
#include "tokenizer/parity_cases.h"
#include "tokenizer/tokenizer.h"
#include "util/parallel.h"

using namespace xs;
namespace fs = std::filesystem;
using xs::test::TempDir;

namespace {

std::optional<xs::test::RealGguf> real_file() {
    return xs::test::real_gguf("XS_QWEN4_DIR", "qwen4exp");
}

bool with_weights() {
    const char* w = std::getenv("XS_QWEN4_WEIGHTS");
    return w != nullptr && std::string(w) == "1";
}

// What one pack tensor is in the release: rows of a tensor of its own name, or of the tensor the import keeps apart.
// `rows(first, count, out)` gives the release's values of the pack tensor's rows [first, first + count), in the pack
// tensor's order.
struct Reference {
    std::function<void(int64_t, int64_t, float*)> rows;
};

class Release {
public:
    Release(const fs::path& dir, const qwen3_5::Config& c) : weights_(SafetensorsWeights::open_dir(dir)), c_(c) {
        const std::string table = "model.language_model.layers." + std::to_string(c.ngram.layer) +
                                  ".ple.ple_embedding.ngram_embedding.shard_0.weight";
        shard_rows_ = weights_->get(table).shape[0];
    }
    const WeightStore& weights() const { return *weights_; }

    // The release's values of the pack tensor `name` (of `shape`), by rows.
    Reference reference(const std::string& name, const Dims& shape) const {
        const auto rows_of = [this](const std::string& n) {
            return [this, n](int64_t first, int64_t count, float* out) {
                quant::read_rows(weights_->get(n), first, count, out);
            };
        };
        const auto ends = [&](std::string_view tail) { return name.ends_with(tail); };
        const auto stem = [&](std::string_view tail) { return name.substr(0, name.size() - tail.size()); };
        if (ends("experts.gate_proj") || ends("experts.up_proj")) {
            const std::string bank = stem(ends("gate_proj") ? "gate_proj" : "up_proj") + "gate_up_proj";
            const int64_t inter = shape[1], skip = ends("gate_proj") ? 0 : inter;
            return {[this, bank, inter, skip](int64_t first, int64_t count, float* out) {
                for (int64_t r = first; r < first + count; ++r) {
                    const int64_t e = r / inter, i = r % inter;
                    quant::read_rows(weights_->get(bank), e * 2 * inter + skip + i, 1, out + (r - first) * cols(bank));
                }
            }};
        }
        if (ends("index_q_proj.weight") || ends("index_k_proj.weight")) {
            const bool key = ends("index_k_proj.weight");
            const std::string joined = stem("index_q_proj.weight") + "index_qk_proj.weight";
            const int64_t skip = key ? c_.qsa.heads * c_.qsa.head_dim : 0;
            return {[this, joined, skip](int64_t first, int64_t count, float* out) {
                quant::read_rows(weights_->get(joined), skip + first, count, out);
            }};
        }
        if (name == "mtp.fc.weight") {
            const int64_t h = c_.hidden_size;
            return {[this, h](int64_t first, int64_t count, float* out) {
                std::vector<float> e(static_cast<size_t>(h)), x(static_cast<size_t>(h));
                for (int64_t r = first; r < first + count; ++r) {
                    quant::read_rows(weights_->get("mtp.fc_embedding.weight"), r, 1, e.data());
                    quant::read_rows(weights_->get("mtp.fc_hidden.weight"), r, 1, x.data());
                    float* row = out + (r - first) * 2 * h;
                    std::copy(e.begin(), e.end(), row);
                    std::copy(x.begin(), x.end(), row + h);
                }
            }};
        }
        if (ends("ngram_embedding.weight")) {
            const std::string shards = stem("weight");
            return {[this, shards](int64_t first, int64_t count, float* out) {
                const int64_t width = c_.ngram.embed_dim / c_.ngram.heads();
                for (int64_t r = first; r < first + count;) {
                    const int64_t s = r / shard_rows_, n = std::min(first + count, (s + 1) * shard_rows_) - r;
                    quant::read_rows(weights_->get(shards + "shard_" + std::to_string(s) + ".weight"),
                                     r - s * shard_rows_, n, out + (r - first) * width);
                    r += n;
                }
            }};
        }
        if (name.find(".linear_attn.") != std::string::npos) return linear_attention(name, shape);
        return {rows_of(name)};
    }

private:
    int64_t cols(const std::string& name) const { return weights_->get(name).shape.back(); }

    // A grouped head's index from its tiled one, heads of `hk` key heads with r value heads each.
    int64_t grouped(int64_t tiled) const {
        const int64_t hk = c_.linear_key_heads, r = c_.linear_value_heads / hk;
        return (tiled % hk) * r + tiled / hk;
    }

    // Linear attention's tensors indexed by value head, the file's tiled order read from the release's grouped one.
    Reference linear_attention(const std::string& name, const Dims& shape) const {
        const int64_t dv = c_.linear_value_dim, kw = 2 * c_.linear_key_heads * c_.linear_key_dim;
        const auto ends = [&](std::string_view tail) { return name.ends_with(tail); };
        int64_t first_row = -1, unit = 0;  // the value-head rows: from row first_row, `unit` rows a head
        if (ends("in_proj_qkv.weight") || ends("conv1d.weight")) first_row = kw, unit = dv;
        if (ends("in_proj_z.weight")) first_row = 0, unit = dv;
        if (ends("in_proj_a.weight") || ends("in_proj_b.weight") || ends("A_log") || ends("dt_bias")) {
            first_row = 0, unit = 1;
        }
        // Value heads along the columns: out_proj's, and A_log's and dt_bias's (one row).
        if (ends("out_proj.weight") || (shape.size() == 1 && unit == 1)) {
            const int64_t head = ends("out_proj.weight") ? dv : 1;
            return {[this, name, head](int64_t first, int64_t count, float* out) {
                const int64_t width = weights_->get(name).shape.back();
                std::vector<float> row(static_cast<size_t>(width));
                for (int64_t r = first; r < first + count; ++r) {
                    quant::read_rows(weights_->get(name), r, 1, row.data());
                    for (int64_t col = 0; col < width; ++col) {
                        out[(r - first) * width + col] =
                            row[static_cast<size_t>(grouped(col / head) * head + col % head)];
                    }
                }
            }};
        }
        if (first_row < 0) {
            return {[this, name](int64_t first, int64_t count, float* out) {
                quant::read_rows(weights_->get(name), first, count, out);
            }};
        }
        const int64_t width = shape.back();
        return {[this, name, first_row, unit, width](int64_t first, int64_t count, float* out) {
            for (int64_t r = first; r < first + count; ++r) {
                const int64_t src =
                    r < first_row ? r : first_row + grouped((r - first_row) / unit) * unit + (r - first_row) % unit;
                quant::read_rows(weights_->get(name), src, 1, out + (r - first) * width);
            }
        }};
    }

    std::unique_ptr<SafetensorsWeights> weights_;
    const qwen3_5::Config& c_;
    int64_t shard_rows_ = 0;
};

// Squared error and squared reference over a pack tensor's rows, and its largest difference.
struct Error2 {
    double error = 0.0, reference = 0.0, largest = 0.0;
    double relative() const { return reference > 0.0 ? std::sqrt(error / reference) : std::sqrt(error); }
};

}  // namespace

TEST_SUITE("gguf real file qwen4") {
    TEST_CASE("tokenizer parity: a real qwen4exp GGUF's tokenizer is the release's, with its chat encoding") {
        const auto real = real_file();
        if (!real) return;
        const TempDir work("xs_gguf_qwen4_real_tokenizer_test");
        const gguf::File file(real->gguf);
        xs::test::write_gguf_tokenizer(file, work.path);
        const auto imported = tok::Tokenizer::load(work.path);
        const auto original = tok::Tokenizer::load(real->hf);  // its tokenizer-compat/ copy
        CHECK(xs::test::differing_tokens(*imported, *original) == 0);
        const nlohmann::ordered_json f = nlohmann::ordered_json::parse(
            std::ifstream(fs::path(XS_SOURCE_DIR) / "tests/fixtures/tokenizer/qwen4_cases.json"));
        xs::test::check_tokenizer_cases(*imported, f);
        for (const auto& c : f["ordinary_cases"]) {
            CAPTURE(c["name"].get<std::string>());
            CHECK(imported->encode_ordinary(c["text"].get<std::string>()) == c["ids"].get<std::vector<int32_t>>());
        }
        // tokenizer_config.json names Qwen4Tokenizer: the reference's chat encoding, prompt for prompt.
        const auto chat = chat::ChatTemplate::load(work.path);
        for (const auto& c : f["chat_cases"]) {
            CAPTURE(c["name"].get<std::string>());
            CHECK(chat->render(c["messages"], c["tools"], true, c["kwargs"]) == c["text"].get<std::string>());
            CHECK(chat->tokens(*imported, c["messages"], c["tools"], true, c["kwargs"]) ==
                  c["ids"].get<std::vector<int32_t>>());
        }
        // The parts the file names only by tokenizer.ggml.pre are the release's.
        const nlohmann::json written = nlohmann::json::parse(std::ifstream(work.path / "tokenizer.json"));
        const nlohmann::json hf = nlohmann::json::parse(std::ifstream(real->hf / "tokenizer-compat/tokenizer.json"));
        for (const char* part : {"normalizer", "pre_tokenizer", "post_processor", "decoder"}) {
            CAPTURE(part);
            CHECK(written[part] == hf[part]);
        }
        CHECK(written["model"]["vocab"] == hf["model"]["vocab"]);
        CHECK(written["model"]["merges"] == hf["model"]["merges"]);
        CHECK(written["model"]["ignore_merges"] == hf["model"]["ignore_merges"]);
    }

    TEST_CASE("config: what the model code reads from a real qwen4exp GGUF equals the release's config") {
        const auto real = real_file();
        if (!real) return;
        const gguf::File file(real->gguf);
        const gguf_import::ImportPlan plan = gguf_import::find_architecture("qwen4exp").plan(file);
        const nlohmann::json ours = nlohmann::json::parse(plan.config.dump());
        const nlohmann::json theirs = cfg::read_json(real->hf / "config.json");
        const qwen3_5::Config a = qwen3_5::parse_config(ours), b = qwen3_5::parse_config(theirs);
        xs::test::check_decoder_config(a, b);
        CHECK(a.mrope_axes == b.mrope_axes);
        CHECK(a.mtp_layers == b.mtp_layers);
        CHECK(a.linear_gate == b.linear_gate);
        CHECK(a.final_norm == b.final_norm);
        CHECK(a.residual.streams == b.residual.streams);
        CHECK(a.residual.rank == b.residual.rank);
        CHECK(a.qsa.heads == b.qsa.heads);
        CHECK(a.qsa.head_dim == b.qsa.head_dim);
        CHECK(a.qsa.budget == b.qsa.budget);
        CHECK(a.qsa.group == b.qsa.group);
        CHECK(a.ngram.layer == b.ngram.layer);
        CHECK(a.ngram.size == b.ngram.size);
        CHECK(a.ngram.heads_per_ngram == b.ngram.heads_per_ngram);
        CHECK(a.ngram.embed_dim == b.ngram.embed_dim);
        CHECK(a.ngram.conv_kernel == b.ngram.conv_kernel);
        CHECK(a.ngram.eos == b.ngram.eos);
        const qwen3_5::NgramHash x(a.ngram, a.vocab_size), y(b.ngram, b.vocab_size);
        CHECK(x.multipliers() == y.multipliers());
        CHECK(x.head_sizes() == y.head_sizes());
        CHECK(x.head_offsets() == y.head_offsets());
        CHECK(x.rows() == y.rows());
        CHECK(ours["image_token_id"] == theirs["image_token_id"]);
        CHECK(ours["text_config"]["tie_word_embeddings"] == theirs["text_config"]["tie_word_embeddings"]);
        MESSAGE("ngram_vocab_size_base " << ours["text_config"]["ngram_vocab_size_base"] << " (the release's "
                                         << theirs["text_config"]["ngram_vocab_size_base"]
                                         << "), make_ngram_vocab_size_divisible_by "
                                         << ours["text_config"]["make_ngram_vocab_size_divisible_by"]
                                         << ": the same primes and rows");
        // The stop tokens: every one of the pack's is the release's.
        const std::vector<int32_t> stops = gguf_import::tokenizer_files(file).stop_ids;
        for (const int32_t id : stops)
            CHECK((id == 248046 || id == 248044));
    }

    TEST_CASE("weights: every tensor a real qwen4exp GGUF imports is the release's within its format's rounding") {
        const auto real = real_file();
        if (!real || !with_weights()) return;
        const gguf::File file(real->gguf);
        const gguf_import::ImportPlan plan = gguf_import::find_architecture("qwen4exp").plan(file);
        const qwen3_5::Config c = qwen3_5::parse_config(cfg::read_json(real->hf / "config.json"));
        const Release release(real->hf, c);

        // The hash constants: the release's buffers.
        for (const auto& [name, tensor] : plan.made) {
            CAPTURE(name);
            const TensorView& v = release.weights().get(name);
            REQUIRE(v.dtype == DType::I64);
            REQUIRE(v.numel() == tensor.numel());
            CHECK(std::memcmp(v.data, tensor.raw(), tensor.nbytes()) == 0);
        }

        // Jobs of at most 16M values: a tensor's rows.
        struct Job {
            size_t tensor;
            int64_t first, rows;
        };
        std::vector<Job> jobs;
        for (size_t i = 0; i < plan.tensors.size(); ++i) {
            const gguf_import::PackTensor& p = plan.tensors[i];
            const int64_t cols = p.shape.back(), rows = numel(p.shape) / cols;
            const int64_t step = std::max<int64_t>(1, (int64_t{16} << 20) / cols);
            for (int64_t r = 0; r < rows; r += step)
                jobs.push_back({i, r, std::min(step, rows - r)});
        }
        std::vector<Reference> references;
        for (const gguf_import::PackTensor& p : plan.tensors)
            references.push_back(release.reference(p.name, p.shape));
        std::vector<Error2> errors(plan.tensors.size());
        std::mutex lock;
        parallel_items(static_cast<int64_t>(jobs.size()), [&](int64_t j) {
            const Job& job = jobs[static_cast<size_t>(j)];
            const gguf_import::PackTensor& p = plan.tensors[job.tensor];
            const int64_t cols = p.shape.back();
            std::vector<float> ours(static_cast<size_t>(job.rows * cols)), theirs(ours.size());
            quant::read_rows(p.source->view(p.source->shape()), p.first_row + job.first, job.rows, ours.data());
            if (p.map != nullptr) {
                for (float& x : ours)
                    x = p.map->apply(x);
            }
            references[job.tensor].rows(job.first, job.rows, theirs.data());
            Error2 e;
            for (size_t k = 0; k < ours.size(); ++k) {
                const double d = static_cast<double>(ours[k]) - theirs[k];
                e.error += d * d;
                e.reference += static_cast<double>(theirs[k]) * theirs[k];
                e.largest = std::max(e.largest, std::fabs(d));
            }
            const std::lock_guard<std::mutex> hold(lock);
            Error2& t = errors[job.tensor];
            t.error += e.error;
            t.reference += e.reference;
            t.largest = std::max(t.largest, e.largest);
        });

        // By format: the worst tensor and the mean; a bound for the formats whose rounding is known.
        struct Share {
            int tensors = 0;
            double sum = 0.0, worst = 0.0;
            std::string worst_name;
        };
        std::map<std::string, Share> formats;
        for (size_t i = 0; i < plan.tensors.size(); ++i) {
            const gguf_import::PackTensor& p = plan.tensors[i];
            Share& s = formats[p.source->type_name()];
            const double r = errors[i].relative();
            ++s.tensors;
            s.sum += r;
            if (r >= s.worst) s.worst = r, s.worst_name = p.name;
            CAPTURE(p.name);
            CAPTURE(r);
            const std::string type = p.source->type_name();
            if (type == "Q8_0") CHECK(r < 0.02);
            if (type == "BF16") CHECK(r == 0.0);
            if (type == "F16" || type == "F32") CHECK(r < 1e-3);  // the norms' 1 + w in f32, and back
            CHECK(r < 0.25);
        }
        for (const auto& [format, s] : formats) {
            MESSAGE(format << ": " << s.tensors << " tensors, relative RMS error mean " << s.sum / s.tensors
                           << ", worst " << s.worst << " (" << s.worst_name << ")");
        }
    }
}

// `convert --method gptq` end to end on tiny random Qwen3.5 checkpoints, on cpu-ref: every q4 weight the calibration
// graph reads is rounded by GPTQ (plain q4, no input scales), layer after layer in as many passes as the Hessians
// need, expert banks an expert at a time; the pack is closer to the checkpoint than round to nearest's, as KL measures
// it over held-out tokens (eval::perplexity).
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <vector>

#include "backend/backend_test_util.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "convert/calibrate.h"
#include "convert/calibration_data.h"
#include "convert/convert.h"
#include "convert/gptq_model.h"
#include "eval/perplexity.h"
#include "models/model.h"
#include "quant/quant.h"
#include "tiny_checkpoints.h"
#include "util/error.h"

using namespace xs;
namespace fs = std::filesystem;
using xs::test::TempDir;
using xs::test::TinyQwen;
using xs::test::write_tiny_qwen;

namespace {

std::vector<int32_t> tokens(size_t n, size_t mul, size_t add) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i)
        ids[i] = static_cast<int32_t>((i * mul + add) % 256);
    return ids;
}

// KL of `pack` from the checkpoint at `src` over held-out chunks, on cpu-ref at f32.
double kl_from(const fs::path& src, const fs::path& pack, const fs::path& base_file) {
    const auto cpu = make_cpu_ref_backend();
    SessionOptions so;
    so.precision = DType::F32;
    so.max_context = 64;
    const auto chunks = eval::make_chunks(tokens(256, 7919, 13), {}, 64, 0);
    if (!fs::exists(base_file)) {
        const auto original = load_model(src, LoadOptions{.vision = false, .batch = true});
        const auto session = cpu->compile(*original->batch_graph(), original->weights(), so);
        eval::BaseWriter save(base_file, original->info().vocab_size, chunks);
        eval::perplexity(*original, *session, chunks, {}, &save, nullptr);
    }
    const auto model = load_model(pack, LoadOptions{.vision = false, .batch = true});
    const auto session = cpu->compile(*model->batch_graph(), model->weights(), so);
    eval::BaseReader base(base_file);
    return eval::perplexity(*model, *session, chunks, {}, nullptr, &base).kl.mean;
}

// A byte a token: what the built-in calibration data renders to, read back. With a bos, "<bos>" is token 256.
class ByteTokenizer final : public tok::Tokenizer {
public:
    explicit ByteTokenizer(bool bos = false) : bos_(bos) {}
    std::vector<int32_t> encode(std::string_view text, bool) const override {
        std::vector<int32_t> ids;
        if (bos_ && text.starts_with("<bos>")) {
            ids.push_back(256);
            text.remove_prefix(5);
        }
        ids.insert(ids.end(), text.begin(), text.end());
        return ids;
    }
    std::vector<int32_t> with_special_tokens(std::vector<int32_t> ids) const override { return ids; }
    std::string decode(std::span<const int32_t> ids, bool) const override { return {ids.begin(), ids.end()}; }
    int32_t vocab_size() const override { return 256; }
    std::string token_text(int32_t id) const override { return std::string(1, static_cast<char>(id)); }
    std::optional<int32_t> token_id(std::string_view) const override { return std::nullopt; }
    std::string token_bytes(int32_t id) const override { return token_text(id); }
    bool is_added(int32_t) const override { return false; }
    bool is_special(int32_t) const override { return false; }
    std::optional<int32_t> bos_id() const override { return bos_ ? std::optional<int32_t>(256) : std::nullopt; }
    std::optional<int32_t> eos_id() const override { return std::nullopt; }

private:
    bool bos_ = false;
};

ConvertOptions options(const fs::path& src, const fs::path& out, QuantMethod method) {
    ConvertOptions o;
    o.source = src;
    o.output = out;
    o.format = DType::Q4;
    o.group = 32;
    o.min_elements = 0;
    o.method = method;
    o.backend = "cpu-ref";
    o.calibration_ids = tokens(2048, 131, 5);
    o.calibration_tokens = 2048;
    o.calibration_sample = 256;
    return o;
}

}  // namespace

TEST_SUITE("convert") {
    TEST_CASE("built-in calibration data: each conversation through the model's chat template, then the prose") {
        const auto& chats = builtin_calibration_chats();
        REQUIRE(chats.size() >= 150);
        const std::string first_user = chats[0].at("user"), first_reply = chats[0].at("assistant");
        const TempDir work("xs_calib_data");
        const ByteTokenizer bytes;
        fs::create_directories(work.path);
        // Qwen3's template: the markers around each turn are in the text.
        fs::copy_file(fs::path(XS_SOURCE_DIR) / "tests/fixtures/chat/qwen3/tokenizer_config.json",
                      work.path / "tokenizer_config.json");
        const std::vector<int32_t> ids = builtin_calibration_tokens(work.path, bytes);
        const std::string text = bytes.decode(ids, false);
        CHECK(text.rfind("<|im_start|>user\n" + first_user + "<|im_end|>\n<|im_start|>assistant\n", 0) == 0);
        CHECK(text.find(first_reply) != std::string::npos);
        CHECK(text.find(builtin_calibration_text()) == text.size() - builtin_calibration_text().size());
        CHECK(sequence_prefix(work.path, bytes).empty());  // Qwen 3: no bos
        // Without a template, the turns as plain text.
        fs::remove(work.path / "tokenizer_config.json");
        const std::string plain = bytes.decode(builtin_calibration_tokens(work.path, bytes), false);
        CHECK(plain.rfind(first_user + "\n\n" + first_reply + "\n\n", 0) == 0);

        // Gemma 4: a bos its tokenizer.json does not add and its template starts with: every sequence starts with it.
        const fs::path gemma = work.path / "gemma";
        fs::create_directories(gemma);
        for (const char* f : {"tokenizer_config.json", "chat_template.jinja"}) {
            fs::copy_file(fs::path(XS_SOURCE_DIR) / "tests/fixtures/chat/gemma4" / f, gemma / f);
        }
        const ByteTokenizer with_bos(true);
        CHECK(sequence_prefix(gemma, with_bos) == std::vector<int32_t>{256});
        CHECK(sequence_prefix(work.path, with_bos).empty());  // a bos, but no template that starts with it

        CalibrationOptions o;
        o.sample_tokens = 4;
        o.max_tokens = 7;
        o.prefix = {256};
        const std::vector<int32_t> stream{1, 2, 3, 4, 5, 6, 7, 8, 9};
        CHECK(calibration_samples(stream, o) ==
              std::vector<std::vector<int32_t>>{{256, 1, 2, 3}, {256, 4, 5, 6}, {256, 7}});
    }

    TEST_CASE("staged calibration: each pass, fed what the pass before left, gives the rows the whole graph gives") {
        const TempDir work("xs_calib_staged");
        for (const int64_t experts : {int64_t{0}, int64_t{8}}) {
            const fs::path src = work.path / ("tiny" + std::to_string(experts));
            TinyQwen spec;
            spec.experts = experts;
            write_tiny_qwen(src, spec, 3);
            const auto model = load_model(src, LoadOptions{.vision = false, .batch = true});
            const graph::Graph& g = calibration_graph(*model);
            std::set<std::string> names;
            for (const std::string& n : model->weights().names()) {
                if (n.find("layers.") != std::string::npos && model->weights().get(n).shape.size() >= 2)
                    names.insert(n);
            }
            const auto taps = find_taps(g, names);
            REQUIRE(taps.size() >= 8);
            // A pass of two taps at a time.
            std::vector<std::vector<CalibrationTap>> passes;
            for (size_t t = 0; t < taps.size(); t += 2) {
                passes.emplace_back(taps.begin() + static_cast<int64_t>(t),
                                    taps.begin() + static_cast<int64_t>(std::min(taps.size(), t + 2)));
            }
            CalibrationOptions o;
            o.backend = "cpu-ref";
            const std::vector<std::vector<int32_t>> samples{tokens(40, 131, 5), tokens(33, 17, 2)};
            StagedCalibration staged(*model, g, passes, samples, o);
            bool skipped = false;
            for (size_t p = 0; p < passes.size(); ++p) {
                skipped = skipped || staged.start(p) > 0;
                std::vector<std::vector<float>> got(passes[p].size()), want(passes[p].size());
                std::vector<std::vector<int32_t>> got_e(passes[p].size()), want_e(passes[p].size());
                const auto keep = [](std::vector<std::vector<float>>& rows, std::vector<std::vector<int32_t>>& ex,
                                     const std::vector<CalibrationTap>& t) {
                    return [&rows, &ex, &t](size_t tap, const float* x, int64_t n, const int32_t* e) {
                        rows[tap].insert(rows[tap].end(), x, x + n * t[tap].width);
                        if (e != nullptr) ex[tap].insert(ex[tap].end(), e, e + n);
                    };
                };
                staged.run(p, model->weights(), keep(got, got_e, passes[p]));
                run_taps(*model, g, model->weights(), passes[p], samples, o, keep(want, want_e, passes[p]));
                CAPTURE(p);
                CHECK(got == want);
                CHECK(got_e == want_e);
            }
            CHECK(skipped);  // later passes did not start at the graph's first node
        }
    }

    TEST_CASE("gptq q4 pack: every weight the graph reads by GPTQ, plain q4, closer than round to nearest") {
        const TempDir work("xs_convert_gptq");
        const fs::path src = work.path / "tiny-qwen";
        write_tiny_qwen(src, TinyQwen{}, 5);
        convert_model(options(src, work.path / "rtn", QuantMethod::Rtn));
        const ConvertReport r = convert_model(options(src, work.path / "gptq", QuantMethod::Gptq));
        MESSAGE("gptq: ", r.gptq, " of ", r.q4, " q4 tensors, objective ", r.gptq_objective, " of round to nearest's");
        CHECK(r.gptq == r.q4);  // the tiny model's q4 weights are all read by its step graph
        CHECK(r.gptq_objective < 0.9);
        const auto pack = load_model(work.path / "gptq");
        const TensorView& up = pack->weights().get("model.layers.0.mlp.up_proj.weight");
        CHECK(up.dtype == DType::Q4);
        CHECK(up.quant.input_scales == nullptr);
        nlohmann::json manifest;
        std::ifstream(work.path / "gptq" / "xpu_pack.json") >> manifest;
        CHECK(manifest["quant"]["method"] == "gptq");

        // AWQ's scales first: the dense weights carry input scales, the manifest says so.
        const ConvertReport ra = convert_model(options(src, work.path / "awq-gptq", QuantMethod::AwqGptq));
        CHECK(ra.gptq == ra.q4);
        CHECK(ra.awq == 0);  // no tensor by AWQ's own rounding
        const auto both = load_model(work.path / "awq-gptq");
        CHECK(both->weights().get("model.layers.0.mlp.up_proj.weight").quant.input_scales != nullptr);
        std::ifstream(work.path / "awq-gptq" / "xpu_pack.json") >> manifest;
        CHECK(manifest["quant"]["method"] == "awq-gptq");
        CHECK(manifest["tensors"]["model.layers.0.mlp.up_proj.weight"]["input_scales"] == true);

        const double kl_rtn = kl_from(src, work.path / "rtn", work.path / "base");
        const double kl_gptq = kl_from(src, work.path / "gptq", work.path / "base");
        const double kl_both = kl_from(src, work.path / "awq-gptq", work.path / "base");
        MESSAGE("KL from the checkpoint: round to nearest ", kl_rtn, ", gptq ", kl_gptq, ", awq-gptq ", kl_both);
        CHECK(kl_gptq < kl_rtn);
        CHECK(kl_both < kl_rtn);

        CHECK_THROWS_WITH_AS(
            [&] {
                ConvertOptions q8 = options(src, work.path / "q8", QuantMethod::Gptq);
                q8.format = DType::Q8;
                convert_model(q8);
            }(),
            doctest::Contains("GPTQ rounds q4 weights"), Error);
    }

    TEST_CASE("gptq over a tiny MoE: expert banks an expert at a time, one pass per input when Hessians are capped") {
        const TempDir work("xs_convert_gptq_moe");
        const fs::path src = work.path / "tiny-moe";
        TinyQwen spec;
        spec.experts = 8;
        write_tiny_qwen(src, spec, 5);
        const auto model = load_model(src, LoadOptions{.vision = false, .batch = true});
        std::set<std::string> names;
        for (const std::string& n : model->weights().names()) {
            if (n.find("experts.") != std::string::npos || n.find("self_attn.q_proj") != std::string::npos) {
                names.insert(n);
            }
        }
        GptqModelOptions o;
        o.calibration.backend = "cpu-ref";
        o.calibration.sample_tokens = 256;
        o.calibration.max_tokens = 1024;
        o.pass_bytes = 1;  // a pass per input
        GptqModelReport report;
        const auto done = gptq_model(*model, names, tokens(1024, 131, 5), o, &report);
        const auto taps = find_taps(calibration_graph(*model), names);
        CHECK(report.passes == static_cast<int64_t>(taps.size()));
        CHECK(report.weights == static_cast<int64_t>(names.size()));
        const std::string bank = "model.layers.0.mlp.experts.gate_up_proj";
        REQUIRE(done.count(bank) == 1);
        const quant::Quantized& q = done.at(bank);
        CHECK(q.shape == model->weights().get(bank).shape);
        const quant::Quantized rtn = quant::quantize(model->weights().get(bank), DType::Q4, 32);
        CHECK(q.codes != rtn.codes);
        bool expert_taps = false;
        for (const auto& t : taps)
            expert_taps = expert_taps || t.num_experts == 8;
        CHECK(expert_taps);
    }
}

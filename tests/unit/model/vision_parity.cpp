// End-to-end parity of image input against Hugging Face (tests/parity/model/hf_vision_reference.py: Gemma 4,
// Inkling 2): preprocessing, the vision tower, the expanded prompt, prompt logits and greedy continuations. Opt-in:
// needs XS_TEST_MODEL_DIR and the generated fixtures. Same XS_PARITY_* variables as model_parity.cpp; fixtures
// default to <source>/tests/fixtures/generated/gemma4_vision.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <map>
#include <nlohmann/json.hpp>

#include "backend/backend.h"
#include "chat/chat_template.h"
#include "engine/engine.h"
#include "engine/media.h"
#include "engine/spec/chain_drafter.h"
#include "image/image.h"
#include "models/model.h"
#include "parity_util.h"
#include "test_support.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"

namespace {

using xs::test::compare;
using xs::test::Compare;
using xs::test::env_or;
using xs::test::read_f32;
using xs::str_cat;

std::filesystem::path fixtures() {
    return env_or("XS_PARITY_FIXTURES", std::string(XS_SOURCE_DIR) + "/tests/fixtures/generated/gemma4_vision");
}

bool enabled() { return xs::test::model_dir().has_value() && std::filesystem::exists(fixtures() / "manifest.json"); }

// The tower is stateless: its bound is one run's rows, as the engine's encoder sessions have it (an image at
// MedGemma 2's 1,120-token budget is about 10,000 patches).
xs::SessionOptions tower_options(xs::SessionOptions options) {
    options.max_context = int64_t{1} << 20;
    return options;
}

// The fixtures hold a Gemma 4 assistant's rounds (hf_vision_reference.py --assistant); XS_TEST_DRAFTER_DIR names it.
bool assistant_enabled() {
    if (!enabled() || env_or("XS_TEST_DRAFTER_DIR", "").empty()) return false;
    std::ifstream mf(fixtures() / "manifest.json");
    const auto manifest = nlohmann::json::parse(mf);
    for (const auto& c : manifest["cases"]) {
        if (c.contains("assistant_logits")) return true;
    }
    return false;
}

// PNGs decode exactly as Pillow does; JPEG decoders differ by a level here and there, which the bars allow for.
bool lossless(const std::string& file) { return file.size() > 4 && file.substr(file.size() - 4) == ".png"; }

}  // namespace

TEST_CASE("image input matches Hugging Face preprocessing, tower, logits and greedy output" *
          doctest::skip(!enabled())) {
    std::ifstream mf(fixtures() / "manifest.json");
    const auto manifest = nlohmann::json::parse(mf);
    const std::string backend_name = env_or("XS_PARITY_BACKEND", "cpu-ref");
    const bool f32 = env_or("XS_PARITY_PRECISION", "f32") == "f32";
    const double min_cosine = f32 ? 0.9999 : 0.995;
    const size_t greedy_must_match = f32 ? 32 : 8;

    auto model = xs::load_model(*xs::test::model_dir());
    REQUIRE_MESSAGE(model->vision() != nullptr, "the model loaded without its vision encoder");
    const xs::VisionEncoder& vision = *model->vision();
    xs::SessionOptions options;
    options.device = env_or("XS_PARITY_DEVICE", "");
    options.precision = f32 ? xs::DType::F32 : xs::DType::F16;
    options.max_context = 4096;
    options.window_kv = xs::test::parity_window_kv();
    const auto backend = xs::make_backend(backend_name);
    auto vision_session = backend->compile(vision.programs(), model->weights(), tower_options(options));
    const int64_t hidden = model->info().hidden_size;

    // Preprocessing and the tower, image by image.
    std::map<std::string, xs::MediaInput> media;
    std::map<std::string, xs::HostTensor> features;
    std::map<std::string, bool> exact_pixels;
    for (const auto& im : manifest["images"]) {
        const std::string name = im["name"];
        const std::string file = im["file"];
        CAPTURE(name);
        const std::vector<char> raw = xs::test::read_bytes(fixtures() / file);
        const xs::image::Image img =
            xs::image::decode(std::span(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
        xs::MediaInput m = vision.prepare(img);
        m.key = xs::image::content_hash(img);
        CHECK(m.num_tokens == im["soft_tokens"].get<int64_t>());

        // The reference's pixel values are the tower's input ("signed"; "as_read": Gemma 4 12B's merged patches in
        // [0, 1]), or in [0, 1] where the tower's first step, 2 * (x - 0.5), is part of our input. Ours may hold more
        // than the image's patches (a class token's rows).
        const std::string range = manifest.value("pixel_range", "unit");
        const bool is_signed = range == "signed" || range == "as_read";
        const xs::HostTensor& pixels = m.runs.at(0).inputs.at("pixels");
        const std::vector<float> ref_pixels = read_f32(fixtures() / im["pixels"].get<std::string>());
        REQUIRE(pixels.numel() >= static_cast<int64_t>(ref_pixels.size()));
        double max_diff = 0, sum_diff = 0;
        for (size_t i = 0; i < ref_pixels.size(); ++i) {
            const float want = is_signed ? ref_pixels[i] : 2.0f * (ref_pixels[i] - 0.5f);
            const double d = std::fabs(pixels.data<float>()[i] - want);
            max_diff = std::max(max_diff, d);
            sum_diff += d;
        }
        const double mean_diff = sum_diff / static_cast<double>(ref_pixels.size());
        MESSAGE(name, " (", file, "): ", img.width, "x", img.height, " -> ", m.num_tokens, " soft tokens, pixel max |diff| ",
                max_diff, ", mean ", mean_diff);
        exact_pixels[name] = max_diff == 0;
        if (lossless(file)) {
            CHECK(max_diff == 0);
        } else {
            CHECK(mean_diff < 0.01);  // one 8-bit level is 2/255 = 0.0078 after the tower's 2x - 1
        }
        if (im.contains("positions")) {
            const auto ref_pos = im["positions"].get<std::vector<std::vector<int32_t>>>();
            const xs::HostTensor& pos = m.runs.at(0).inputs.at("patch_pos");
            bool same_positions = pos.numel() == static_cast<int64_t>(2 * ref_pos.size());
            for (size_t i = 0; same_positions && i < ref_pos.size(); ++i) {
                same_positions =
                    pos.data<int32_t>()[2 * i] == ref_pos[i][0] && pos.data<int32_t>()[2 * i + 1] == ref_pos[i][1];
            }
            CHECK(same_positions);
        }

        xs::TensorMap out;
        vision_session->run(m.runs.at(0).program, m.runs.at(0).inputs, out);
        const xs::HostTensor& rows = out.at("embeddings");
        REQUIRE(rows.dim(1) == hidden);
        const std::vector<float> ref = read_f32(fixtures() / im["features"].get<std::string>());
        REQUIRE(static_cast<int64_t>(ref.size()) == m.num_tokens * hidden);
        const Compare c = compare(std::span(rows.data<float>(), ref.size()), ref);
        double worst_row = 1.0;
        for (int64_t r = 0; r < m.num_tokens; ++r) {
            const auto off = static_cast<size_t>(r * hidden);
            worst_row = std::min(worst_row, compare(std::span(rows.data<float>() + off, static_cast<size_t>(hidden)),
                                                    std::span(ref.data() + off, static_cast<size_t>(hidden)))
                                                .cosine);
        }
        MESSAGE(name, ": vision features cosine ", c.cosine, ", worst row ", worst_row, ", max |diff| ", c.max_abs);
        CHECK(c.cosine >= (exact_pixels[name] ? min_cosine : 0.99));
        features.emplace(name, rows.clone());
        media.emplace(name, std::move(m));
    }

    // The prompt our chat template, tokenizer and placeholder expansion build is HF's processor output.
    const auto tokenizer = xs::tok::Tokenizer::load(*xs::test::model_dir());
    const auto chat_template = xs::chat::ChatTemplate::load(*xs::test::model_dir());
    auto session = backend->compile(model->graph(), model->weights(), options);
    struct Case {
        std::string name;
        std::vector<int32_t> prompt;
        std::vector<xs::MediaInput> media;
        bool exact = true;  // every image decoded exactly as Pillow decodes it
    };
    std::vector<Case> cases;
    for (const auto& c : manifest["cases"]) {
        Case k;
        k.name = c["name"];
        CAPTURE(k.name);
        for (const auto& n : c["images"]) {
            k.media.push_back(media.at(n.get<std::string>()));
            k.exact = k.exact && exact_pixels.at(n.get<std::string>());
        }
        const std::string text = chat_template->render(c["messages"], nullptr, true);
        const std::array<const xs::MediaEncoder*, xs::kModalities> encoders{&vision, nullptr};
        k.prompt = xs::expand_media_placeholders(tokenizer->encode(text), k.media, encoders);
        CHECK(k.prompt == c["input_ids"].get<std::vector<int32_t>>());

        // Prompt logits: one session run with the soft-token rows spliced in.
        std::vector<const float*> rows(k.prompt.size(), nullptr);
        size_t item = 0;
        int64_t row = 0;
        for (size_t i = 0; i < k.prompt.size(); ++i) {
            if (k.prompt[i] != vision.soft_token()) continue;
            if (row == k.media[item].num_tokens) ++item, row = 0;
            rows[i] = features.at(c["images"][item].get<std::string>()).data<float>() + (row++) * hidden;
        }
        session->reset();
        xs::TensorMap inputs, outputs;
        model->prepare_inputs(k.prompt, 0, rows, inputs);
        session->run(inputs, outputs);
        const xs::HostTensor& logits = outputs.at("logits");
        const Compare r = compare(std::span(logits.data<float>(), static_cast<size_t>(logits.numel())),
                                  read_f32(fixtures() / c["last_logits"].get<std::string>()));
        MESSAGE(k.name, ": ", k.prompt.size(), " tokens, cosine ", r.cosine, ", max |diff| ", r.max_abs, ", argmax ",
                r.argmax_ours, " vs ", r.argmax_ref);
        CHECK(r.cosine >= (k.exact ? min_cosine : 0.99));
        if (k.exact) CHECK(r.argmax_ours == r.argmax_ref);
        cases.push_back(std::move(k));
    }

    // Greedy continuations through the engine: once with the whole prompt in one prefill step, once with chunks of
    // 97 tokens so chunk boundaries fall inside images; both must reproduce the reference.
    xs::EngineOptions eo;
    eo.max_context = 4096;
    eo.window_kv = xs::test::parity_window_kv();
    xs::EncoderSessions encoders;
    encoders[static_cast<size_t>(xs::Modality::Image)] = std::move(vision_session);
    xs::Engine engine(std::move(model), std::move(session), std::move(encoders), eo);
    for (const int64_t chunk : {int64_t{4096}, int64_t{97}}) {
        CAPTURE(chunk);
        engine.set_prefill_chunk(chunk);
        for (const Case& k : cases) {
            const auto& c = *std::find_if(manifest["cases"].begin(), manifest["cases"].end(),
                                          [&](const auto& m) { return m["name"] == k.name; });
            const auto ref = c["greedy"].get<std::vector<int32_t>>();
            xs::GenerateRequest req;
            req.prompt = k.prompt;
            req.media = k.media;
            req.sampling.temperature = 0.0f;
            req.max_new_tokens = static_cast<int>(ref.size());
            const xs::GenerateResult r = engine.generate(req, {});
            REQUIRE_MESSAGE(r.finish != xs::FinishReason::Error, r.error);
            size_t same = 0;
            while (same < ref.size() && same < r.tokens.size() && ref[same] == r.tokens[same]) ++same;
            const std::string ours = tokenizer->decode(r.tokens);
            MESSAGE(k.name, " (chunk ", chunk, "): greedy matches ", same, "/", ref.size(), "; encoded ",
                    r.stats.media_encoded, " images in ", r.stats.encode_ms, " ms; \"", ours, "\"",
                    same < ref.size() ? str_cat(" (reference: \"", c["greedy_text"].get<std::string>(), "\")") : "");
            if (k.exact) CHECK(same >= std::min(greedy_must_match, ref.size()));
        }
    }

    // The prefix cache tells images apart by their pixels: the same prompt with a different image key reuses only the
    // text before the image; the same request again reuses everything but the last token. Not for a model whose
    // sessions cannot be cut back to a prefix, nor for one keeping its sliding window alone (a snapshot's prefix
    // only: prefix_snapshot.cpp).
    if (!manifest.value("prefix_reuse", true) || xs::test::parity_window_kv()) return;
    const Case& k = cases.front();
    const auto first_image =
        std::find(k.prompt.begin(), k.prompt.end(), engine.model().vision()->soft_token()) - k.prompt.begin();
    xs::GenerateRequest req;
    req.prompt = k.prompt;
    req.media = k.media;
    req.sampling.temperature = 0.0f;
    req.max_new_tokens = 1;
    REQUIRE(engine.generate(req, {}).finish != xs::FinishReason::Error);
    req.media.front().key ^= 1;
    const xs::GenerateResult other = engine.generate(req, {});
    CHECK(other.stats.cached_tokens == first_image);
    const xs::GenerateResult again = engine.generate(req, {});
    CHECK(again.stats.cached_tokens == static_cast<int>(k.prompt.size()) - 1);
    CHECK(again.stats.media_encoded == 0);
}

// A Gemma 4 assistant's first round after each image prompt: it reads the target's KV of the prompt (the image's rows
// included) and its last hidden state, and drafts from the first greedy token; its logits and the three drafts it
// chains through spec::ChainDrafter, against transformers' assistant over the target's own run.
TEST_CASE("a Gemma 4 assistant after an image prompt matches Hugging Face: logits and chained drafts" *
          doctest::skip(!assistant_enabled())) {
    std::ifstream mf(fixtures() / "manifest.json");
    const auto manifest = nlohmann::json::parse(mf);
    const bool f32 = env_or("XS_PARITY_PRECISION", "f32") == "f32";
    auto model = xs::load_model(*xs::test::model_dir(), {.speculation = true,
                                                         .drafter = env_or("XS_TEST_DRAFTER_DIR", ""),
                                                         .draft_shortlist = 0});
    const xs::Speculation* spec = model->speculation();
    REQUIRE(spec != nullptr);
    REQUIRE(spec->chain() != nullptr);
    REQUIRE(model->vision() != nullptr);
    const xs::VisionEncoder& vision = *model->vision();
    const auto backend = xs::make_backend(env_or("XS_PARITY_BACKEND", "cpu-ref"));
    xs::SessionOptions options = xs::test::parity_options();
    auto vision_session = backend->compile(vision.programs(), model->weights(), tower_options(options));
    options.rewind_tokens = 4;
    const xs::graph::Graph* programs[] = {&model->graph(), &spec->prefill_graph(), &spec->verify_graph(),
                                          &spec->draft_graph()};
    const auto session = backend->compile(programs, model->weights(), options);
    const int64_t hidden = model->info().hidden_size;

    std::map<std::string, xs::HostTensor> features;  // each image's soft-token rows
    std::map<std::string, int64_t> soft_tokens;
    for (const auto& im : manifest["images"]) {
        const std::vector<char> raw = xs::test::read_bytes(fixtures() / im["file"].get<std::string>());
        const xs::image::Image img =
            xs::image::decode(std::span(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
        const xs::MediaInput m = vision.prepare(img);
        xs::TensorMap out;
        vision_session->run(m.runs.at(0).program, m.runs.at(0).inputs, out);
        features.emplace(im["name"].get<std::string>(), out.at("embeddings").clone());
        soft_tokens.emplace(im["name"].get<std::string>(), m.num_tokens);
    }
    for (const auto& c : manifest["cases"]) {
        if (!c.contains("assistant_logits")) continue;
        const std::string name = c["name"];
        CAPTURE(name);
        const auto prompt = c["input_ids"].get<std::vector<int32_t>>();
        const auto n = static_cast<int64_t>(prompt.size());
        std::vector<const float*> rows(prompt.size(), nullptr);
        size_t item = 0;
        int64_t row = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] != vision.soft_token()) continue;
            const std::string image = c["images"][item].get<std::string>();
            if (row == soft_tokens.at(image)) ++item, row = 0;
            rows[i] = features.at(c["images"][item].get<std::string>()).data<float>() + (row++) * hidden;
        }
        session->reset();
        xs::TensorMap inputs, outputs;
        model->prepare_inputs(prompt, 0, rows, inputs);
        session->run(xs::spec::kPrefill, inputs, outputs);
        const xs::HostTensor target_hidden = std::move(outputs.at("hidden"));
        const int32_t first = c["greedy"].at(0).get<int32_t>();

        xs::spec::ChainDrafter drafter(*spec, *session);
        drafter.add(xs::TensorMap{{"hidden", target_hidden}}, n, xs::spec::Fed{0, prompt, {}, rows, hidden});
        inputs.clear();
        drafter.begin(first, inputs);
        session->run(xs::spec::kDraft, inputs, outputs);
        const auto& logits = outputs.at("logits");
        const std::vector<float> ref = read_f32(fixtures() / c["assistant_logits"].get<std::string>());
        const Compare r = compare(std::span(logits.data<float>(), static_cast<size_t>(logits.numel())), ref);
        std::vector<int32_t> drafts{drafter.first(outputs, 0)};
        for (int depth = 1; depth < 3; ++depth) {
            drafter.chained(depth, inputs);
            session->run(xs::spec::kDraft, inputs, outputs);
            drafts.push_back(drafter.next(outputs, 0));
        }
        drafter.end();
        const auto want = c["assistant_drafts"].get<std::vector<int32_t>>();
        MESSAGE(name, ": ", n, " prompt tokens, assistant logits cosine ", r.cosine, ", max |diff| ", r.max_abs,
                ", argmax ", r.argmax_ours, " vs ", r.argmax_ref, "; drafts ", drafts[0], " ", drafts[1], " ",
                drafts[2], " vs ", want[0], " ", want[1], " ", want[2]);
        CHECK(r.cosine >= (f32 ? 0.9999 : 0.995));
        // f16 may flip a near tie (DESIGN.md 10.4): the reference must rank our token within 1% of its logit range.
        const float range = *std::max_element(ref.begin(), ref.end()) - *std::min_element(ref.begin(), ref.end());
        const bool near_tie = !f32 && ref[static_cast<size_t>(r.argmax_ref)] -
                                              ref[static_cast<size_t>(r.argmax_ours)] < 0.01f * range;
        CHECK((r.argmax_ours == r.argmax_ref || near_tie));
        if (r.argmax_ours == r.argmax_ref) CHECK(drafts[0] == want[0]);
        if (f32) CHECK(drafts == want);
    }
}

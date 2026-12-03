// Parity of a text-to-speech model against its reference (Fish Audio S2 Pro: tests/parity/tts/fish_s2_reference.py,
// fish-speech in float32 with float32 rotary tables): the prompts' token ids as vLLM-Omni lays them out; the
// backbone's logits and state teacher-forced over a sampled utterance and the code predictor's logits for every one of
// its frames; greedy frames; the codec's audio for given frames and its codes for a clip (at 44.1 kHz and resampled
// from 24 kHz); a voice-cloning prompt and its greedy frames. Opt-in: needs XS_TEST_SPEECH_DIR (the release or a pack
// of it) and XS_SPEECH_FIXTURES. With XS_TEST_SPEECH_GGUF_DIR (a pack of llama.cpp's GGUF files), that every tensor
// of the pack is the release's, after the converter's reorderings.
//
//   XS_PARITY_BACKEND   cpu-ref (default) | sycl
//   XS_PARITY_DEVICE    backend device, e.g. GPU.0
//   XS_PARITY_PRECISION f32 (default) | f16: the backbone's and the predictor's (the codec runs at f32)

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

#include "models/common/blocks.h"
#include "models/fish_s2/fish_s2.h"
#include "models/speech_model.h"
#include "parity_util.h"
#include "speech/runner.h"
#include "tokenizer/tokenizer.h"

namespace {

using xs::test::compare;
using xs::test::Compare;
using xs::test::env_or;
using xs::test::read_f32;

std::filesystem::path speech_dir() {
    return env_or("XS_TEST_SPEECH_DIR", "");
}
std::filesystem::path fixtures() {
    return env_or("XS_SPEECH_FIXTURES", "");
}
bool enabled() {
    return !speech_dir().empty() && std::filesystem::exists(fixtures() / "manifest.json");
}
bool f32() {
    return env_or("XS_PARITY_PRECISION", "f32") == "f32";
}

nlohmann::json manifest() {
    std::ifstream in(fixtures() / "manifest.json");
    return nlohmann::json::parse(in);
}

std::vector<int32_t> read_i32(const std::filesystem::path& p) {
    const std::vector<char> bytes = xs::test::read_bytes(p);
    std::vector<int32_t> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), v.size() * 4);
    return v;
}

xs::SpeechRunnerOptions runner_options() {
    xs::SpeechRunnerOptions o;
    o.backend = env_or("XS_PARITY_BACKEND", "cpu-ref");
    o.session.device = env_or("XS_PARITY_DEVICE", "");
    o.session.precision = f32() ? xs::DType::F32 : xs::DType::F16;
    o.max_context = 2048;
    return o;
}

// The codes of frames [rows, 1 + codebooks] (token, then the codes) without the token, the first `n` frames.
std::vector<int32_t> codes_of(const std::vector<int32_t>& frames, int64_t codebooks, int64_t n) {
    std::vector<int32_t> out;
    for (int64_t f = 0; f < n; ++f) {
        const int32_t* r = frames.data() + f * (1 + codebooks);
        out.insert(out.end(), r + 1, r + 1 + codebooks);
    }
    return out;
}

// Signal-to-noise ratio of `ours` against `ref`, in dB.
double snr_db(std::span<const float> ours, std::span<const float> ref) {
    double s = 0, n = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        s += static_cast<double>(ref[i]) * ref[i];
        const double d = static_cast<double>(ours[i]) - ref[i];
        n += d * d;
    }
    return 10.0 * std::log10(s / std::max(n, 1e-30));
}

}  // namespace

TEST_SUITE("speech parity" * doctest::skip(!enabled())) {
    TEST_CASE("prompts: vLLM-Omni's token ids, text alone and with a voice reference") {
        const auto m = manifest();
        auto model = xs::load_speech_model(speech_dir());
        auto tok = xs::tok::Tokenizer::load(speech_dir() / model->spec().tokenizer_dir);
        for (const auto& p : m["prompts"]) {
            const std::string text = p["text"];
            CAPTURE(text);
            CHECK(model->prompt(*tok, text, {}).ids == p["ids"].get<std::vector<int32_t>>());
        }
        const auto& c = m["clone"];
        const std::string ref_text = c["ref_text"];
        const std::vector<int32_t> ref = read_i32(fixtures() / c["ref_codes"].get<std::string>());
        const xs::SpeechVoice voice{0, ref_text, ref};
        CHECK(model->prompt(*tok, c["text"].get<std::string>(), {&voice, 1}).ids ==
              c["prompt_ids"].get<std::vector<int32_t>>());
        CHECK_THROWS_AS(model->prompt(*tok, "hi <|im_end|>", {}), xs::SpeechRefused);
        // A voice per speaker: fish-speech's multi-reference layout, in vLLM-Omni's clone prompt: fish-speech's own
        // Conversation gives the same ids but the <|audio_start|> and <|audio_end|> around the frames (it has neither
        // for one reference either).
        const int32_t audio_start = *tok->token_id("<|audio_start|>"), audio_end = *tok->token_id("<|audio_end|>");
        for (const auto& v : m.value("voices", nlohmann::json::array())) {
            CAPTURE(v["name"].get<std::string>());
            std::vector<std::string> texts;
            std::vector<std::vector<int32_t>> codes;
            for (const auto& r : v["voices"]) {
                texts.push_back(r["text"]);
                codes.push_back(read_i32(fixtures() / r["codes"].get<std::string>()));
            }
            std::vector<xs::SpeechVoice> voices;
            for (size_t i = 0; i < texts.size(); ++i)
                voices.push_back({v["voices"][i]["speaker"].get<int>(), texts[i], codes[i]});
            const std::vector<int32_t> ids = model->prompt(*tok, v["text"].get<std::string>(), voices).ids;
            CHECK(ids == v["prompt_ids"].get<std::vector<int32_t>>());
            std::vector<int32_t> unmarked;
            std::copy_if(ids.begin(), ids.end(), std::back_inserter(unmarked),
                         [&](int32_t id) { return id != audio_start && id != audio_end; });
            CHECK(unmarked == v["fish_speech_ids"].get<std::vector<int32_t>>());
            MESSAGE(v["name"].get<std::string>(), ": ", ids.size(), " prompt rows");
        }
    }

    TEST_CASE("backbone and code predictor teacher-forced over a sampled utterance") {
        const auto m = manifest();
        const auto& u = m["sampled"];
        auto model = xs::load_speech_model(speech_dir());
        const xs::SpeechModelSpec& spec = model->spec();
        auto tok = xs::tok::Tokenizer::load(speech_dir() / spec.tokenizer_dir);
        const int64_t n_cb = spec.codebooks;
        const std::vector<int32_t> frames = read_i32(fixtures() / u["frames"]["file"].get<std::string>());
        const int64_t n = static_cast<int64_t>(frames.size()) / (1 + n_cb);
        const std::vector<float> slow = read_f32(fixtures() / u["slow_logits"]["file"].get<std::string>());
        const std::vector<float> hidden = read_f32(fixtures() / u["hidden"]["file"].get<std::string>());
        const std::vector<float> fast = read_f32(fixtures() / u["fast_logits"]["file"].get<std::string>());
        const int64_t residual = spec.codebook_sizes[1];

        auto backend = xs::make_backend(env_or("XS_PARITY_BACKEND", "cpu-ref"));
        const std::vector<xs::graph::Graph> programs = model->programs();
        const xs::graph::Graph* lm[] = {&programs[0], &programs[1], &programs[2]};
        xs::SessionOptions o = xs::test::parity_options();
        o.max_context = 2048;
        auto session = backend->compile(lm, model->weights(), o);

        xs::SpeechRows rows = model->prompt(*tok, m["text"].get<std::string>(), {});
        REQUIRE(rows.ids == u["prompt_ids"].get<std::vector<int32_t>>());
        xs::TensorMap in, out;
        model->backbone_inputs(rows, 0, rows.size(), in);
        session->run(0, in, out);
        double worst_slow = 1, worst_hidden = 1, worst_fast = 1, max_slow = 0, max_fast = 0;
        int slow_argmax = 0, fast_argmax = 0, fast_rows = 0;
        for (int64_t f = 0; f < n; ++f) {
            const Compare s =
                compare(std::span(out.at("logits").data<float>(), static_cast<size_t>(spec.candidates)),
                        std::span(slow.data() + f * spec.candidates, static_cast<size_t>(spec.candidates)));
            const Compare h = compare(std::span(out.at("hidden").data<float>(), static_cast<size_t>(spec.width)),
                                      std::span(hidden.data() + f * spec.width, static_cast<size_t>(spec.width)));
            worst_slow = std::min(worst_slow, s.cosine);
            worst_hidden = std::min(worst_hidden, h.cosine);
            max_slow = std::max(max_slow, s.max_abs);
            slow_argmax += s.argmax_ours == s.argmax_ref ? 1 : 0;
            const int32_t* fr = frames.data() + f * (1 + n_cb);
            const bool audio = fr[0] != m["im_end"].get<int32_t>();
            if (!audio) break;
            session->truncate(1, 0);
            for (int64_t j = 1; j < n_cb; ++j) {
                xs::TensorMap pi, po;
                if (j == 1) {
                    model->predictor_first_inputs(out.at("hidden"), fr[1], pi);
                    session->run(1, pi, po);
                } else {
                    model->predictor_next_inputs(j, fr[j], pi);
                    session->run(2, pi, po);
                }
                const Compare c =
                    compare(std::span(po.at("logits").data<float>(), static_cast<size_t>(residual)),
                            std::span(fast.data() + (f * (n_cb - 1) + j - 1) * 1024, static_cast<size_t>(residual)));
                worst_fast = std::min(worst_fast, c.cosine);
                max_fast = std::max(max_fast, c.max_abs);
                fast_argmax += c.argmax_ours == c.argmax_ref ? 1 : 0;
                ++fast_rows;
            }
            model->append_frame(rows, std::span(fr + 1, static_cast<size_t>(n_cb)));
            in.clear();
            model->backbone_inputs(rows, rows.size() - 1, rows.size(), in);
            session->run(0, in, out);
        }
        MESSAGE("backbone: ", n, " frames, worst cosine ", worst_slow, ", max |diff| ", max_slow, ", argmax agrees ",
                slow_argmax, "/", n, "; state worst cosine ", worst_hidden, "; predictor: ", fast_rows,
                " steps, worst cosine ", worst_fast, ", max |diff| ", max_fast, ", argmax agrees ", fast_argmax);
        const double floor = f32() ? 0.9999 : 0.995;
        CHECK(worst_slow > floor);
        CHECK(worst_hidden > floor);
        CHECK(worst_fast > floor);
        CHECK(slow_argmax >= n * (f32() ? 98 : 90) / 100);
        CHECK(fast_argmax >= fast_rows * (f32() ? 98 : 90) / 100);
    }

    TEST_CASE("codec: frames to audio, and a clip to frames at 44.1 kHz and from 24 kHz") {
        const auto m = manifest();
        auto runner = xs::SpeechRunner::create(speech_dir(), runner_options());
        const int64_t n_cb = runner->spec().codebooks;
        const std::vector<int32_t> codes = read_i32(fixtures() / m["decode"]["codes"]["file"].get<std::string>());
        const std::vector<float> ref = read_f32(fixtures() / m["decode"]["audio"]["file"].get<std::string>());
        const std::vector<float> audio = runner->decode(codes);
        REQUIRE(audio.size() == ref.size());
        double max_abs = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            max_abs = std::max(max_abs, std::abs(static_cast<double>(audio[i]) - ref[i]));
        const double snr = snr_db(audio, ref);
        MESSAGE("decode: ", codes.size() / static_cast<size_t>(n_cb), " frames, ", ref.size(), " samples, SNR ", snr,
                " dB, max |diff| ", max_abs);
        CHECK(snr > 40.0);

        for (const std::string name : {"enc44", "enc24"}) {
            CAPTURE(name);
            const auto& e = m["encode"][name];
            const std::vector<float> clip = read_f32(fixtures() / e["audio"]["file"].get<std::string>());
            const std::vector<int32_t> expect = read_i32(fixtures() / e["codes"]["file"].get<std::string>());
            const std::vector<int32_t> got = runner->encode_reference(clip, e["sample_rate"].get<int>());
            REQUIRE(got.size() == expect.size());
            std::vector<int> same(static_cast<size_t>(n_cb), 0);
            const int64_t frames = static_cast<int64_t>(got.size()) / n_cb;
            for (int64_t f = 0; f < frames; ++f) {
                for (int64_t i = 0; i < n_cb; ++i)
                    same[static_cast<size_t>(i)] += got[f * n_cb + i] == expect[f * n_cb + i];
            }
            std::string per;
            for (const int s : same)
                per += std::to_string(s) + " ";
            MESSAGE(name, ": ", frames, " frames, codes equal per codebook: ", per);
            CHECK(same[0] >= frames * 95 / 100);
            CHECK(same[1] >= frames * 90 / 100);
        }
    }

    TEST_CASE("greedy frames, from text alone and cloning a voice") {
        const auto m = manifest();
        auto runner = xs::SpeechRunner::create(speech_dir(), runner_options());
        const int64_t n_cb = runner->spec().codebooks;
        // A quantized backbone picks other frames now and then: greedy frames are compared, not held to the
        // reference's (the teacher-forced test holds it to its logits).
        const xs::DType down =
            xs::load_speech_model(speech_dir())->weights().get("model.layers.0.mlp.down_proj.weight").dtype;
        const bool quantized = !xs::is_float(down);
        xs::SpeechSampling greedy;
        greedy.temperature = 0;
        const auto leading = [&](const std::vector<int32_t>& ours, const std::vector<int32_t>& ref, int64_t n) {
            int64_t same = 0;
            while (same < n && std::equal(ours.begin() + same * n_cb, ours.begin() + (same + 1) * n_cb,
                                          ref.begin() + same * n_cb)) {
                ++same;
            }
            return same;
        };
        {
            const std::vector<int32_t> frames = read_i32(fixtures() / m["greedy"]["frames"]["file"].get<std::string>());
            const int64_t n = static_cast<int64_t>(frames.size()) / (1 + n_cb);
            xs::SpeechRequest r;
            r.text = m["text"];
            r.sampling = greedy;
            r.max_frames = n;
            const xs::SpeechResult res = runner->generate(r);
            const int64_t same = leading(res.codes, codes_of(frames, n_cb, n), std::min(n, res.frames));
            MESSAGE("greedy: ", same, " of ", n, " frames equal from the start");
            if (!quantized) CHECK(same >= (f32() ? n / 2 : 4));
        }
        {
            const auto& c = m["clone"];
            const std::vector<int32_t> frames = read_i32(fixtures() / c["frames"]["file"].get<std::string>());
            const int64_t n = static_cast<int64_t>(frames.size()) / (1 + n_cb);
            xs::SpeechReference ref;
            ref.text = c["ref_text"];
            ref.codes = read_i32(fixtures() / c["ref_codes"].get<std::string>());
            xs::SpeechRequest r;
            r.text = c["text"];
            r.references = {&ref, 1};
            r.sampling = greedy;
            r.max_frames = n;
            const xs::SpeechResult res = runner->generate(r);
            const int64_t same = leading(res.codes, codes_of(frames, n_cb, n), std::min(n, res.frames));
            MESSAGE("clone greedy: ", same, " of ", n, " frames equal from the start");
            if (!quantized) CHECK(same >= (f32() ? n / 2 : 4));
        }
        for (const auto& v : m.value("voices", nlohmann::json::array())) {
            if (!v.contains("frames")) continue;
            const std::vector<int32_t> frames = read_i32(fixtures() / v["frames"]["file"].get<std::string>());
            const int64_t n = static_cast<int64_t>(frames.size()) / (1 + n_cb);
            std::vector<xs::SpeechReference> refs;
            for (const auto& r : v["voices"]) {
                xs::SpeechReference& ref = refs.emplace_back();
                ref.speaker = r["speaker"];
                ref.text = r["text"];
                ref.codes = read_i32(fixtures() / r["codes"].get<std::string>());
            }
            xs::SpeechRequest r;
            r.text = v["text"];
            r.references = refs;
            r.sampling = greedy;
            r.max_frames = n;
            const xs::SpeechResult res = runner->generate(r);
            const int64_t same = leading(res.codes, codes_of(frames, n_cb, n), std::min(n, res.frames));
            MESSAGE(v["name"].get<std::string>(), " greedy: ", same, " of ", n, " frames equal from the start");
            if (!quantized) CHECK(same >= (f32() ? n / 2 : 4));
        }
    }

    TEST_CASE("the predictor's steps in one program draw the host steps' codes for a seed") {
        // The frame program draws on the device from the host sampler's stream: the frames of a sampled utterance
        // (vLLM-Omni's sampling, seed 42) equal the host steps' until a draw lands within rounding of a boundary.
        const auto m = manifest();
        xs::SpeechRequest r;
        r.text = m["text"];
        r.sampling = xs::load_speech_model(speech_dir())->spec().sampling;
        r.max_frames = 64;
        std::vector<int32_t> host, device;
        for (const bool on_device : {false, true}) {
            xs::SpeechRunnerOptions o = runner_options();
            o.predictor_on_device = on_device;
            auto runner = xs::SpeechRunner::create(speech_dir(), o);
            (on_device ? device : host) = runner->generate(r).codes;
        }
        const int64_t n_cb = 10;
        const int64_t frames = static_cast<int64_t>(std::min(host.size(), device.size())) / n_cb;
        int64_t same = 0;
        while (same < frames && std::equal(device.begin() + same * n_cb, device.begin() + (same + 1) * n_cb,
                                           host.begin() + same * n_cb)) {
            ++same;
        }
        MESSAGE("predictor on the device: ", same, " of ", frames, " sampled frames equal the host steps' from the ",
                "start (", host.size() / n_cb, " and ", device.size() / n_cb, " frames)");
        CHECK(same >= std::min<int64_t>(frames, 16));
    }

    TEST_CASE("a GGUF import holds the release's weights" *
              doctest::skip(env_or("XS_TEST_SPEECH_GGUF_DIR", "").empty())) {
        const std::filesystem::path pack = env_or("XS_TEST_SPEECH_GGUF_DIR", "");
        const auto config = nlohmann::json::parse(std::ifstream(speech_dir() / "config.json"));
        const xs::fish_s2::Config cfg = xs::fish_s2::parse_config(config, "config.json");
        const auto release = xs::fish_s2::open_release(speech_dir(), cfg);
        const auto gguf = xs::SafetensorsWeights::open_dir(pack);
        // q and k rows of every head in rotate-half order: row j of a head is the release's row order[j].
        const auto head_dim = [](const std::string& n) -> int64_t {
            const bool qk = n.find("q_proj") != std::string::npos || n.find("k_proj") != std::string::npos ||
                            n.find("q_norm") != std::string::npos || n.find("k_norm") != std::string::npos;
            if (qk) return 128;
            if (n.rfind("codec.", 0) == 0 && (n.ends_with(".wq.weight") || n.ends_with(".wk.weight"))) return 64;
            return 0;
        };
        int compared = 0, quantized = 0;
        double worst = 0;
        std::string worst_name;
        for (const std::string& name : gguf->names()) {
            CAPTURE(name);
            REQUIRE(release->contains(name));
            if (gguf->get(name).dtype == xs::DType::Block) {
                ++quantized;
                continue;
            }
            const xs::HostTensor a = xs::blocks::float_values(*gguf, name);
            const xs::HostTensor b = xs::blocks::float_values(*release, name);
            REQUIRE(a.numel() == b.numel());
            const int64_t hd = head_dim(name);
            const int64_t cols = a.numel() / std::max<int64_t>(1, a.dim(0));
            double peak = 0, diff = 0;
            for (int64_t i = 0; i < a.numel(); ++i) {
                int64_t j = i;
                if (hd > 0) {
                    const int64_t row = a.rank() == 1 ? i : i / cols, col = a.rank() == 1 ? 0 : i % cols;
                    const int64_t h = row / hd, r = row % hd;
                    const int64_t src = h * hd + (r < hd / 2 ? 2 * r : 2 * (r - hd / 2) + 1);
                    j = a.rank() == 1 ? src : src * cols + col;
                }
                peak = std::max(peak, std::abs(static_cast<double>(b.data<float>()[j])));
                diff = std::max(diff, std::abs(static_cast<double>(a.data<float>()[i]) - b.data<float>()[j]));
            }
            const double rel = diff / std::max(peak, 1e-30);
            if (rel > worst) {
                worst = rel;
                worst_name = name;
            }
            CHECK(rel <= 1.0 / 256);  // bfloat16 or float16 rounding of the release's float32
            ++compared;
        }
        MESSAGE(compared, " float tensors equal to the release's (the worst ", worst_name, ", ", worst,
                " of its peak), ", quantized, " quantized ones not compared");
    }
}

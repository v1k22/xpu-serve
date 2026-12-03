// The speech API (vLLM-Omni's /v1/audio/speech) against a fake model: the fields and their defaults, each refusal a
// 400 naming its field, the audio in every format with its headers and usage, the streams (Server-Sent Events and raw
// audio), voice cloning from a clip and from an uploaded voice, the voices endpoints, and the server around it.

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <thread>

#include <unistd.h>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "audio/audio.h"
#include "audio/sndfile_encode.h"
#include "server/server.h"
#include "server/speech_handlers.h"
#include "speech/service.h"
#include "util/base64.h"
#include "util/error.h"

namespace {

using Json = nlohmann::ordered_json;
namespace fs = std::filesystem;

constexpr int kRate = 8000;
constexpr int64_t kFrame = 400;  // samples a frame

xs::SpeechModelSpec fake_spec() {
    xs::SpeechModelSpec s;
    s.id = "fake-speaker";
    s.arch = "fake";
    s.sample_rate = kRate;
    s.samples_per_frame = kFrame;
    s.codebooks = 2;
    s.codebook_sizes = {16, 8};
    s.candidates = 17;
    s.max_context = 512;
    s.default_max_frames = 20;
    s.sampling = {0.8f, 0.9f, 30, 1.0f, 42};
    s.voices = {"default"};
    s.max_reference_seconds = 30;
    s.max_speakers = 4;
    return s;
}

// Two codes a second of the clip.
std::vector<int32_t> fake_encode(std::span<const float> samples, int rate) {
    const auto frames = std::max<int64_t>(1, static_cast<int64_t>(samples.size()) * 2 / rate);
    return std::vector<int32_t>(static_cast<size_t>(2 * frames), 3);
}

// The voice references of the last request the fake served: speaker, transcript, frames.
struct SeenVoice {
    int speaker;
    std::string text;
    int64_t frames;
    bool operator==(const SeenVoice&) const = default;
};
std::vector<SeenVoice> g_seen;

// One frame a word of the text (at most max_frames: then truncated), a tone whose pitch is the seed's and whose
// loudness says whether a voice was cloned. "BOOM" breaks the device after a frame.
xs::SpeechResult fake_generate(const xs::SpeechRequest& r, const xs::AudioSink& sink) {
    xs::SpeechResult out;
    int64_t words = 1;
    for (const char c : r.text)
        words += c == ' ' ? 1 : 0;
    const int64_t limit = r.max_frames > 0 ? r.max_frames : 20;
    out.frames = std::min(words, limit);
    out.truncated = words > limit;
    out.text_tokens = words;
    g_seen.clear();
    for (const xs::SpeechReference& ref : r.references) {
        const auto frames = static_cast<int64_t>(ref.codes.empty() ? fake_encode(ref.samples, ref.sample_rate).size()
                                                                   : ref.codes.size()) /
                            2;
        out.reference_frames += frames;
        g_seen.push_back({ref.speaker, ref.text, frames});
    }
    const float level = r.references.empty() ? 0.5f : 0.25f;
    for (int64_t f = 0; f < out.frames; ++f) {
        std::vector<float> piece;
        for (int64_t i = 0; i < kFrame; ++i) {
            piece.push_back(level * std::sin(static_cast<float>((f * kFrame + i) * (r.sampling.seed % 7 + 1)) * 0.05f));
        }
        out.audio.insert(out.audio.end(), piece.begin(), piece.end());
        if (sink && !sink(piece)) break;
        if (r.text == "BOOM") xs::fail("the device fell over");
    }
    out.timing.total_ms = 1.0;
    return out;
}

struct Fixture {
    fs::path dir = fs::temp_directory_path() / ("xs_speech_voices_" + std::to_string(::getpid()));
    std::unique_ptr<xs::SpeechService> service;
    Fixture() {
        fs::remove_all(dir);
        service = std::make_unique<xs::SpeechService>(fake_spec(), fake_generate, fake_encode, nullptr,
                                                      std::make_unique<xs::VoiceStore>(dir, fake_spec().voices));
    }
    ~Fixture() {
        service.reset();
        fs::remove_all(dir);
    }
};

xs::server::SpeechApiRequest parse(const std::string& body, const xs::VoiceStore& voices) {
    return xs::server::parse_speech_request(Json::parse(body), fake_spec(), voices);
}

void refused(const std::string& body, const xs::VoiceStore& voices, const std::string& field,
             const std::string& words) {
    CAPTURE(body);
    try {
        parse(body, voices);
        FAIL("accepted");
    } catch (const xs::server::InvalidRequest& e) {
        CHECK(e.param() == field);
        CHECK(std::string(e.what()).find(words) != std::string::npos);
    }
}

class RunningServer {
public:
    explicit RunningServer(xs::SpeechService& service)
        : server_(service, options()), thread_([this] { server_.run(); }) {
        REQUIRE(server_.wait_until_listening(5000));
    }
    ~RunningServer() {
        server_.stop();
        thread_.join();
    }
    httplib::Client client() const { return httplib::Client("127.0.0.1", server_.bound_port()); }

private:
    static xs::server::ServerOptions options() {
        xs::server::ServerOptions o;
        o.port = 0;
        return o;
    }
    xs::server::Server server_;
    std::thread thread_;
};

std::string wav_clip(float seconds) {
    xs::audio::Audio a;
    a.sample_rate = 16000;
    for (int i = 0; i < static_cast<int>(seconds * 16000); ++i)
        a.samples.push_back(0.3f * std::sin(i * 0.02f));
    const std::vector<uint8_t> bytes = xs::audio::encode_wav(a);
    return {bytes.begin(), bytes.end()};
}

std::string data_url(const std::string& wav) {
    return "data:audio/wav;base64," +
           xs::base64_encode(std::span(reinterpret_cast<const uint8_t*>(wav.data()), wav.size()));
}

}  // namespace

TEST_SUITE("speech http") {
    TEST_CASE("fields: the model's defaults, vLLM's sampling overrides, streaming and formats") {
        Fixture fx;
        const xs::VoiceStore& v = fx.service->voices();
        xs::server::SpeechApiRequest r = parse(R"({"input": "hello there", "voice": "default"})", v);
        CHECK(r.speech.text == "hello there");
        CHECK(r.format == "wav");
        CHECK(r.stream == xs::server::SpeechApiRequest::Stream::None);
        CHECK(r.speech.sampling.temperature == doctest::Approx(0.8));
        CHECK(r.speech.sampling.top_p == doctest::Approx(0.9));
        CHECK(r.speech.sampling.top_k == 30);
        CHECK(r.speech.sampling.seed == 42);
        CHECK(r.references.empty());
        r = parse(R"({"input": "x", "temperature": 0.005, "repetition_penalty": 1.2, "seed": -1, "max_new_tokens": 9,
                      "extra_params": {"temperature": 1.5, "top_p": 0.5, "top_k": -1, "repetition_penalty": 1.1}})",
                  v);
        CHECK(r.speech.sampling.temperature == doctest::Approx(0.01));  // the top level wins, raised to 0.01
        CHECK(r.speech.sampling.top_p == doctest::Approx(0.5));
        CHECK(r.speech.sampling.top_k == 0);  // -1: all
        CHECK(r.speech.sampling.repetition_penalty == doctest::Approx(1.2));
        CHECK(r.speech.sampling.seed == ~uint64_t{0});
        CHECK(r.speech.max_frames == 9);
        CHECK(parse(R"({"input": "x", "stream": true})", v).stream == xs::server::SpeechApiRequest::Stream::Sse);
        CHECK(parse(R"({"input": "x", "stream_format": "audio", "response_format": "pcm"})", v).stream ==
              xs::server::SpeechApiRequest::Stream::Audio);
        CHECK(parse(R"({"input": "x", "voice": {"id": "Default"}, "speed": 0.5, "sample_rate": 16000,
                        "response_format": "flac", "language": "Auto", "cache_salt": "a", "watermarking": false})",
                    v)
                  .speed == doctest::Approx(0.5));
    }

    TEST_CASE("refusals name the field") {
        Fixture fx;
        const xs::VoiceStore& v = fx.service->voices();
        refused(R"({"voice": "default"})", v, "input", "'input' is required");
        refused(R"({"input": "  "})", v, "input", "cannot be empty");
        refused(R"({"input": "x", "voice": "alloy"})", v, "voice", "Unknown voice 'alloy'");
        refused(R"({"input": "x", "response_format": "aac"})", v, "response_format", "not supported");
        refused(R"({"input": "x", "speed": 5})", v, "speed", "<= 4");
        refused(R"({"input": "x", "stream": true, "response_format": "mp3"})", v, "response_format", "pcm or wav");
        refused(R"({"input": "x", "stream": true, "speed": 2})", v, "speed", "1.0");
        refused(R"({"input": "x", "stream": true, "sample_rate": 16000})", v, "sample_rate", "not streamed");
        refused(R"({"input": "x", "instructions": "softly"})", v, "instructions", "[whisper]");
        refused(R"({"input": "x", "task_type": "Base"})", v, "task_type", "Qwen3-TTS");
        refused(R"({"input": "x", "language": "English"})", v, "language", "Qwen3-TTS");
        refused(R"({"input": "x", "x_vector_only_mode": true})", v, "x_vector_only_mode", "not supported");
        refused(R"({"input": "x", "word_timestamps": true})", v, "word_timestamps", "forced aligner");
        refused(R"({"input": "x", "temperature": 2.5})", v, "temperature", "<= 2");
        refused(R"({"input": "x", "repetition_penalty": 0})", v, "repetition_penalty", "> 0");
        refused(R"({"input": "x", "extra_params": {"min_p": 0.2}})", v, "extra_params.min_p", "not read");
        refused(R"({"input": "x", "extra_params": {"top_p": 0}})", v, "extra_params.top_p", "> 0");
        refused(R"({"input": "x", "max_new_tokens": 0})", v, "max_new_tokens", "1 to 512");
        refused(R"({"input": "x", "ref_text": "hello"})", v, "ref_text", "neither is given");
        refused(R"({"input": "x", "ref_audio": "https://example.com/a.wav", "ref_text": "a"})", v, "ref_audio",
                "does not fetch");
        refused(R"({"input": "x", "ref_audio": "file:///etc/passwd", "ref_text": "a"})", v, "ref_audio",
                "no local files");
        refused(R"({"input": "x", "ref_audio": "data:audio/wav;base64,AAAA", "ref_text": "a"})", v, "ref_audio",
                "cannot be read");
        refused(Json{{"input", "x"}, {"ref_audio", data_url(wav_clip(1))}}.dump(), v, "ref_text",
                "requires 'ref_text'");
        refused(Json{{"input", "x"}, {"ref_audio", data_url(wav_clip(31))}, {"ref_text", "a"}}.dump(), v, "ref_audio",
                "at most 30 s");
        refused(R"({"input": "x", "colour": "blue"})", v, "colour", "not a field of the speech API");
    }

    TEST_CASE("a voice per speaker: arrays, entry i speaker i's; strings as before") {
        Fixture fx;
        const xs::VoiceStore& v = fx.service->voices();
        const std::string one = data_url(wav_clip(1)), two = data_url(wav_clip(2));
        // Speakers 0 and 2 cloned, 1 left to the model; null and "" both mean none.
        xs::server::SpeechApiRequest r = parse(Json{{"input", "<|speaker:0|>a\n<|speaker:1|>b\n<|speaker:2|>c"},
                                                    {"ref_audio", {one, nullptr, two}},
                                                    {"ref_text", {"first", "", "third"}},
                                                    {"voice", {"default", "Default"}}}
                                                   .dump(),
                                               v);
        REQUIRE(r.references.size() == 2);
        CHECK(r.references[0].speaker == 0);
        CHECK(r.references[0].text == "first");
        CHECK(r.references[0].samples.size() == 16000);
        CHECK(r.references[1].speaker == 2);
        CHECK(r.references[1].text == "third");
        CHECK(r.references[1].samples.size() == 32000);
        CHECK(r.references[1].cache_key.empty());  // a clip is kept by its content
        // Speaker 1 alone; a one-entry array is speaker 0's like a string.
        r = parse(Json{{"input", "x"}, {"ref_audio", {"", one}}, {"ref_text", {nullptr, "second"}}}.dump(), v);
        REQUIRE(r.references.size() == 1);
        CHECK(r.references[0].speaker == 1);
        r = parse(Json{{"input", "x"}, {"ref_audio", {one}}, {"ref_text", "only"}}.dump(), v);
        REQUIRE(r.references.size() == 1);
        CHECK(r.references[0].speaker == 0);
        CHECK(parse(R"({"input": "x", "voice": ["default", null, ""], "ref_audio": [null]})", v).references.empty());
        // Entries that name nothing may run past the model's speakers (arrays up to the text's largest tag).
        r = parse(Json{{"input", "x"},
                       {"voice", {"default", nullptr, "", "default", "DEFAULT", nullptr, "default"}},
                       {"ref_audio", {one, nullptr, nullptr, nullptr, "", nullptr}},
                       {"ref_text", {"first", "", nullptr, nullptr, nullptr, ""}}}
                      .dump(),
                  v);
        CHECK(r.references.size() == 1);

        // Errors name the entry.
        refused(Json{{"input", "x"}, {"ref_audio", {nullptr, one}}}.dump(), v, "ref_text[1]",
                "requires 'ref_text' (transcript of the reference audio) (speaker 1)");
        refused(R"({"input": "x", "ref_text": ["", "words"]})", v, "ref_text[1]", "speaker 1's clip or uploaded voice");
        refused(R"({"input": "x", "voice": ["default", "bob"]})", v, "voice[1]", "Unknown voice 'bob' (speaker 1)");
        refused(R"({"input": "x", "ref_audio": [null, 1]})", v, "ref_audio[1]", "must be a string, or an array");
        refused(R"({"input": "x", "voice": [["a"]]})", v, "voice[0]", "or an array of them");
        refused(R"({"input": "x", "voice": null, "ref_audio": "abc", "ref_text": ["t"]})", v, "ref_audio[0]",
                "base64 data: URL");  // a string beside an array: speaker 0's entry
        refused(Json{{"input", "x"}, {"ref_audio", {nullptr, "abc"}}, {"ref_text", {nullptr, "t"}}}.dump(), v,
                "ref_audio[1]", "base64 data: URL");
        refused(Json{{"input", "x"},
                     {"ref_audio", {nullptr, nullptr, nullptr, nullptr, one}},
                     {"ref_text", {nullptr, nullptr, nullptr, nullptr, "t"}}}
                    .dump(),
                v, "ref_audio[4]", "takes a voice for speakers 0 to 3; speaker 4 has one");
        refused(R"({"input": "x", "voice": [null, null, null, null, "bob"]})", v, "voice[4]",
                "speakers 0 to 3; speaker 4");
        refused(Json{{"input", "x"}, {"ref_audio", {nullptr, data_url(wav_clip(31))}}, {"ref_text", {"", "a"}}}.dump(),
                v, "ref_audio[1]", "'ref_audio' entry 1 is 31 s long");
        // A model without a voice per speaker takes one entry.
        xs::SpeechModelSpec single = fake_spec();
        single.max_speakers = 0;
        try {
            xs::server::parse_speech_request(Json{{"input", "x"}, {"ref_audio", {one, one}}, {"ref_text", {"a", "b"}}},
                                             single, v);
            FAIL("accepted");
        } catch (const xs::server::InvalidRequest& e) {
            CHECK(e.param() == "ref_audio[1]");
            CHECK(std::string(e.what()).find("takes a voice for speaker 0 only") != std::string::npos);
        }
    }

    TEST_CASE("the audio in every format, its headers and usage; the same request gives the same bytes") {
        Fixture fx;
        RunningServer srv(*fx.service);
        httplib::Client c = srv.client();
        const auto speak = [&](const Json& body) {
            return c.Post("/v1/audio/speech", body.dump(), "application/json");
        };
        auto res = speak({{"input", "one two three four"}});
        REQUIRE(res);
        REQUIRE(res->status == 200);
        CHECK(res->get_header_value("Content-Type") == "audio/wav");
        CHECK(res->get_header_value("x-audio-sample-rate") == "8000");
        CHECK(res->get_header_value("x-audio-channels") == "1");
        CHECK(res->get_header_value("x-audio-duration-seconds") == "0.200");  // 4 frames of 400 samples at 8 kHz
        CHECK(res->get_header_value("x-audio-truncated") == "false");
        CHECK(res->get_header_value("x-vllm-omni-input-tokens") == "4");
        CHECK(res->get_header_value("x-vllm-omni-output-tokens") == "4");
        CHECK(res->get_header_value("x-vllm-omni-total-tokens") == "8");
        CHECK(res->get_header_value("Server-Timing").find("prefill;dur=") != std::string::npos);
        REQUIRE(res->body.size() == 44 + 4 * kFrame * 2);
        CHECK(res->body.substr(0, 4) == "RIFF");
        const xs::audio::Audio back =
            xs::audio::decode(std::span(reinterpret_cast<const uint8_t*>(res->body.data()), res->body.size()));
        CHECK(back.sample_rate == kRate);
        CHECK(back.samples.size() == 4 * kFrame);
        CHECK(speak({{"input", "one two three four"}})->body == res->body);
        CHECK(speak({{"input", "one two three four"}, {"seed", 3}})->body != res->body);

        auto pcm = speak({{"input", "one two three four"}, {"response_format", "pcm"}});
        CHECK(pcm->get_header_value("Content-Type") == "audio/pcm");
        CHECK(pcm->body == res->body.substr(44));
        auto cut = speak({{"input", "one two three four"}, {"max_new_tokens", 2}});
        CHECK(cut->get_header_value("x-audio-truncated") == "true");
        CHECK(cut->get_header_value("x-vllm-omni-output-tokens") == "2");
        auto slow = speak({{"input", "one two three four"}, {"speed", 0.5}, {"sample_rate", 16000}});
        REQUIRE(slow->status == 200);
        CHECK(slow->get_header_value("x-audio-sample-rate") == "16000");
        CHECK(slow->get_header_value("x-audio-duration-seconds") == "0.400");
        for (const std::string format : {"flac", "mp3", "opus"}) {
            CAPTURE(format);
            auto r = speak({{"input", "one two three four"}, {"response_format", format}});
            const auto e = xs::audio::encoder_unavailable(format == "flac"  ? xs::audio::Encoding::Flac
                                                          : format == "mp3" ? xs::audio::Encoding::Mp3
                                                                            : xs::audio::Encoding::Opus);
            if (e) {
                CHECK(r->status == 400);
                continue;
            }
            REQUIRE(r->status == 200);
            CHECK(r->get_header_value("Content-Type") == (format == "flac"  ? "audio/flac"
                                                          : format == "mp3" ? "audio/mpeg"
                                                                            : "audio/ogg"));
            CHECK(r->get_header_value("x-audio-sample-rate") == (format == "opus" ? "48000" : "8000"));
        }
        auto boom = speak({{"input", "BOOM"}});
        CHECK(boom->status == 500);
    }

    TEST_CASE("streams: Server-Sent Events and raw audio, the same samples as the whole file") {
        Fixture fx;
        RunningServer srv(*fx.service);
        httplib::Client c = srv.client();
        const Json body{{"input", "one two three"}, {"response_format", "pcm"}};
        const std::string whole = c.Post("/v1/audio/speech", body.dump(), "application/json")->body;
        Json sse_body = body;
        sse_body["stream"] = true;
        auto sse = c.Post("/v1/audio/speech", sse_body.dump(), "application/json");
        REQUIRE(sse->status == 200);
        CHECK(sse->get_header_value("Content-Type").find("text/event-stream") == 0);
        std::string pcm;
        int deltas = 0;
        Json done;
        std::istringstream lines(sse->body);
        for (std::string line; std::getline(lines, line);) {
            if (line.rfind("data: ", 0) != 0) continue;
            const Json e = Json::parse(line.substr(6));
            if (e["type"] == "speech.audio.delta") {
                ++deltas;
                CHECK(e["sample_rate"] == kRate);
                CHECK(e["response_format"] == "pcm");
                const auto bytes = xs::base64_decode(e["audio"].get<std::string>());
                pcm.append(bytes->begin(), bytes->end());
            } else {
                done = e;
            }
        }
        CHECK(deltas == 3);
        CHECK(pcm == whole);
        CHECK(done["type"] == "speech.audio.done");
        CHECK(done["duration"].get<double>() == doctest::Approx(0.15));
        CHECK(done["usage"]["output_tokens"] == 3);
        CHECK(done["truncated"] == false);

        Json raw_body = body;
        raw_body["stream_format"] = "audio";
        raw_body["response_format"] = "wav";
        auto raw = c.Post("/v1/audio/speech", raw_body.dump(), "application/json");
        REQUIRE(raw->status == 200);
        CHECK(raw->get_header_value("x-audio-sample-rate") == "8000");
        CHECK(raw->body.substr(0, 4) == "RIFF");
        CHECK(raw->body.substr(4, 4) == std::string(4, '\xff'));
        CHECK(raw->body.substr(44) == whole);

        Json bad = sse_body;
        bad["input"] = "BOOM";
        auto err = c.Post("/v1/audio/speech", bad.dump(), "application/json");
        CHECK(err->body.find("event: speech.audio.error") != std::string::npos);
        CHECK(err->body.find("\"partial_audio\":true") != std::string::npos);
    }

    TEST_CASE("voices: upload, list, clone by name, delete; kept across a restart") {
        Fixture fx;
        RunningServer srv(*fx.service);
        httplib::Client c = srv.client();
        CHECK(Json::parse(c.Get("/v1/audio/voices")->body) ==
              Json::parse(R"({"voices": ["default"], "uploaded_voices": []})"));
        const std::string clip = wav_clip(2);
        httplib::UploadFormDataItems form{{"audio_sample", clip, "me.wav", "audio/wav"},
                                          {"consent", "yes", "", ""},
                                          {"name", "MyVoice", "", ""},
                                          {"ref_text", "the words", "", ""}};
        auto up = c.Post("/v1/audio/voices", form);
        REQUIRE(up->status == 200);
        const Json voice = Json::parse(up->body)["voice"];
        CHECK(voice["name"] == "myvoice");
        CHECK(voice["ref_text"] == "the words");
        CHECK(voice["file_size"] == clip.size());
        const Json list = Json::parse(c.Get("/v1/audio/voices")->body);
        CHECK(list["voices"] == Json::parse(R"(["default", "myvoice"])"));
        CHECK(list["uploaded_voices"].size() == 1);
        // Cloned: the fake speaks more quietly and counts the reference's frames (4: two a second).
        auto cloned =
            c.Post("/v1/audio/speech", Json{{"input", "a b"}, {"voice", "MyVoice"}}.dump(), "application/json");
        REQUIRE(cloned->status == 200);
        CHECK(cloned->get_header_value("x-vllm-omni-input-audio-tokens") == "4");
        auto inline_clip = c.Post(
            "/v1/audio/speech", Json{{"input", "a b"}, {"ref_audio", data_url(clip)}, {"ref_text", "the words"}}.dump(),
            "application/json");
        REQUIRE(inline_clip->status == 200);
        CHECK(inline_clip->get_header_value("x-vllm-omni-input-audio-tokens") == "4");
        CHECK(inline_clip->body == cloned->body);
        // A voice per speaker: the uploaded voice for speaker 0, a clip for speaker 2, frames added up; a speaker
        // with both is refused.
        auto both = c.Post("/v1/audio/speech",
                           Json{{"input", "<|speaker:0|>a <|speaker:2|>b"},
                                {"voice", {"myvoice"}},
                                {"ref_audio", {nullptr, nullptr, data_url(wav_clip(3))}},
                                {"ref_text", {nullptr, nullptr, "a clip"}}}
                               .dump(),
                           "application/json");
        REQUIRE(both->status == 200);
        CHECK(both->get_header_value("x-vllm-omni-input-audio-tokens") == "10");
        CHECK(g_seen == std::vector<SeenVoice>{{0, "the words", 4}, {2, "a clip", 6}});
        auto clash = c.Post(
            "/v1/audio/speech",
            Json{{"input", "a"}, {"voice", {"myvoice"}}, {"ref_audio", {data_url(clip)}}, {"ref_text", {"t"}}}.dump(),
            "application/json");
        CHECK(clash->status == 400);
        CHECK(Json::parse(clash->body)["error"]["param"] == "ref_audio[0]");
        CHECK(Json::parse(clash->body)["error"]["message"].get<std::string>().find("speaker 0 has both") !=
              std::string::npos);
        // Refused uploads: a reserved name, no audio, a field the API does not have.
        httplib::UploadFormDataItems reserved{
            {"audio_sample", clip, "me.wav", "audio/wav"}, {"consent", "yes", "", ""}, {"name", "Default", "", ""}};
        CHECK(c.Post("/v1/audio/voices", reserved)->status == 400);
        httplib::UploadFormDataItems noise{
            {"audio_sample", "not audio", "x.wav", "audio/wav"}, {"consent", "yes", "", ""}, {"name", "x", "", ""}};
        CHECK(c.Post("/v1/audio/voices", noise)->status == 400);
        // A new store over the directory reads the voice back.
        const xs::VoiceStore again(fx.dir, {"default"});
        REQUIRE(again.get("MYVOICE"));
        CHECK(again.get("myvoice")->clip.samples.size() == 32000);
        CHECK(c.Delete("/v1/audio/voices/myvoice")->status == 200);
        auto gone = c.Delete("/v1/audio/voices/myvoice");
        CHECK(gone->status == 404);
        CHECK(Json::parse(gone->body)["error"] == "Voice 'myvoice' not found");
        CHECK(
            c.Post("/v1/audio/speech", Json{{"input", "a"}, {"voice", "myvoice"}}.dump(), "application/json")->status ==
            400);
    }

    TEST_CASE("the server: models, ready, health, and no chat routes") {
        Fixture fx;
        RunningServer srv(*fx.service);
        httplib::Client c = srv.client();
        const Json models = Json::parse(c.Get("/v1/models")->body);
        CHECK(models["data"][0]["id"] == "fake-speaker");
        CHECK(c.Get("/health")->status == 200);
        for (int i = 0; i < 100 && c.Get("/ready")->status != 200; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(c.Get("/ready")->status == 200);
        CHECK(c.Post("/v1/chat/completions", "{}", "application/json")->status == 404);
    }
}

TEST_CASE("pcm16: libsndfile's conversion of float, as vLLM-Omni writes it") {
    std::vector<uint8_t> out;
    xs::audio::append_pcm16(std::vector<float>{0.0f, 1.0f, -1.0f, 2.0f, 0.5f, -0.25f, 3.0518e-05f, -1.6e-05f}, out);
    std::vector<int16_t> v(out.size() / 2);
    std::memcpy(v.data(), out.data(), out.size());
    // 1 is clipped below 1 (32767), -1 is -32768, the rest x * 2^31 rounded, then shifted right 16 (floor).
    CHECK(v == std::vector<int16_t>{0, 32767, -32768, 32767, 16384, -8192, 1, -1});
    const std::vector<uint8_t> h = xs::audio::pcm16_wav_header(44100, std::nullopt);
    REQUIRE(h.size() == 44);
    CHECK(std::string(h.begin() + 4, h.begin() + 8) == std::string(4, '\xff'));
    CHECK(xs::audio::pcm16_wav_header(44100, 10)[40] == 10);
}

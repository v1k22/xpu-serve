#include <doctest/doctest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "chat/qwen4_encoding.h"
#include "chat/qwen4_pyjson.h"
#include "util/error.h"

namespace q4 = xs::chat::qwen4;
namespace py = xs::chat::qwen4::py;
using nlohmann::ordered_json;

namespace {

// Fixtures are read with the Python-faithful reader: they hold NaN, Infinity and integers beyond 64 bits, as the
// generator's Python values do.
// XS_QWEN4_ENCODING_CASES names another file of cases (e.g. a larger random set from the generator's --random/--seed).
ordered_json read_fixture(const std::string& name) {
    const char* other = std::getenv("XS_QWEN4_ENCODING_CASES");
    std::ifstream in(other != nullptr ? std::filesystem::path(other)
                                      : std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/chat" / name,
                     std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "missing fixture ", name, ": run tests/parity/chat/gen_qwen4_encoding_cases.py");
    std::stringstream ss;
    ss << in.rdbuf();
    return py::loads(ss.str());
}

std::optional<bool> preserve_option(const ordered_json& options) {
    const auto it = options.find("preserve_thinking");
    if (it == options.end()) return true;
    if (it->is_null()) return std::nullopt;
    return it->get<bool>();
}

q4::Media media_of_tag(const std::string& tag) {
    if (tag.ends_with("/image")) return q4::Media::image;
    if (tag.ends_with("/video")) return q4::Media::video;
    if (tag.ends_with("/audio")) return q4::Media::audio;
    return q4::Media::none;
}

std::string show(const std::string& s) {
    return py::repr(ordered_json(s));
}

}  // namespace

TEST_SUITE("chat qwen4 encoding parity") {
    TEST_CASE("segments match the reference encoder byte for byte, refusals included") {
        const ordered_json cases = read_fixture("qwen4_encoding_cases.json");
        REQUIRE(cases.size() >= 200);
        size_t passed = 0, encoded = 0, refused = 0, normalized_checked = 0, media_checked = 0;
        for (const ordered_json& c : cases) {
            const std::string name = c["name"].get<std::string>();
            CAPTURE(name);
            const ordered_json& options = c["options"];
            const ordered_json& expected = c["expected"];
            std::vector<q4::Segment> segs;
            std::string error;
            try {
                const bool agp =
                    options.contains("add_generation_prompt") && options["add_generation_prompt"].get<bool>();
                segs = q4::encode(c["messages"], c["tools"], q4::options_from_kwargs(options, agp));
            } catch (const xs::Error& e) {
                error = e.what();
            }
            bool ok = true;
            if (expected.contains("error")) {
                ++refused;
                if (error.empty()) {
                    ok = false;
                    FAIL_CHECK("the reference refuses (", expected["error"].get<std::string>(),
                               ") but the port encodes");
                }
            } else {
                ++encoded;
                const ordered_json& want = expected["segments"];
                if (!error.empty()) {
                    ok = false;
                    FAIL_CHECK("the port refuses: ", error);
                } else if (want.size() != segs.size()) {
                    ok = false;
                    FAIL_CHECK(segs.size(), " segments for the reference's ", want.size(),
                               "\n  port: ", show(q4::render_string(segs)));
                }
                for (size_t i = 0; ok && i < segs.size(); ++i) {
                    const std::string& text = want[i][0].get_ref<const std::string&>();
                    const bool special = want[i][1].get<bool>();
                    const std::string tag = want[i][2].get<std::string>();
                    if (segs[i].text != text || segs[i].allow_special != special) {
                        ok = false;
                        FAIL_CHECK("segment ", i, " (", tag, "): port ", show(segs[i].text),
                                   " special=", segs[i].allow_special, ", reference ", show(text),
                                   " special=", special);
                    }
                    const q4::Media kind = media_of_tag(tag);
                    if (segs[i].media != kind) {
                        ok = false;
                        FAIL_CHECK("segment ", i, " (", tag, ") has the wrong media kind");
                    }
                    if (kind != q4::Media::none) {
                        // The placeholder names the part it stands for in the caller's messages.
                        const ordered_json& part = c["messages"][segs[i].message]["content"][segs[i].part];
                        const std::string type = part["type"].get<std::string>();
                        CHECK(media_of_tag("/" + type.substr(0, type.find('_'))) == kind);
                        ++media_checked;
                    }
                }
            }
            if (c.contains("normalized")) {
                const std::string mine = py::dumps(q4::normalize_messages(c["messages"], preserve_option(options)));
                if (mine != py::dumps(c["normalized"])) {
                    ok = false;
                    FAIL_CHECK("normalize_messages differs:\n  port: ", mine,
                               "\n  reference: ", py::dumps(c["normalized"]));
                }
                ++normalized_checked;
            }
            passed += ok;
        }
        MESSAGE("qwen4 encoding: ", passed, "/", cases.size(), " cases match (", encoded, " encoded, ", refused,
                " refused by the reference); ", normalized_checked, " normalized views and ", media_checked,
                " media placeholders checked");
        CHECK(passed == cases.size());
    }
}

TEST_SUITE("chat qwen4 encoding") {
    const ordered_json kUser = ordered_json::parse(
        R"([{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}])");

    TEST_CASE("the README's example: a typed <think> stays data, the generation prompt opens a thought") {
        q4::EncodeOptions o;
        o.add_generation_prompt = true;
        o.reasoning_effort = "high";
        const auto segs = q4::encode(kUser, nullptr, o);
        CHECK(q4::render_string(segs) ==
              "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python "
              "function to merge two sorted linked lists. <think><|im_end|>\n<|im_start|>assistant\n<think>");
        REQUIRE(segs.size() == 8);
        CHECK(segs[4].text == "Write a Python function to merge two sorted linked lists. <think>");
        CHECK_FALSE(segs[4].allow_special);
        CHECK(segs[7].text == "<think>");
        CHECK(segs[7].allow_special);
    }

    TEST_CASE("thinking off prefills an empty think block") {
        q4::EncodeOptions o;
        o.add_generation_prompt = true;
        o.enable_thinking = false;
        CHECK(q4::render_string(q4::encode(kUser, nullptr, o)).ends_with("<|im_start|>assistant\n<think></think>"));
    }

    TEST_CASE("conflicting and unsupported thinking controls are refused with the values named") {
        CHECK(q4::normalize_thinking_controls(std::nullopt, std::nullopt) == "high");
        CHECK(q4::normalize_thinking_controls(false, std::nullopt) == "off");
        CHECK(q4::normalize_thinking_controls(true, "low") == "low");
        CHECK_THROWS_WITH_AS(q4::normalize_thinking_controls(false, "low"),
                             doctest::Contains("enable_thinking=False reasoning_effort='low'"), xs::Error);
        CHECK_THROWS_WITH_AS(q4::normalize_thinking_controls(true, "off"), doctest::Contains("conflict"), xs::Error);
        CHECK_THROWS_WITH_AS(q4::normalize_thinking_controls(std::nullopt, "medium"),
                             doctest::Contains("unsupported reasoning_effort value: 'medium'"), xs::Error);
        CHECK_THROWS_AS(q4::options_from_kwargs({{"enable_thinking", "yes"}}, true), xs::Error);
        CHECK_THROWS_AS(q4::options_from_kwargs({{"preserve_thinking", 1}}, true), xs::Error);
        CHECK_THROWS_AS(q4::options_from_kwargs({{"reasoning_effort", 5}}, true), xs::Error);
        const q4::EncodeOptions o = q4::options_from_kwargs({{"preserve_thinking", nullptr}, {"other", 1}}, true);
        CHECK_FALSE(o.preserve_thinking.has_value());
        CHECK(o.add_generation_prompt);
    }

    TEST_CASE("errors name the message and field") {
        const ordered_json bad_args = ordered_json::parse(R"([{"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}])");
        CHECK_THROWS_WITH_AS(
            q4::encode(bad_args, nullptr, {}),
            doctest::Contains("messages[1].tool_calls[0].function.arguments: tool arguments not valid JSON"),
            xs::Error);
        const ordered_json bad_role = ordered_json::parse(R"([{"role": "function", "content": "x"}])");
        CHECK_THROWS_WITH_AS(q4::encode(bad_role, nullptr, {}),
                             doctest::Contains("messages[0]: unsupported message role: 'function'"), xs::Error);
        const ordered_json bad_part =
            ordered_json::parse(R"([{"role": "user", "content": [{"type": "input_audio"}]}])");
        CHECK_THROWS_WITH_AS(q4::encode(bad_part, nullptr, {}),
                             doctest::Contains("messages[0].content[0]: unsupported content part type: 'input_audio'"),
                             xs::Error);
    }

    TEST_CASE("media placeholders: kinds, sources in the caller's messages, and the hook") {
        // The tool results come back in call order, so the video (answering call b, listed first) follows the image.
        const ordered_json messages = ordered_json::parse(R"([
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}},
                                         {"type": "text", "text": "and"}, {"type": "audio", "audio": "a.wav"}]},
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"}},
                                                 {"id": "b", "function": {"name": "g", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": [{"type": "video", "video": "v.mp4"}]},
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "image", "image": "i.png"}]}])");
        q4::EncodeOptions o;
        auto segs = q4::encode(messages, nullptr, o);
        std::vector<q4::Segment> media;
        for (const auto& s : segs) {
            if (s.media != q4::Media::none) media.push_back(s);
        }
        REQUIRE(media.size() == 4);
        CHECK(media[0].media == q4::Media::image);
        CHECK(media[0].message == 0);
        CHECK(media[0].part == 0);
        CHECK(media[1].media == q4::Media::audio);
        CHECK(media[1].text == "<|audio_start|><|audio_pad|><|audio_end|>");
        CHECK(media[2].media == q4::Media::image);  // the second tool result, moved first
        CHECK(media[2].message == 3);
        CHECK(media[3].media == q4::Media::video);
        CHECK(media[3].message == 2);

        std::vector<std::string> seen;
        o.media_hook = [&](const q4::MediaRef& ref) {
            REQUIRE(ref.content_part != nullptr);
            seen.push_back((*ref.content_part)["type"].get<std::string>() + "#" + std::to_string(ref.index));
            if (ref.kind == q4::Media::image) return std::string("<|image_pad|><|image_pad|>");
            if (ref.kind == q4::Media::video)
                return std::string("<0.3 seconds><|vision_start|><|video_pad|><|vision_end|>");
            return std::string("<|audio_pad|>");
        };
        segs = q4::encode(messages, nullptr, o);
        CHECK(seen == std::vector<std::string>{"image_url#0", "audio#0", "image#1", "video#0"});
        std::string all = q4::render_string(segs);
        CHECK(all.find("<|vision_start|><|image_pad|><|image_pad|><|vision_end|>") != std::string::npos);
        CHECK(all.find("<|vision_start|><0.3 seconds><|vision_start|><|video_pad|><|vision_end|><|vision_end|>") !=
              std::string::npos);
    }

    TEST_CASE("key order is the caller's: tool schemas and dict arguments print in it") {
        const std::string tool = R"({"type": "function", "function": {"name": "z", )"
                                 R"("parameters": {"type": "object", "properties": {"b": {}, "a": {}}}}})";
        const ordered_json tools = ordered_json::parse("[" + tool + "]");
        const ordered_json messages =
            ordered_json::parse(R"([{"role": "assistant", "tool_calls": [{"function": )"
                                R"({"name": "z", "arguments": {"b": 1.0, "a": [1e16, -0.0]}}}]}])");
        const std::string s = q4::render_string(q4::encode(messages, tools, {}));
        CHECK(s.find(tool) != std::string::npos);
        CHECK(s.find("<parameter=b>\n1.0\n</parameter>\n<parameter=a>\n[1e+16, -0.0]\n</parameter>\n") !=
              std::string::npos);
    }
}

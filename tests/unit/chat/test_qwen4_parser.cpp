#include <doctest/doctest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat/output_parser.h"
#include "chat/qwen4_parser.h"
#include "chat/qwen4_pyjson.h"

using nlohmann::ordered_json;
using xs::chat::make_qwen4_parser;
using xs::chat::ParsedDelta;
namespace py = xs::chat::qwen4::py;

namespace {

// Everything a parser produced over a whole response; ids are compared separately since they are random.
struct Collected {
    std::string content;
    std::string reasoning;
    std::vector<std::pair<std::string, std::string>> calls;  // name, arguments as Python's json.dumps writes them
    std::vector<std::string> ids;

    void add(const ParsedDelta& d) {
        content += d.content;
        reasoning += d.reasoning;
        for (const auto& c : d.tool_calls) {
            calls.emplace_back(c.name, py::dumps(py::loads(c.arguments)));
            CHECK(ordered_json::accept(c.arguments));  // valid JSON for any client
            ids.push_back(c.id);
        }
    }
    bool operator==(const Collected& o) const {
        return content == o.content && reasoning == o.reasoning && calls == o.calls;
    }
};

const std::string kThinkingOn = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
const std::string kThinkingOff = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>";

Collected parse_chunks(const std::vector<std::string>& chunks, std::string_view prompt, const ordered_json& tools) {
    auto parser = make_qwen4_parser(xs::chat::prompt_tail(prompt), tools);
    Collected out;
    for (const auto& chunk : chunks)
        out.add(parser->feed(chunk));
    out.add(parser->finish());
    return out;
}

// Feeding whole, byte by byte, at every single split point (sampled for long texts) and in random chunks all give the
// same result. Returns the whole-text result and whether every way agreed.
std::pair<Collected, bool> parse_every_way(const std::string& text, std::string_view prompt = {},
                                           const ordered_json& tools = nullptr) {
    const Collected whole = parse_chunks({text}, prompt, tools);
    bool same = true;
    std::vector<std::string> bytes;
    for (const char ch : text)
        bytes.emplace_back(1, ch);
    same &= parse_chunks(bytes, prompt, tools) == whole;
    const size_t step = text.size() > 300 ? text.size() / 100 : 1;
    for (size_t i = 0; i <= text.size(); i += step) {
        same &= parse_chunks({text.substr(0, i), text.substr(i)}, prompt, tools) == whole;
    }
    std::mt19937 rng(1234);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<std::string> chunks;
        for (size_t pos = 0; pos < text.size();) {
            const size_t len = std::uniform_int_distribution<size_t>(1, 16)(rng);
            chunks.push_back(text.substr(pos, len));
            pos += len;
        }
        same &= parse_chunks(chunks, prompt, tools) == whole;
    }
    return {whole, same};
}

Collected parse(const std::string& text, std::string_view prompt = {}, const ordered_json& tools = nullptr) {
    auto [c, same] = parse_every_way(text, prompt, tools);
    CHECK(same);
    return c;
}

// XS_QWEN4_PARSER_CASES names another file of cases (e.g. a larger random set from the generator's --random/--seed).
ordered_json read_cases() {
    const char* other = std::getenv("XS_QWEN4_PARSER_CASES");
    std::ifstream in(other != nullptr
                         ? std::filesystem::path(other)
                         : std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/chat/qwen4_parser_cases.json",
                     std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "missing fixture: run tests/parity/chat/gen_qwen4_parser_cases.py");
    std::stringstream ss;
    ss << in.rdbuf();
    return py::loads(ss.str());
}

std::string show(const std::string& s) {
    return py::repr(ordered_json(s));
}

const std::string kWeather =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
    "</function>\n</tool_call>";

}  // namespace

TEST_SUITE("chat qwen4 parser parity") {
    TEST_CASE("replies parse as the reference parses them, fed whole or in any pieces") {
        const ordered_json cases = read_cases();
        REQUIRE(cases.size() >= 200);
        size_t matched = 0, compared = 0, refused = 0, consistent = 0;
        for (const ordered_json& c : cases) {
            const std::string name = c["name"].get<std::string>();
            CAPTURE(name);
            // The engine ends the reply at the end-of-turn token and strips it; the reference cuts its ids there.
            std::string text = c["text"].get<std::string>();
            text = text.substr(0, text.find("<|im_end|>"));
            const auto [got, same] = parse_every_way(text, c["prompt_tail"].get<std::string>(), c["tools"]);
            CHECK_MESSAGE(same, "feeding the reply in pieces changes the result");
            consistent += same;
            const ordered_json& want = c["expected"];
            if (want.contains("error")) {
                ++refused;  // the reference raises; the fallbacks are checked case by case below
                continue;
            }
            ++compared;
            bool ok = true;
            const std::string reasoning = want["reasoning"].is_null() ? "" : want["reasoning"].get<std::string>();
            const std::string content = want["content"].is_null() ? "" : want["content"].get<std::string>();
            if (got.reasoning != reasoning) {
                ok = false;
                FAIL_CHECK("reasoning: port ", show(got.reasoning), ", reference ", show(reasoning));
            }
            if (got.content != content) {
                ok = false;
                FAIL_CHECK("content: port ", show(got.content), ", reference ", show(content));
            }
            std::vector<std::pair<std::string, std::string>> calls;
            for (const ordered_json& call : want["tool_calls"]) {
                calls.emplace_back(call["name"].get<std::string>(), call["arguments"].get<std::string>());
            }
            if (got.calls != calls) {
                ok = false;
                std::string mine, theirs;
                for (const auto& [n, a] : got.calls)
                    mine += "\n    " + n + " " + a;
                for (const auto& [n, a] : calls)
                    theirs += "\n    " + n + " " + a;
                FAIL_CHECK("tool calls differ\n  port:", mine, "\n  reference:", theirs);
            }
            matched += ok;
        }
        MESSAGE("qwen4 parser: ", matched, "/", compared, " replies parse as the reference does; ", refused,
                " more the reference refuses; ", consistent, "/", cases.size(), " give one result however fed");
        CHECK(matched == compared);
    }
}

TEST_SUITE("chat qwen4 parser") {
    TEST_CASE("the prompt's prefill decides the start") {
        Collected c = parse("Hmm.</think>Sunny.", kThinkingOn);
        CHECK(c.reasoning == "Hmm.");
        CHECK(c.content == "Sunny.");
        c = parse("Sunny.", kThinkingOff);
        CHECK(c.reasoning.empty());
        CHECK(c.content == "Sunny.");
        c = parse("<think>own</think>Sunny.", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        CHECK(c.reasoning == "own");
        CHECK(c.content == "Sunny.");
    }

    TEST_CASE("reasoning_end and own_thought for answers held to a format") {
        CHECK(make_qwen4_parser(kThinkingOn)->reasoning_end() == "</think>");
        CHECK(make_qwen4_parser(kThinkingOff)->reasoning_end().empty());
        CHECK(make_qwen4_parser(kThinkingOff)->own_thought().open.empty());
        const auto open = make_qwen4_parser("<|im_start|>assistant\n")->own_thought();
        CHECK(open.open == "<think>");
        CHECK(open.close == "</think>");
        CHECK(make_qwen4_parser("")->own_thought().open.empty());  // a raw completion
    }

    TEST_CASE("verbatim: no whitespace is trimmed around reasoning, content or calls") {
        const Collected c = parse("\n step \n</think>\n\n answer \n" + kWeather, kThinkingOn);
        CHECK(c.reasoning == "\n step \n");
        CHECK(c.content == "\n\n answer \n");
        REQUIRE(c.calls.size() == 1);
        CHECK(c.calls[0].second == R"({"city": "Paris", "days": 3})");
    }

    TEST_CASE("content streams at once, holding back only a possible <tool_call>") {
        auto parser = make_qwen4_parser(kThinkingOff);
        CHECK(parser->feed("Line one\nLine").content == "Line one\nLine");
        CHECK(parser->feed(" two <tool_").content == " two ");
        CHECK(parser->feed("box>").content == "<tool_box>");
        CHECK(parser->feed("<tool_call>\n<function=f>\n").content.empty());
        const ParsedDelta d = parser->feed("</function>\n</tool_call>");
        REQUIRE(d.tool_calls.size() == 1);
        CHECK(d.tool_calls[0].arguments == "{}");
        CHECK(parser->finish().empty());
    }

    TEST_CASE("reasoning streams, holding back only a possible </think>") {
        auto parser = make_qwen4_parser(kThinkingOn);
        CHECK(parser->feed("a <").reasoning == "a ");
        CHECK(parser->feed("/thi").reasoning.empty());
        const ParsedDelta d = parser->feed("nk>b");
        CHECK(d.reasoning.empty());
        CHECK(d.content == "b");
    }

    // Where the reference raises, a stream cannot: these are the port's fallbacks.
    TEST_CASE("fallback: reasoning that never closes stays reasoning, calls in it included") {
        const Collected c = parse("I'll call." + kWeather, kThinkingOn);
        CHECK(c.reasoning == "I'll call." + kWeather);
        CHECK(c.calls.empty());
    }

    TEST_CASE("fallback: a call whose markup does not match is content, markers included") {
        Collected c = parse("ok<tool_call>bad</tool_call>later", kThinkingOff);
        CHECK(c.content == "ok<tool_call>bad</tool_call>");  // text after a call is dropped as the reference drops it
        CHECK(c.calls.empty());
        c = parse("<tool_call><function=f>\n</function>\n</tool_call>" + kWeather, kThinkingOff);
        CHECK(c.content == "<tool_call><function=f>\n</function>\n</tool_call>");
        CHECK(c.calls.size() == 1);
    }

    TEST_CASE("fallback: at the end, a call missing only </tool_call> is a call; one cut short is content") {
        Collected c = parse("Sure." + kWeather.substr(0, kWeather.size() - 12), kThinkingOff);
        CHECK(c.content == "Sure.");
        CHECK(c.calls.size() == 1);
        c = parse("Sure." + kWeather.substr(0, 40), kThinkingOff);
        CHECK(c.content == "Sure." + kWeather.substr(0, 40));
        CHECK(c.calls.empty());
    }

    TEST_CASE("text after the first call is dropped, as both references drop it") {
        const Collected c = parse("pre " + kWeather + " between " + kWeather + " after", kThinkingOff);
        CHECK(c.content == "pre ");
        CHECK(c.calls.size() == 2);
    }

    TEST_CASE("schema typing: a string parameter keeps digits, an integer one reads them") {
        const ordered_json tools = ordered_json::parse(R"([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"zip": {"type": "string"}, "days": {"type": "integer"},
            "when": {"anyOf": [{"type": "null"}, {"type": "number"}]}}}}}])");
        const std::string call =
            "<tool_call>\n<function=get_weather>\n<parameter=zip>\n75001\n</parameter>\n<parameter=days>\n3.0\n"
            "</parameter>\n<parameter=when>\ntrue\n</parameter>\n<parameter=other>\n75001\n</parameter>\n</function>\n"
            "</tool_call>";
        Collected c = parse(call, kThinkingOff, tools);
        REQUIRE(c.calls.size() == 1);
        CHECK(c.calls[0].second == R"({"zip": "75001", "days": 3, "when": "true", "other": 75001})");
        c = parse(call, kThinkingOff);  // no tools: the JSON each value spells
        CHECK(c.calls[0].second == R"({"zip": 75001, "days": 3.0, "when": true, "other": 75001})");
    }

    TEST_CASE("values with NaN or an infinity stay text; big integers keep their digits") {
        const Collected c = parse(
            "<tool_call>\n<function=f>\n<parameter=a>\nNaN\n</parameter>\n<parameter=b>\n1e999\n</parameter>\n"
            "<parameter=c>\n123456789012345678901234567890\n</parameter>\n</function>\n</tool_call>",
            kThinkingOff);
        REQUIRE(c.calls.size() == 1);
        CHECK(c.calls[0].second == R"({"a": "NaN", "b": "1e999", "c": 123456789012345678901234567890})");
    }

    TEST_CASE("ids are unique across many calls") {
        std::string text;
        for (int i = 0; i < 25; ++i) {
            text += "<tool_call>\n<function=f>\n<parameter=i>\n" + std::to_string(i) +
                    "\n</parameter>\n</function>\n</tool_call>";
        }
        const Collected c = parse(text, kThinkingOff);
        REQUIRE(c.calls.size() == 25);
        CHECK(c.ids[0].starts_with("call_"));
        CHECK(std::set<std::string>(c.ids.begin(), c.ids.end()).size() == 25);
    }

    TEST_CASE("a long call streamed token by token is scanned once, not quadratically") {
        std::string value(200000, 'x');
        auto parser = make_qwen4_parser(kThinkingOff);
        parser->feed("<tool_call>\n<function=f>\n<parameter=v>\n");
        for (size_t i = 0; i < value.size(); i += 4)
            parser->feed(value.substr(i, 4));
        const ParsedDelta d = parser->feed("\n</parameter>\n</function>\n</tool_call>");
        REQUIRE(d.tool_calls.size() == 1);
        CHECK(d.tool_calls[0].arguments.size() == value.size() + 8);
    }
}

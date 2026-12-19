// Muse Glimmer 1.5 output dialect (chat/muse_glimmer_parser.cpp) and Jinja unique filter.
#include <doctest/doctest.h>

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat/chat_template.h"
#include "chat/output_parser.h"
#include "test_support.h"

#include <fstream>

using nlohmann::json;
using xs::chat::make_output_parser;
using xs::chat::ParsedDelta;

namespace {

struct Parsed {
    std::string content, reasoning;
    std::vector<std::pair<std::string, json>> calls;
    std::vector<std::string> ids;
};

Parsed parse(const std::string& text, size_t step = 0, std::string_view prompt_tail = "<|start|>assistant") {
    const auto parser = make_output_parser("muse_glimmer", prompt_tail);
    Parsed out;
    const auto add = [&](const ParsedDelta& d) {
        out.content += d.content;
        out.reasoning += d.reasoning;
        for (const auto& c : d.tool_calls) {
            out.calls.emplace_back(c.name, json::parse(c.arguments));
            out.ids.push_back(c.id);
        }
    };
    if (step == 0) {
        add(parser->feed(text));
    } else {
        for (size_t i = 0; i < text.size(); i += step) add(parser->feed(std::string_view(text).substr(i, step)));
    }
    add(parser->finish());
    return out;
}

}  // namespace

TEST_CASE("muse_glimmer dialect: to=self reasoning and to=user content") {
    const std::string turn =
        " to=self<|message|>Let me compute 2+2=4.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>";
    const Parsed whole = parse(turn);
    CHECK(whole.reasoning == "Let me compute 2+2=4.");
    CHECK(whole.content == "The answer is 4.");
    CHECK(whole.calls.empty());
    for (const size_t step : {size_t{1}, size_t{2}, size_t{3}, size_t{7}, size_t{16}}) {
        CAPTURE(step);
        const Parsed p = parse(turn, step);
        CHECK(p.reasoning == whole.reasoning);
        CHECK(p.content == whole.content);
        CHECK(p.calls.empty());
    }
}

TEST_CASE("muse_glimmer dialect: commentary + ATEM tool calls") {
    const std::string turn =
        " to=self<|message|>Need weather and time.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking now...<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\"> Paris </atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"metric\">true</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"wind\",\"rain\"]</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=ns.get_time<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"ns.get_time\">\n"
        "<atem:parameter name=\"zone\">UTC</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";
    for (const size_t step : {size_t{0}, size_t{1}, size_t{5}}) {
        CAPTURE(step);
        const Parsed p = parse(turn, step);
        CHECK(p.reasoning == "Need weather and time.");
        CHECK(p.content == "Checking now...");
        REQUIRE(p.calls.size() == 2);
        CHECK(p.calls[0].first == "get_weather");
        // String values preserve surrounding whitespace; numbers, bools, arrays parse as JSON.
        CHECK(p.calls[0].second == json{{"city", " Paris "}, {"days", 3}, {"metric", true}, {"tags", {"wind", "rain"}}});
        CHECK(p.calls[1].first == "ns.get_time");
        CHECK(p.calls[1].second == json{{"zone", "UTC"}});
        CHECK(p.ids[0] != p.ids[1]);
    }
}

TEST_CASE("muse_glimmer dialect: direct_answer opens directly into to=user") {
    const auto da = xs::chat::direct_answer("muse_glimmer");
    CHECK(da.kwargs.at("reasoning_effort") == "low");
    CHECK(da.opening == " to=user<|message|>");
    const Parsed p = parse("Direct answer!<|eot|>", 0, "<|start|>assistant to=user<|message|>");
    CHECK(p.reasoning.empty());
    CHECK(p.content == "Direct answer!");
}

TEST_CASE("jinja unique filter: case_sensitive deduplication for Muse Glimmer tool recipients") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xs_muse_glimmer_jinja_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::filesystem::remove_all(p); }
    } cleanup{dir};
    {
        std::ofstream out(dir / "chat_template.jinja");
        out << "{%- set items = ['Beta', 'beta', 'Alpha', 'Beta', 'Alpha'] -%}"
            << "{{ items | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}|"
            << "{{ items | unique(case_sensitive=false) | join(',') }}";
    }
    const auto tpl = xs::chat::ChatTemplate::load(dir);
    const std::string rendered = tpl->render(json::array(), nullptr, false, json::object());
    CHECK(rendered == "Alpha,Beta,beta|Beta,Alpha");
}

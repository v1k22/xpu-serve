// Qwen4's tokenizer: the Hugging Face copy in tokenizer-compat/ (which Tokenizer::load reads for a checkpoint without a
// root tokenizer.json) against the checkpoint's reference tokenizer over tiktoken, fixture from
// tests/parity/tokenizer/gen_qwen4_cases.py; encode_ordinary against the reference's message-text encoding. Needs
// Qwen/Qwen4-35B-A3B's tokenizer files in XS_QWEN4_DIR (skips without).

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "chat/chat_template.h"
#include "chat/output_parser.h"
#include "parity_cases.h"
#include "test_support.h"
#include "tokenizer/tokenizer.h"

TEST_SUITE("tokenizer_parity") {
    TEST_CASE("tokenizer parity: Qwen4 encode, decode and stream decode match its reference tokenizer") {
        const auto dir = xs::test::qwen4_dir();
        if (!dir) return;
        std::ifstream in(std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/tokenizer/qwen4_cases.json");
        REQUIRE(in.good());
        const nlohmann::json f = nlohmann::json::parse(in);
        REQUIRE(f["encode_cases"].size() >= 40);
        const auto tok = xs::tok::Tokenizer::load(*dir);
        xs::test::check_tokenizer_cases(*tok, f);
        REQUIRE(f["ordinary_cases"].size() >= 30);
        for (const auto& c : f["ordinary_cases"]) {
            CAPTURE(c["name"].get<std::string>());
            CHECK(tok->encode_ordinary(c["text"].get<std::string>()) == c["ids"].get<std::vector<int32_t>>());
        }
    }

    TEST_CASE("tokenizer parity: Qwen4 chat prompts match its reference apply_chat_template, text and ids") {
        const auto dir = xs::test::qwen4_dir();
        if (!dir) return;
        std::ifstream in(std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/tokenizer/qwen4_cases.json");
        REQUIRE(in.good());
        const nlohmann::ordered_json f = nlohmann::ordered_json::parse(in);
        REQUIRE(f["chat_cases"].size() >= 4);
        const auto tok = xs::tok::Tokenizer::load(*dir);
        const auto tmpl = xs::chat::ChatTemplate::load(*dir);  // tokenizer_class Qwen4Tokenizer: the port
        for (const auto& c : f["chat_cases"]) {
            CAPTURE(c["name"].get<std::string>());
            const std::string text = tmpl->render(c["messages"], c["tools"], true, c["kwargs"]);
            CHECK(text == c["text"].get<std::string>());
            const std::vector<int32_t> ids = tmpl->tokens(*tok, c["messages"], c["tools"], true, c["kwargs"]);
            CHECK(ids == c["ids"].get<std::vector<int32_t>>());
            // Encoding the text whole would turn the user's <think> and <|im_end|> into control tokens.
            if (c["name"] == "control_tokens_as_text") CHECK(tok->encode(text, true) != ids);
            // The prompt leaves the model reasoning (or answering, with thinking off) where the parser starts.
            const auto parser = xs::chat::make_output_parser("qwen4", xs::chat::prompt_tail(text));
            const bool off = c["name"] == "thinking_off";
            const xs::chat::ParsedDelta d = parser->feed(off ? "Hi." : "Hmm.</think>Hi."), end = parser->finish();
            CHECK(d.content + end.content == "Hi.");
            CHECK(d.reasoning + end.reasoning == (off ? "" : "Hmm."));
        }
    }
}

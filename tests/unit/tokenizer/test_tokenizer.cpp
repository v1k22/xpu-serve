// Tokenizer unit tests on a hand-written tokenizer.json (tests/fixtures/tokenizer/tiny). Expected ids and texts were
// produced by Hugging Face tokenizers on the same file.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "scratch_model_dir.h"
#include "tokenizer/pre_tokenizer.h"
#include "tokenizer/regex_split.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_json.h"
#include "util/error.h"

namespace {
using Ids = std::vector<int32_t>;
using xs::test::ScratchModelDir;

std::filesystem::path tiny_dir() { return std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/tokenizer/tiny"; }

nlohmann::json tiny_json() {
    std::ifstream in(tiny_dir() / "tokenizer.json");
    return nlohmann::json::parse(in);
}

std::string load_error(const nlohmann::json& tokenizer_json) {
    const ScratchModelDir dir(tokenizer_json);
    try {
        xs::tok::Tokenizer::load(dir.path());
    } catch (const xs::Error& e) {
        return e.what();
    }
    return "loaded without error";
}

std::string stream_decode(const xs::tok::Tokenizer& tok, const Ids& ids, bool skip_special) {
    xs::tok::StreamDecoder stream(tok, skip_special);
    std::string text;
    for (const int32_t id : ids) text += stream.push(id);
    return text + stream.flush();
}
}  // namespace

TEST_SUITE("tokenizer") {
    TEST_CASE("tokenizer: BPE merges apply lowest rank first") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->encode("hello world") == Ids{21, 26});
        CHECK(tok->encode("hellohello") == Ids{21, 21});
        CHECK(tok->encode("helo") == Ids{18, 27});
        CHECK(tok->encode("lol") == Ids{27, 7});
        CHECK(tok->encode("  ") == Ids{30});
        CHECK(tok->encode("").empty());
    }

    TEST_CASE("tokenizer: byte fallback, and fused unk when bytes are missing") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->encode("é€") == Ids{13, 14, 15, 16, 17});
        CHECK(tok->encode("xyz") == Ids{0});
        CHECK(tok->encode("é€xy") == Ids{13, 14, 15, 16, 17, 0});
        // Hugging Face emits a pending unk only at the next in-vocab character or the end, after any byte tokens.
        CHECK(tok->encode("éxé") == Ids{13, 14, 13, 14, 0});
    }

    TEST_CASE("tokenizer: added tokens honor parse_special, lstrip and rstrip") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->encode("hello<s>world</s>") == Ids{21, 1, 9, 23, 7, 11, 2});
        CHECK(tok->encode("hello<s>world</s>", false) == Ids{21, 0, 9, 23, 7, 11, 0});
        CHECK(tok->encode(" hello  <mark>  world") == Ids{29, 3, 9, 23, 7, 11});
        CHECK(tok->encode(" hello  <mark>  world", false) == Ids{29, 3, 9, 23, 7, 11});
    }

    TEST_CASE("tokenizer: normalized added tokens match the normalized text") {
        nlohmann::json j = tiny_json();
        j["added_tokens"].push_back({{"id", 31}, {"content", "▁hel"}, {"normalized", true}, {"special", false}});
        const ScratchModelDir dir(j);
        const auto tok = xs::tok::Tokenizer::load(dir.path());
        CHECK(tok->encode(" hello") == Ids{31, 27});
        CHECK(tok->encode("a hello") == Ids{0, 31, 27});
        CHECK(tok->vocab_size() == 32);
    }

    TEST_CASE("tokenizer: a normalized added token is matched and named by its normalized content") {
        nlohmann::json j = tiny_json();
        j["added_tokens"].push_back({{"id", 31}, {"content", "lo w"}, {"normalized", true}, {"special", false}});
        const ScratchModelDir dir(j);
        const auto tok = xs::tok::Tokenizer::load(dir.path());
        CHECK(tok->encode("hello world") == Ids{18, 7, 31, 23, 7, 11});  // "lo▁w" in "hello▁world"
        CHECK(tok->token_text(31) == "lo▁w");
        CHECK(tok->token_id("lo w") == 31);
        CHECK(tok->decode(Ids{18, 31, 23}) == "helo wor");
    }

    TEST_CASE("tokenizer: invalid UTF-8 input reaches byte fallback or unk instead of being dropped") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->encode("h\xC3h") == Ids{5, 13, 5});
        CHECK(tok->encode("h\xFFh") == Ids{5, 0, 5});
    }

    TEST_CASE("tokenizer: decoder chain, byte runs and skip_special") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->decode(Ids{29, 3, 9, 23, 7, 11}) == "hello<mark>world");  // Strip drops the leading space
        CHECK(tok->decode(Ids{21, 1, 9, 23, 7, 11, 2}) == "hello<s>world</s>");
        CHECK(tok->decode(Ids{21, 1, 9, 23, 7, 11, 2}, true) == "helloworld");
        CHECK(tok->decode(Ids{15, 16, 17}) == "€");
        // An invalid byte run decodes to one U+FFFD per byte.
        CHECK(tok->decode(Ids{13, 14, 15}) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
        CHECK(tok->decode(Ids{13, 1, 14}) == "\xEF\xBF\xBD<s>\xEF\xBF\xBD");
        CHECK(tok->decode(Ids{13, 1, 14}, true) == "é");
        CHECK(tok->decode(Ids{4, 5}) == "h");
    }

    TEST_CASE("tokenizer: vocab queries and bos/eos from tokenizer_config.json") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->vocab_size() == 31);
        CHECK(tok->bos_id() == 1);
        CHECK(tok->eos_id() == 2);
        CHECK(tok->is_special(1));
        CHECK_FALSE(tok->is_special(3));
        CHECK(tok->token_text(29) == "▁hello");
        CHECK(tok->token_id("<mark>") == 3);
        CHECK(tok->token_id("▁world") == 26);
        CHECK_FALSE(tok->token_id("nope").has_value());
        CHECK_THROWS_AS(tok->token_text(31), xs::Error);
    }

    TEST_CASE("tokenizer: with_special_tokens puts the post-processor's special tokens around one sequence") {
        const auto with_special = [](const nlohmann::json& j, const Ids& ids) {
            const ScratchModelDir dir(j);
            return xs::tok::Tokenizer::load(dir.path())->with_special_tokens(ids);
        };
        nlohmann::json j = tiny_json();
        const Ids hello = {21, 26};
        CHECK(with_special(j, hello) == hello);  // a single template of the sequence alone, as Gemma 4's
        j["post_processor"] = nlohmann::json::parse(R"({"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "<end>", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
                               "<end>": {"id": "<end>", "ids": [2, 3], "tokens": ["</s>", "<mark>"]}}})");
        CHECK(with_special(j, hello) == Ids{1, 21, 26, 2, 3});
        CHECK(with_special(j, {}) == Ids{1, 2, 3});
        const nlohmann::json bos = nlohmann::json::parse(R"({"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [], "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}})");
        const nlohmann::json byte_level = {
            {"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", false}, {"use_regex", false}};
        j["post_processor"] = byte_level;
        CHECK(with_special(j, hello) == hello);
        j["post_processor"] = {{"type", "Sequence"}, {"processors", {byte_level, bos}}};  // Llama 3's
        CHECK(with_special(j, hello) == Ids{1, 21, 26});
        j["post_processor"] = {{"type", "Sequence"}, {"processors", {byte_level}}};
        CHECK(with_special(j, hello) == hello);
        j["post_processor"] = nullptr;
        CHECK(with_special(j, hello) == hello);
    }

    TEST_CASE("tokenizer: stream decoding matches full decoding") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        for (const std::string text : {"hello world", "é€é€xyz", " hello  <mark>  world", "hello<s>é</s>"}) {
            const Ids ids = tok->encode(text);
            CHECK(stream_decode(*tok, ids, false) == tok->decode(ids));
            CHECK(stream_decode(*tok, ids, true) == tok->decode(ids, true));
        }
    }

    TEST_CASE("tokenizer: a token's bytes in the middle of a text, as they are; added tokens told apart") {
        const auto tok = xs::tok::Tokenizer::load(tiny_dir());
        CHECK(tok->token_bytes(29) == " hello");  // Strip takes the leading space off a text, not off its pieces
        CHECK(tok->token_bytes(13) == "\xC3");    // a byte-fallback piece: half a character
        CHECK(tok->token_bytes(3) == "<mark>");
        CHECK(tok->is_added(1));
        CHECK(tok->is_added(3));  // not special, added all the same
        CHECK_FALSE(tok->is_added(29));
        for (const std::string text : {"hello world", "é€é€", "hello<s>é</s>"}) {
            std::string bytes;
            for (const int32_t id : tok->encode(text)) bytes += tok->token_bytes(id);
            CHECK(bytes == text);
        }

        // Byte-level pieces: the GPT-2 alphabet mapped back to bytes (Ġ is a space, Ã and © the two bytes of é).
        const nlohmann::json vocab = {{"Ġ", 0}, {"a", 1}, {"Ã", 2}, {"©", 3}, {"Ġa", 4}, {"Ã©", 5}};
        const ScratchModelDir dir(xs::tok::make_tokenizer_json(
            xs::tok::qwen_byte_level_pipeline(xs::tok::split_regex::kQwen35), vocab,
            nlohmann::json::array({"Ġ a", "Ã ©"}), nlohmann::json::array()));
        const auto bl = xs::tok::Tokenizer::load(dir.path());
        CHECK(bl->token_bytes(4) == " a");
        CHECK(bl->token_bytes(2) == "\xC3");
        CHECK(bl->token_bytes(5) == "é");
        CHECK(bl->decode(Ids{2}) == "\xEF\xBF\xBD");  // where a whole text replaces the half character
    }

    TEST_CASE("tokenizer: the Digits pre-tokenizer sets numeric characters apart, one by one or in runs") {
        const auto split = [](bool individual, const std::string& text) {
            return xs::tok::make_pre_tokenizer({{"type", "Digits"}, {"individual_digits", individual}})->split({text});
        };
        using Pieces = std::vector<std::string>;
        CHECK(split(true, "Hey 123 friend!") == Pieces{"Hey ", "1", "2", "3", " friend!"});
        CHECK(split(false, "Hey 123 friend!") == Pieces{"Hey ", "123", " friend!"});
        CHECK(split(true, "x²٣Ⅻ") == Pieces{"x", "²", "٣", "Ⅻ"});  // No, Nd and Nl
        CHECK(split(false, "12ab34") == Pieces{"12", "ab", "34"});
        CHECK(split(true, "").empty());
    }

    TEST_CASE("tokenizer: unsupported components are refused by name") {
        nlohmann::json j = tiny_json();
        j["normalizer"] = {{"type", "NFKC"}};
        CHECK(load_error(j) == "tokenizer.json normalizer 'NFKC' is not supported");

        j = tiny_json();
        j["pre_tokenizer"] = {{"type", "UnicodeScripts"}};
        CHECK(load_error(j) == "tokenizer.json pre_tokenizer 'UnicodeScripts' is not supported");

        j = tiny_json();
        j["decoder"]["decoders"][1] = {{"type", "CTC"}};
        CHECK(load_error(j) == "tokenizer.json decoder 'CTC' is not supported");

        j = tiny_json();
        j["model"]["type"] = "Unigram";
        CHECK(load_error(j) == "tokenizer.json model 'Unigram' is not supported");

        j = tiny_json();
        j["pre_tokenizer"]["pattern"] = {{"Regex", "\\s+"}};
        CHECK(load_error(j) == "tokenizer.json pre_tokenizer 'Split' Regex '\\s+' is not supported");

        j = tiny_json();
        j["model"]["dropout"] = 0.1;
        CHECK(load_error(j) == "tokenizer.json BPE option 'dropout' is not supported");

        j = tiny_json();
        j["post_processor"] = {{"type", "RobertaProcessing"}};
        CHECK(load_error(j) == "tokenizer.json post_processor 'RobertaProcessing' is not supported");
        j["post_processor"] = {{"type", "Sequence"}, {"processors", {{{"type", "RobertaProcessing"}}}}};
        CHECK(load_error(j) == "tokenizer.json post_processor 'RobertaProcessing' is not supported");
        j["post_processor"] = {{"type", "Sequence"}};
        CHECK(load_error(j) == "tokenizer.json post_processor 'Sequence' has no array 'processors'");

        const std::string kTemplate = "tokenizer.json post_processor 'TemplateProcessing': ";
        j = tiny_json();
        j["post_processor"]["single"] = nlohmann::json::parse(
            R"([{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}])");
        CHECK(load_error(j) == kTemplate + "special token '<s>' is not in 'special_tokens'");
        j["post_processor"]["single"] = nlohmann::json::parse(R"([{"Sequence": {"id": "B", "type_id": 0}}])");
        CHECK(load_error(j) == kTemplate + "the single template names sequence 'B' (one sequence is A)");
        j["post_processor"]["single"] = nlohmann::json::parse(
            R"([{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 1}}])");
        CHECK(load_error(j) == kTemplate + "the single template must hold sequence A exactly once");
    }
}

#pragma once

// The Qwen 4 output dialect: a streaming port of parse_assistant_response_ids (encoding_qwen4.py), with argument
// typing by the tool's schema as the checkpoint's SGLang detector (qwen4_detector.py) does it. See qwen4_parser.cpp.

#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "chat/output_parser.h"

namespace xs::chat {

// prompt_tail: the end of the rendered prompt (prompt_tail()); its open assistant turn's prefill (<think>, or
// <think></think> with thinking off) decides where the reply starts. tools: the request's tool definitions (null:
// none); a parameter of a tool whose schema gives it a type is read as that type.
std::unique_ptr<OutputParser> make_qwen4_parser(std::string_view prompt_tail,
                                                const nlohmann::ordered_json& tools = nullptr);

namespace qwen4 {

// One <tool_call> as the reference reads the text between its two control tokens: "\n<function=NAME>\n BODY
// </function>\n" (each \n may be \r\n), NAME and BODY verbatim; arguments from BODY's "<parameter=KEY>\nVALUE\n
// </parameter>" blocks, in order, a repeated key keeping its first place and last value. nullopt where the reference
// raises "invalid tool-call function/parameter markup".
struct ParsedCall {
    std::string name;
    nlohmann::ordered_json arguments;  // an object
};
std::optional<ParsedCall> parse_tool_call(std::string_view inner, const nlohmann::ordered_json& tools = nullptr);

// A parameter's value from its text: with a schema type, the detector's _decode_value (string: the text; integer,
// number, boolean, object, array, null: the JSON value when it is of that type, else the text); without one, the JSON
// value the text spells or the text. Values holding NaN or an infinity (json.loads reads NaN, Infinity, 1e999) stay
// text: they have no JSON spelling.
nlohmann::ordered_json decode_value(std::string_view raw, const nlohmann::ordered_json* schema);

// The detector's _schema_type: the JSON-Schema type of a parameter schema ("string", "integer", ..., lower case), from
// "type" (a string, or the first non-"null" of a list), anyOf / oneOf, "properties", "items" or "enum".
std::optional<std::string> schema_type(const nlohmann::ordered_json& schema);

}  // namespace qwen4
}  // namespace xs::chat

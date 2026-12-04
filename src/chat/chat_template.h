#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace xs::tok {
class Tokenizer;
}

namespace xs::chat {

// A model's own Jinja chat template, rendered natively.
class ChatTemplate {
public:
    // Reads <dir>/chat_template.json (a processor's {"chat_template": ...}), else chat_template.jinja, else the
    // "chat_template" field of tokenizer_config.json: the order in which transformers lets one win. Special-token
    // strings (bos_token, eos_token, ...) come from tokenizer_config.json. A checkpoint whose tokenizer_config.json
    // names "tokenizer_class": "Qwen4Tokenizer" gets Qwen4's chat encoding instead (qwen4_template.h): its tokenizer
    // renders conversations in Python, and its Jinja file (tokenizer-compat/) cannot render OpenAI tool-call history.
    static std::unique_ptr<ChatTemplate> load(const std::filesystem::path& model_dir);
    virtual ~ChatTemplate() = default;

    // messages: OpenAI-style array [{"role": ..., "content": ...}, ...] (content may be a string or a list of parts).
    // tools: array of OpenAI tool definitions, or null. extra: additional template variables (e.g.
    // {"enable_thinking": true}). Throws xs::Error with the template engine's message on failure.
    virtual std::string render(const nlohmann::json& messages, const nlohmann::json& tools, bool add_generation_prompt,
                               const nlohmann::json& extra = nlohmann::json::object()) const = 0;

    // The same with object keys in the caller's order. Templates that print tool schemas with tojson or iterate
    // arguments with items (Qwen) put key order into the prompt, and Hugging Face keeps the request's order; a
    // nlohmann::json has already sorted its keys. The default drops the order and calls the overload above.
    virtual std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                               bool add_generation_prompt,
                               const nlohmann::ordered_json& extra = nlohmann::ordered_json::object()) const {
        return render(nlohmann::json(messages), nlohmann::json(tools), add_generation_prompt, nlohmann::json(extra));
    }

    // The prompt's token ids. The default encodes render()'s text with special tokens parsed, as Hugging Face's
    // apply_chat_template(tokenize=True) does; Qwen4's encodes message text with no added token at all, so a user who
    // types <think> or <|im_end|> gets ordinary tokens, as its reference tokenizer does.
    virtual std::vector<int32_t> tokens(const tok::Tokenizer& tokenizer, const nlohmann::ordered_json& messages,
                                        const nlohmann::ordered_json& tools, bool add_generation_prompt,
                                        const nlohmann::ordered_json& extra = nlohmann::ordered_json::object()) const;
};

}  // namespace xs::chat

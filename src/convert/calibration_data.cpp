#include "convert/calibration_data.h"

#include <algorithm>

#include "chat/chat_template.h"
#include "util/error.h"

namespace xs {

namespace {

// The conversations, as JSON (calibration_chats.inc, written by tests/parity/quant/make_calibration_chats.py).
const char* const kChats =
#include "convert/calibration_chats.inc"
    ;

}  // namespace

const nlohmann::json& builtin_calibration_chats() {
    static const nlohmann::json chats = nlohmann::json::parse(kChats);
    return chats;
}

std::vector<int32_t> sequence_prefix(const std::filesystem::path& model_dir, const tok::Tokenizer& tokenizer) {
    const std::vector<int32_t> marked = tokenizer.with_special_tokens({-1});
    std::vector<int32_t> prefix(marked.begin(), std::find(marked.begin(), marked.end(), -1));
    if (!prefix.empty() || !tokenizer.bos_id()) return prefix;
    try {
        const auto tmpl = chat::ChatTemplate::load(model_dir);
        const std::string text =
            tmpl->render(nlohmann::json::array({{{"role", "user"}, {"content", "Hello"}}}), nullptr, true);
        const std::vector<int32_t> ids = tokenizer.encode(text);
        if (!ids.empty() && ids.front() == *tokenizer.bos_id()) prefix.push_back(*tokenizer.bos_id());
    } catch (const Error&) {
        // no chat template: nothing to learn a bos from
    }
    return prefix;
}

std::vector<int32_t> builtin_calibration_tokens(const std::filesystem::path& model_dir,
                                                const tok::Tokenizer& tokenizer) {
    std::unique_ptr<chat::ChatTemplate> tmpl;
    try {
        tmpl = chat::ChatTemplate::load(model_dir);
    } catch (const Error&) {
        tmpl = nullptr;  // a model without a chat template: the conversations as plain text
    }
    std::vector<int32_t> tokens;
    for (const auto& c : builtin_calibration_chats()) {
        if (c.contains("text")) {  // prose: as it is
            const std::vector<int32_t> ids = tokenizer.encode(c.at("text").get<std::string>() + "\n\n");
            tokens.insert(tokens.end(), ids.begin(), ids.end());
            continue;
        }
        const std::string user = c.at("user").get<std::string>(), reply = c.at("assistant").get<std::string>();
        std::string text;
        if (tmpl) {
            const nlohmann::json messages = nlohmann::json::array(
                {{{"role", "user"}, {"content", user}}, {{"role", "assistant"}, {"content", reply}}});
            text = tmpl->render(messages, nullptr, false);
        } else {
            text = user + "\n\n" + reply + "\n\n";
        }
        const std::vector<int32_t> ids = tokenizer.encode(text);
        tokens.insert(tokens.end(), ids.begin(), ids.end());
    }
    const std::vector<int32_t> prose = tokenizer.encode(builtin_calibration_text());
    tokens.insert(tokens.end(), prose.begin(), prose.end());
    return tokens;
}

}  // namespace xs

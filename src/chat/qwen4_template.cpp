#include "chat/qwen4_template.h"

#include "chat/qwen4_encoding.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"

namespace xs::chat {
namespace {

using nlohmann::ordered_json;

class Qwen4Template final : public ChatTemplate {
public:
    std::string render(const nlohmann::json& messages, const nlohmann::json& tools, bool add_generation_prompt,
                       const nlohmann::json& extra) const override {
        return render(ordered_json(messages), ordered_json(tools), add_generation_prompt, ordered_json(extra));
    }

    std::string render(const ordered_json& messages, const ordered_json& tools, bool add_generation_prompt,
                       const ordered_json& extra) const override {
        return qwen4::render_string(segments(messages, tools, add_generation_prompt, extra));
    }

    std::vector<int32_t> tokens(const tok::Tokenizer& tokenizer, const ordered_json& messages,
                                const ordered_json& tools, bool add_generation_prompt,
                                const ordered_json& extra) const override {
        std::vector<int32_t> ids;
        for (const qwen4::Segment& segment : segments(messages, tools, add_generation_prompt, extra)) {
            const std::vector<int32_t> piece = segment.allow_special
                                                   ? tokenizer.encode(segment.text, /*parse_special=*/true)
                                                   : tokenizer.encode_ordinary(segment.text);
            ids.insert(ids.end(), piece.begin(), piece.end());
        }
        return ids;
    }

private:
    static std::vector<qwen4::Segment> segments(const ordered_json& messages, const ordered_json& tools,
                                                bool add_generation_prompt, const ordered_json& extra) {
        XS_CHECK(messages.is_array(), "chat messages must be a JSON array, got ", messages.type_name());
        XS_CHECK(tools.is_null() || tools.is_array(), "chat tools must be a JSON array or null, got ",
                 tools.type_name());
        XS_CHECK(extra.is_object(), "chat template variables must be a JSON object, got ", extra.type_name());
        return qwen4::encode(messages, tools, qwen4::options_from_kwargs(extra, add_generation_prompt));
    }
};

}  // namespace

std::unique_ptr<ChatTemplate> make_qwen4_template() {
    return std::make_unique<Qwen4Template>();
}

}  // namespace xs::chat

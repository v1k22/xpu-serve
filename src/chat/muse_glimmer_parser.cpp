// Muse Glimmer 1.5 output dialect. The chat template opens a turn with <|start|>assistant and each message as
//   <|start|>assistant to=<recipient><|message|> BODY <|eom|>   (or <|eot|> on the final message)
// where <recipient> is:
//   - "self": private reasoning (reasoning_content)
//   - "user" or "commentary": user-visible text (content)
//   - a tool name (e.g. "get_weather" or "ns.func"): an <atem:function_calls> block holding one or more
//     <atem:invoke name="..."><atem:parameter name="...">VALUE</atem:parameter></atem:invoke> calls.

#include <cctype>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "chat/output_parser.h"

namespace xs::chat {
namespace {

constexpr std::string_view kStart = "<|start|>";
constexpr std::string_view kMessage = "<|message|>";
constexpr std::string_view kEom = "<|eom|>";
constexpr std::string_view kEot = "<|eot|>";

std::string_view trim_ws(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) s.remove_suffix(1);
    return s;
}

std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.substr(i).starts_with("&quot;")) {
                out += '"';
                i += 6;
                continue;
            }
            if (s.substr(i).starts_with("&#39;")) {
                out += '\'';
                i += 5;
                continue;
            }
            if (s.substr(i).starts_with("&apos;")) {
                out += '\'';
                i += 6;
                continue;
            }
            if (s.substr(i).starts_with("&lt;")) {
                out += '<';
                i += 4;
                continue;
            }
            if (s.substr(i).starts_with("&gt;")) {
                out += '>';
                i += 4;
                continue;
            }
            if (s.substr(i).starts_with("&amp;")) {
                out += '&';
                i += 5;
                continue;
            }
        }
        out += s[i++];
    }
    return out;
}

// Parse an ATEM parameter value: objects, arrays, booleans, null, and exact JSON numbers are parsed as JSON;
// strings keep their exact characters without stripping whitespace.
nlohmann::ordered_json parse_param_value(std::string_view raw) {
    if (raw == "true") return true;
    if (raw == "false") return false;
    if (raw == "null") return nullptr;
    const std::string_view trimmed = trim_ws(raw);
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded() && (parsed.is_object() || parsed.is_array())) return parsed;
    }
    // Exact JSON number (no surrounding whitespace, no leading '+').
    if (!raw.empty() && (std::isdigit(static_cast<unsigned char>(raw.front())) != 0 || raw.front() == '-')) {
        auto parsed = nlohmann::ordered_json::parse(raw.begin(), raw.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number()) return parsed;
    }
    return std::string(raw);
}

// Parse the recipient out of a message header such as "assistant to=self" or " to=user".
std::string parse_recipient(std::string_view header) {
    const size_t pos = header.find("to=");
    if (pos == std::string_view::npos) return {};
    std::string_view rest = trim_ws(header.substr(pos + 3));
    size_t end = 0;
    while (end < rest.size() && std::isspace(static_cast<unsigned char>(rest[end])) == 0) ++end;
    return std::string(rest.substr(0, end));
}

class MuseGlimmerParser final : public OutputParser {
public:
    explicit MuseGlimmerParser(std::string_view prompt_tail) : id_prefix_(call_id_prefix()) {
        // The prompt normally ends with "<|start|>assistant" (inside a message header), or
        // "<|start|>assistant to=user<|message|>" (already inside the body).
        const size_t start = prompt_tail.rfind(kStart);
        if (start == std::string_view::npos) return;
        const std::string_view after = prompt_tail.substr(start + kStart.size());
        if (after.find(kEom) != std::string_view::npos || after.find(kEot) != std::string_view::npos) return;
        const size_t msg = after.find(kMessage);
        if (msg == std::string_view::npos) {
            where_ = Where::header;
            header_.assign(after);
        } else {
            open_recipient(parse_recipient(after.substr(0, msg)));
        }
    }

    ParsedDelta feed(std::string_view text) override {
        pending_ += text;
        ParsedDelta delta;
        drain(delta, false);
        return delta;
    }

    ParsedDelta finish() override {
        ParsedDelta delta;
        drain(delta, true);
        if (where_ == Where::call && !body_.empty()) close_call(delta);
        return delta;
    }

    std::string_view reasoning_end() const override { return where_ == Where::thinking ? kEom : ""; }

private:
    enum class Where { between, header, thinking, text, call };

    void open_recipient(std::string recipient) {
        recipient_ = std::move(recipient);
        if (recipient_ == "self") {
            where_ = Where::thinking;
        } else if (recipient_.empty() || recipient_ == "user" || recipient_ == "commentary") {
            where_ = Where::text;
            if (wrote_text_) separate_ = true;
        } else {
            where_ = Where::call;
            body_.clear();
        }
    }

    void emit(ParsedDelta& delta, std::string_view text) {
        if (text.empty()) return;
        switch (where_) {
            case Where::thinking:
                delta.reasoning += text;
                break;
            case Where::call:
                body_ += text;
                break;
            case Where::header:
                header_ += text;
                break;
            case Where::text:
            case Where::between:
                if (separate_) delta.content += "\n";
                separate_ = false;
                wrote_text_ = true;
                delta.content += text;
                break;
        }
    }

    void close_call(ParsedDelta& delta) {
        size_t pos = 0;
        size_t found = 0;
        constexpr std::string_view kInvokeOpen = "<atem:invoke ";
        constexpr std::string_view kInvokeClose = "</atem:invoke>";
        constexpr std::string_view kParamOpen = "<atem:parameter ";
        constexpr std::string_view kParamClose = "</atem:parameter>";

        while (true) {
            const size_t inv = body_.find(kInvokeOpen, pos);
            if (inv == std::string::npos) break;
            const size_t tag_end = body_.find('>', inv + kInvokeOpen.size());
            if (tag_end == std::string::npos) break;
            const size_t inv_end = body_.find(kInvokeClose, tag_end + 1);
            const size_t block_end = inv_end == std::string::npos ? body_.size() : inv_end;

            // Extract name="..."
            std::string fn_name = recipient_;
            const std::string_view tag_attrs(body_.data() + inv + kInvokeOpen.size(),
                                             tag_end - (inv + kInvokeOpen.size()));
            if (const size_t npos = tag_attrs.find("name=\""); npos != std::string_view::npos) {
                const size_t vstart = npos + 6;
                if (const size_t vend = tag_attrs.find('"', vstart); vend != std::string_view::npos) {
                    fn_name = unescape_xml_attr(tag_attrs.substr(vstart, vend - vstart));
                }
            }

            nlohmann::ordered_json args = nlohmann::ordered_json::object();
            size_t ppos = tag_end + 1;
            while (ppos < block_end) {
                const size_t p_open = body_.find(kParamOpen, ppos);
                if (p_open == std::string::npos || p_open >= block_end) break;
                const size_t p_tag_end = body_.find('>', p_open + kParamOpen.size());
                if (p_tag_end == std::string::npos || p_tag_end >= block_end) break;
                const size_t p_close = body_.find(kParamClose, p_tag_end + 1);
                if (p_close == std::string::npos || p_close > block_end) break;

                const std::string_view p_attrs(body_.data() + p_open + kParamOpen.size(),
                                               p_tag_end - (p_open + kParamOpen.size()));
                std::string pname;
                if (const size_t npos = p_attrs.find("name=\""); npos != std::string_view::npos) {
                    const size_t vstart = npos + 6;
                    if (const size_t vend = p_attrs.find('"', vstart); vend != std::string_view::npos) {
                        pname = unescape_xml_attr(p_attrs.substr(vstart, vend - vstart));
                    }
                }
                if (!pname.empty()) {
                    const std::string_view pval(body_.data() + p_tag_end + 1, p_close - (p_tag_end + 1));
                    args[pname] = parse_param_value(pval);
                }
                ppos = p_close + kParamClose.size();
            }

            if (!fn_name.empty()) {
                delta.tool_calls.push_back({id_prefix_ + "_" + std::to_string(calls_++), std::move(fn_name), args.dump()});
                ++found;
            }
            pos = inv_end == std::string::npos ? body_.size() : inv_end + kInvokeClose.size();
        }

        if (found == 0 && !body_.empty()) {
            where_ = Where::text;
            emit(delta, body_);
        }
        body_.clear();
    }

    void drain(ParsedDelta& delta, bool at_end) {
        for (;;) {
            const size_t at = pending_.find("<|");
            if (at == std::string::npos) {
                const size_t keep = !at_end && !pending_.empty() && pending_.back() == '<' ? 1 : 0;
                emit(delta, std::string_view(pending_).substr(0, pending_.size() - keep));
                pending_.erase(0, pending_.size() - keep);
                return;
            }
            emit(delta, std::string_view(pending_).substr(0, at));
            pending_.erase(0, at);
            // Special tokens are <|letters_digits_underscores|>.
            size_t close = 2;
            while (close < pending_.size() &&
                   (std::isalnum(static_cast<unsigned char>(pending_[close])) != 0 || pending_[close] == '_')) {
                ++close;
            }
            if (close == pending_.size() || (close + 1 == pending_.size() && pending_[close] == '|')) {
                if (at_end) {
                    emit(delta, pending_);
                    pending_.clear();
                }
                return;
            }
            if (pending_[close] != '|' || close + 1 >= pending_.size() || pending_[close + 1] != '>') {
                emit(delta, "<|");
                pending_.erase(0, 2);
                continue;
            }
            const std::string token = pending_.substr(0, close + 2);
            pending_.erase(0, close + 2);

            if (token == kStart) {
                if (where_ == Where::call) close_call(delta);
                where_ = Where::header;
                header_.clear();
            } else if (token == kMessage) {
                if (where_ == Where::header) {
                    open_recipient(parse_recipient(header_));
                    header_.clear();
                } else {
                    emit(delta, token);
                }
            } else if (token == kEom || token == kEot) {
                if (where_ == Where::call) close_call(delta);
                where_ = Where::between;
                header_.clear();
            }
            // Other control tokens (e.g. <|end_of_text|>) are consumed silently.
        }
    }

    std::string id_prefix_;
    size_t calls_ = 0;
    Where where_ = Where::between;
    std::string header_;
    std::string recipient_;
    std::string body_;
    std::string pending_;
    bool wrote_text_ = false;
    bool separate_ = false;
};

}  // namespace

std::unique_ptr<OutputParser> make_muse_glimmer_parser(std::string_view prompt_tail) {
    return std::make_unique<MuseGlimmerParser>(prompt_tail);
}

}  // namespace xs::chat

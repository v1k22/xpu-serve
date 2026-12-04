// The Qwen 4 output dialect. Qwen 4's encoding (encoding_qwen4.py) renders an assistant turn tightly:
//   <think>REASONING</think>CONTENT<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n
//   </tool_call><tool_call>...</tool_call><|im_end|>
// and the generation prompt ends in "<think>" (the model writes reasoning or </think> next) or, with thinking off, in
// "<think></think>". The reference reads a reply with parse_assistant_response_ids, on token ids: the body is the
// prompt's prefill plus the reply; if it starts with <think>, reasoning runs to </think>; content runs from there to
// the first <tool_call>; each <tool_call>...</tool_call> must match its markup exactly; whatever lies between or after
// calls is ignored. This parser does the same on text, one feed() at a time:
//   - reasoning and content are verbatim (no whitespace is trimmed: the encoder strips both when it renders them back);
//   - inside reasoning only </think> is a marker; in content only <tool_call>: <think>, </think>, </tool_call> and a
//     bare <function=...> are content text, as the reference decodes them;
//   - after the first <tool_call>, text outside calls is dropped (the reference and the SGLang detector both drop it);
//   - parameter values are typed by the tool's schema when the request's tools give one (the detector's _decode_value),
//     else as the JSON they spell or as text (both references).
// Where the reference raises, a stream cannot; this parser instead keeps reasoning that never closes as reasoning,
// surfaces a call whose markup does not match as content (markers included), and at the end accepts a call that only
// lacks </tool_call> when the rest matches. End-of-turn tokens (<|im_end|>) are stripped by the engine before text
// reaches here. Text cannot tell a control token from the same characters written as ordinary tokens; the reference
// can (it parses ids).

#include "chat/qwen4_parser.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "chat/qwen4_pyjson.h"
#include "util/error.h"

namespace xs::chat {
namespace qwen4 {
namespace {

using ordered_json = nlohmann::ordered_json;
namespace pyj = xs::chat::qwen4::py;

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kCallOpen = "<tool_call>";
constexpr std::string_view kCallClose = "</tool_call>";
constexpr std::string_view kFunctionOpen = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParameterOpen = "<parameter=";
constexpr std::string_view kParameterClose = "</parameter>";

const ordered_json& get(const ordered_json& obj, std::string_view key) {
    static const ordered_json null;
    if (!obj.is_object()) return null;
    const auto it = obj.find(key);
    return it == obj.end() ? null : *it;
}

std::string ascii_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

// The newline the markup allows at `pos`: "\r\n" or "\n" (the regexes' \r?\n), its length; 0 for none.
size_t newline_at(std::string_view s, size_t pos) {
    if (pos < s.size() && s[pos] == '\n') return 1;
    if (pos + 1 < s.size() && s[pos] == '\r' && s[pos + 1] == '\n') return 2;
    return 0;
}

// The first '>' at or after `from` that a newline follows: where a lazy (.*?)>\r?\n stops. npos when none.
size_t name_end(std::string_view s, size_t from) {
    for (size_t q = s.find('>', from); q != std::string_view::npos; q = s.find('>', q + 1)) {
        if (newline_at(s, q + 1) != 0) return q;
    }
    return std::string_view::npos;
}

struct Parameter {
    std::string_view key, value;
};

// _PARAMETER_RE.finditer(body): (?:^|\r?\n)<parameter=(KEY.*?)>\r?\n(VALUE.*?)\r?\n</parameter>, DOTALL, no MULTILINE.
// Lazy KEY ends at the first '>' a newline follows; lazy VALUE at the first "\r\n</parameter>" or "\n</parameter>";
// text that does not match is skipped.
std::vector<Parameter> parameters(std::string_view body) {
    std::vector<Parameter> out;
    // A match of the rest of the pattern from `k`, where "<parameter=" must start; its end, or npos.
    const auto rest = [&](size_t k) -> size_t {
        if (!body.substr(k).starts_with(kParameterOpen)) return std::string_view::npos;
        const size_t key_start = k + kParameterOpen.size();
        const size_t q = name_end(body, key_start);
        if (q == std::string_view::npos) return std::string_view::npos;
        const size_t v0 = q + 1 + newline_at(body, q + 1);
        for (size_t v = body.find_first_of("\r\n", v0); v != std::string_view::npos;
             v = body.find_first_of("\r\n", v + 1)) {
            const size_t nl = newline_at(body, v);
            if (nl != 0 && body.substr(v + nl).starts_with(kParameterClose)) {
                out.push_back({body.substr(key_start, q - key_start), body.substr(v0, v - v0)});
                return v + nl + kParameterClose.size();
            }
        }
        return std::string_view::npos;
    };
    size_t pos = 0;
    while (pos < body.size()) {
        size_t end = std::string_view::npos;
        if (pos == 0) end = rest(0);  // ^
        if (end == std::string_view::npos) {
            const size_t nl = newline_at(body, pos);
            if (nl != 0) end = rest(pos + nl);
        }
        pos = end == std::string_view::npos ? pos + 1 : end;
    }
    return out;
}

// _properties(name, tools): the "properties" of the first OpenAI-style tool ({"type": "function", "function": {...}})
// whose function has this name; null when there is none or they are not an object.
const ordered_json* properties_of(std::string_view name, const ordered_json& tools) {
    if (!tools.is_array()) return nullptr;
    for (const ordered_json& tool : tools) {
        if (get(tool, "type") != "function") continue;
        const ordered_json& function = get(tool, "function");
        const ordered_json& fn_name = get(function, "name");
        if (!fn_name.is_string() || fn_name.get_ref<const std::string&>() != name) continue;
        // The first tool of that name decides, even when it gives no properties.
        const ordered_json& properties = get(get(function, "parameters"), "properties");
        return properties.is_object() ? &properties : nullptr;
    }
    return nullptr;
}

bool is_int(const ordered_json& v) {
    return v.is_number_integer() || pyj::is_big_int(v);  // nlohmann's is_number_integer covers unsigned too
}

}  // namespace

std::optional<std::string> schema_type(const ordered_json& schema) {
    if (!schema.is_object()) return std::nullopt;
    const ordered_json& direct = get(schema, "type");
    if (direct.is_string()) return ascii_lower(direct.get<std::string>());
    if (direct.is_array()) {
        for (const ordered_json& item : direct) {
            if (item != "null") return ascii_lower(pyj::str(item));
        }
        return "null";
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const ordered_json& choices = get(schema, key);
        if (!choices.is_array()) continue;
        for (const ordered_json& choice : choices) {
            const std::optional<std::string> t = schema_type(choice);
            if (t && !t->empty() && *t != "null") return t;
        }
        return std::nullopt;
    }
    if (schema.contains("properties")) return "object";
    if (schema.contains("items")) return "array";
    const ordered_json& e = get(schema, "enum");
    if (e.is_array()) {
        std::vector<const ordered_json*> values;
        for (const ordered_json& item : e) {
            if (!item.is_null()) values.push_back(&item);
        }
        const auto all = [&](auto pred) {
            return std::all_of(values.begin(), values.end(), [&](auto* v) { return pred(*v); });
        };
        if (values.empty()) return "null";
        if (all([](const ordered_json& v) { return v.is_string(); })) return "string";
        if (all([](const ordered_json& v) { return v.is_boolean(); })) return "boolean";
        if (all([](const ordered_json& v) { return is_int(v); })) return "integer";
        if (all([](const ordered_json& v) { return is_int(v) || v.is_number_float(); })) return "number";
    }
    return std::nullopt;
}

ordered_json decode_value(std::string_view raw, const ordered_json* schema) {
    const std::optional<std::string> kind = schema ? schema_type(*schema) : std::nullopt;
    const ordered_json text(std::string{raw});
    if (kind == "string") return text;
    ordered_json value;
    try {
        value = pyj::loads(raw);
    } catch (const xs::Error&) {
        return text;
    }
    ordered_json out = value;
    if (kind == "integer") {
        if (is_int(value)) {
            out = value;
        } else if (value.is_number_float() && std::isfinite(value.get<double>()) &&
                   value.get<double>() == std::trunc(value.get<double>())) {
            out = pyj::int_of_double(value.get<double>());
        } else {
            out = text;
        }
    } else if (kind == "number") {
        out = is_int(value) || value.is_number_float() ? value : text;
    } else if (kind == "boolean") {
        out = value.is_boolean() ? value : text;
    } else if (kind == "object") {
        out = value.is_object() ? value : text;
    } else if (kind == "array") {
        out = value.is_array() ? value : text;
    } else if (kind == "null") {
        out = value.is_null() ? value : text;
    }
    return pyj::has_non_finite(out) ? text : out;
}

std::optional<ParsedCall> parse_tool_call(std::string_view inner, const ordered_json& tools) {
    // _TOOLCALL_RE.fullmatch("<tool_call>" + inner + "</tool_call>"):
    //   <tool_call>\r?\n<function=(NAME.*?)>\r?\n(BODY.*?)</function>\r?\n</tool_call>
    size_t p = newline_at(inner, 0);
    if (p == 0 || !inner.substr(p).starts_with(kFunctionOpen)) return std::nullopt;
    p += kFunctionOpen.size();
    size_t body_end = 0;
    if (inner.ends_with("</function>\r\n")) {
        body_end = inner.size() - kFunctionClose.size() - 2;
    } else if (inner.ends_with("</function>\n")) {
        body_end = inner.size() - kFunctionClose.size() - 1;
    } else {
        return std::nullopt;
    }
    const size_t q = name_end(inner, p);
    if (q == std::string_view::npos) return std::nullopt;
    const size_t b0 = q + 1 + newline_at(inner, q + 1);
    if (b0 > body_end) return std::nullopt;

    ParsedCall call{std::string(inner.substr(p, q - p)), ordered_json::object()};
    const ordered_json* properties = properties_of(call.name, tools);
    for (const Parameter& param : parameters(inner.substr(b0, body_end - b0))) {
        const std::string key(param.key);
        const ordered_json* schema = nullptr;
        if (properties != nullptr) {
            if (const auto it = properties->find(key); it != properties->end()) schema = &*it;
        }
        call.arguments[key] = decode_value(param.value, schema);  // a repeated key: first place, last value
    }
    return call;
}

namespace {

// Where the prompt left the reply, and what each state looks for.
enum class Mode {
    start,      // the body so far may still begin with <think>
    reasoning,  // until </think>
    content,    // until the first <tool_call>
    call,       // inside <tool_call>, until </tool_call>
    after,      // past the first call: only further calls count
};

// The length of the longest proper prefix of `marker` that `buffer` ends with.
size_t partial_suffix(std::string_view buffer, std::string_view marker) {
    for (size_t len = std::min(buffer.size(), marker.size() - 1); len > 0; --len) {
        if (marker.starts_with(buffer.substr(buffer.size() - len))) return len;
    }
    return 0;
}

class Qwen4Parser final : public OutputParser {
public:
    Qwen4Parser(std::string_view prompt_tail, ordered_json tools)
        : tools_(std::move(tools)), id_prefix_(call_id_prefix()) {
        // The body starts after the open assistant turn's header; what the prompt already holds of it (the prefill)
        // is run through the states without output.
        constexpr std::string_view header = "<|im_start|>assistant\n";
        const size_t last_turn = prompt_tail.rfind("<|im_start|>");
        if (last_turn != std::string_view::npos && prompt_tail.substr(last_turn).starts_with(header)) {
            open_turn_ = true;
            ParsedDelta discarded;
            pending_.assign(prompt_tail.substr(last_turn + header.size()));
            drain(discarded, /*at_end=*/false);
        }
    }

    ParsedDelta feed(std::string_view text) override {
        pending_ += text;
        ParsedDelta delta;
        drain(delta, /*at_end=*/false);
        return delta;
    }

    ParsedDelta finish() override {
        ParsedDelta delta;
        drain(delta, /*at_end=*/true);
        if (mode_ == Mode::call) {
            // Only </tool_call> is missing (generation stopped there): a call when the rest is whole, else content.
            if (auto call = parse_tool_call(call_body_, tools_)) {
                add_call(delta, std::move(*call));
            } else {
                delta.content += std::string(kCallOpen) + call_body_;
            }
            call_body_.clear();
            mode_ = Mode::after;
        }
        return delta;
    }

    std::string_view reasoning_end() const override { return mode_ == Mode::reasoning ? kThinkClose : ""; }

    // A turn left open without a think block (not Qwen 4's own generation prompt): a reply that starts with <think>
    // reasons first.
    Thought own_thought() const override {
        return open_turn_ && mode_ == Mode::start ? Thought{kThinkOpen, kThinkClose} : Thought{};
    }

private:
    void drain(ParsedDelta& delta, bool at_end) {
        for (;;) {
            switch (mode_) {
                case Mode::start:
                    if (pending_.starts_with(kThinkOpen)) {
                        pending_.erase(0, kThinkOpen.size());
                        mode_ = Mode::reasoning;
                    } else if (!at_end && kThinkOpen.starts_with(pending_)) {
                        return;  // maybe <think> still
                    } else {
                        mode_ = Mode::content;
                    }
                    break;
                case Mode::reasoning:
                    if (!until(kThinkClose, &delta.reasoning, at_end)) return;
                    mode_ = Mode::content;
                    break;
                case Mode::content:
                    if (!until(kCallOpen, &delta.content, at_end)) return;
                    open_call();
                    break;
                case Mode::after:
                    if (!until(kCallOpen, nullptr, at_end)) return;
                    open_call();
                    break;
                case Mode::call: {
                    // The body accumulates; only its unscanned end (plus a marker's length) is searched again.
                    const size_t from =
                        call_body_.size() >= kCallClose.size() ? call_body_.size() - kCallClose.size() + 1 : 0;
                    call_body_ += pending_;
                    pending_.clear();
                    const size_t close = call_body_.find(kCallClose, from);
                    if (close == std::string::npos) return;
                    pending_ = call_body_.substr(close + kCallClose.size());
                    call_body_.resize(close);
                    close_call(delta);
                    break;
                }
            }
        }
    }

    // Moves the text before `marker` to *out (null: drops it) and consumes the marker: true. Without the marker, moves
    // all but a possible start of it (everything at the end) and returns false.
    bool until(std::string_view marker, std::string* out, bool at_end) {
        const size_t pos = pending_.find(marker);
        if (pos != std::string::npos) {
            if (out) out->append(pending_, 0, pos);
            pending_.erase(0, pos + marker.size());
            return true;
        }
        const size_t keep = at_end ? 0 : partial_suffix(pending_, marker);
        if (out) out->append(pending_, 0, pending_.size() - keep);
        pending_.erase(0, pending_.size() - keep);
        return false;
    }

    void open_call() {
        call_body_.clear();
        mode_ = Mode::call;
    }

    // A call whose markup does not match is content, markers included, rather than lost.
    void close_call(ParsedDelta& delta) {
        if (auto call = parse_tool_call(call_body_, tools_)) {
            add_call(delta, std::move(*call));
        } else {
            delta.content += std::string(kCallOpen) + call_body_ + std::string(kCallClose);
        }
        call_body_.clear();
        mode_ = Mode::after;
    }

    void add_call(ParsedDelta& delta, ParsedCall call) {
        delta.tool_calls.push_back(ToolCall{id_prefix_ + std::to_string(calls_made_++), std::move(call.name),
                                            pyj::dumps_compact(call.arguments)});
    }

    const ordered_json tools_;
    const std::string id_prefix_;  // random per response; the call counter makes ids unique within it
    bool open_turn_ = false;       // the prompt ends in an open assistant turn
    size_t calls_made_ = 0;
    Mode mode_ = Mode::start;
    std::string pending_;    // text not yet classified: at most a possible marker prefix
    std::string call_body_;  // the open call's text so far
};

}  // namespace
}  // namespace qwen4

std::unique_ptr<OutputParser> make_qwen4_parser(std::string_view prompt_tail, const nlohmann::ordered_json& tools) {
    return std::make_unique<qwen4::Qwen4Parser>(prompt_tail, tools);
}

}  // namespace xs::chat

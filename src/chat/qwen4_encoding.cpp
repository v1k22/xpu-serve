// A port of encoding_qwen4.py (Qwen4ChatEncoder.encode and what it calls), kept in the reference's order so the two
// can be read side by side. Comments name the reference's function each piece ports; where Python's behaviour on an
// unusual input type is implicit (iterating a dict, joining a non-string, truthiness), the comment says what it does.

#include "chat/qwen4_encoding.h"

#include <algorithm>
#include <map>
#include <string_view>

#include "chat/qwen4_pyjson.h"
#include "util/error.h"

namespace xs::chat::qwen4 {
namespace {

constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>";
constexpr std::string_view kToolCallOpen = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd = "<|vision_end|>";
constexpr std::string_view kAudioStart = "<|audio_start|>";
constexpr std::string_view kAudioEnd = "<|audio_end|>";

constexpr std::string_view kDefaultToolSystem = "";  // Qwen4ChatEncoder.DEFAULT_TOOL_SYSTEM
constexpr std::string_view kRoles[] = {"system", "user", "assistant", "tool"};
constexpr std::string_view kEfforts[] = {"xhigh", "high", "low", "off"};
constexpr const char* kRolesText = "('system', 'user', 'assistant', 'tool')";
constexpr const char* kEffortsText = "('xhigh', 'high', 'low', 'off')";

const ordered_json& null_json() {
    static const ordered_json null;
    return null;
}

// dict.get(key) on an object (the caller has checked it is one): the value or None.
const ordered_json& get(const ordered_json& obj, std::string_view key) {
    const auto it = obj.find(key);
    return it == obj.end() ? null_json() : *it;
}

bool has(const ordered_json& obj, std::string_view key) {
    return obj.find(key) != obj.end();
}

// The Python type name of a JSON value, for messages that name what was wrong.
const char* py_type(const ordered_json& v) {
    if (v.is_null()) return "NoneType";
    if (v.is_boolean()) return "bool";
    if (v.is_number_float()) return "float";
    if (v.is_number() || py::is_big_int(v)) return "int";
    if (v.is_string()) return "str";
    if (v.is_array()) return "list";
    if (v.is_object()) return "dict";
    return v.type_name();
}

std::string where(size_t source) {
    return source == kNoSource ? std::string("the prompt's system turn") : str_cat("messages[", source, "]");
}

// A message of the normalized view, and its index in the caller's messages (kNoSource for the turns encode adds).
struct Message {
    ordered_json m;
    size_t source = kNoSource;
};

// _tool_call_id_index: opaque call id (as str()) -> 1-based position in tool_calls and the function's name. Every list
// entry advances the position; entries that are not objects or have no id are skipped; a repeated id keeps its first.
struct CallRef {
    size_t position = 0;
    ordered_json name;
};

std::map<std::string, CallRef> tool_call_id_index(const ordered_json& tool_calls) {
    std::map<std::string, CallRef> index;
    if (!tool_calls.is_array()) return index;
    size_t position = 0;
    for (const ordered_json& call : tool_calls) {
        ++position;
        if (!call.is_object()) continue;
        const ordered_json& id = get(call, "id");
        if (id.is_null()) continue;
        std::string key = py::str(id);
        if (index.contains(key)) continue;
        const ordered_json& function = get(call, "function");
        index.emplace(std::move(key),
                      CallRef{position, function.is_object() ? get(function, "name") : get(call, "name")});
    }
    return index;
}

// _reorder_tool_results: each run of consecutive tool messages is put in the order of the calls they answer (matched
// by tool_call_id, or id when the message has no tool_call_id key, against the ids of the latest assistant message's
// tool_calls), when every message of the run matches; otherwise the run keeps its order. Matched messages get the
// call's function name as "tool" (and as "name" when they have one); neither is rendered.
std::vector<Message> reorder_tool_results(std::vector<Message> messages) {
    std::vector<Message> out;
    out.reserve(messages.size());
    std::map<std::string, CallRef> id_index;
    const size_t n = messages.size();
    size_t i = 0;
    while (i < n) {
        const ordered_json& m = messages[i].m;
        const ordered_json& role = get(m, "role");
        if (role == "assistant") {
            id_index = tool_call_id_index(get(m, "tool_calls"));
            out.push_back(std::move(messages[i++]));
            continue;
        }
        if (role != "tool") {
            out.push_back(std::move(messages[i++]));
            continue;
        }
        struct Item {
            size_t position;  // 0: unresolved
            size_t offset;
            size_t index;
            const CallRef* call;
        };
        std::vector<Item> run;
        bool unresolved = false;
        for (size_t offset = 0; i < n && get(messages[i].m, "role") == "tool"; ++i, ++offset) {
            const ordered_json& tm = messages[i].m;
            const ordered_json& cid = has(tm, "tool_call_id") ? get(tm, "tool_call_id") : get(tm, "id");
            const CallRef* call = nullptr;
            if (!cid.is_null()) {
                const auto it = id_index.find(py::str(cid));
                if (it != id_index.end()) call = &it->second;
            }
            if (call == nullptr) unresolved = true;
            run.push_back({call ? call->position : 0, offset, i, call});
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const Item& a, const Item& b) {
                return a.position != b.position ? a.position < b.position : a.offset < b.offset;
            });
        }
        for (const Item& item : run) {
            Message msg = std::move(messages[item.index]);
            if (!unresolved && !item.call->name.is_null()) {
                msg.m["tool"] = item.call->name;
                if (has(msg.m, "name")) msg.m["name"] = item.call->name;
            }
            out.push_back(std::move(msg));
        }
    }
    return out;
}

// normalize_messages, as the list of messages with their sources.
std::vector<Message> normalized(const ordered_json& messages, std::optional<bool> preserve_thinking) {
    const bool preserve = preserve_thinking.value_or(true);
    std::vector<Message> msgs;
    if (messages.is_array()) {
        for (size_t i = 0; i < messages.size(); ++i)
            msgs.push_back({messages[i], i});
    } else if ((messages.is_object() || messages.is_string()) && !py::truthy(messages)) {
        // An empty dict or string iterates as an empty conversation.
    } else {
        // A non-empty dict or string yields keys or characters, which are no messages; the rest is not iterable.
        fail("messages must be a list of message objects, got ", py_type(messages));
    }

    for (Message& msg : msgs) {
        ordered_json& m = msg.m;
        if (!m.is_object()) {
            fail(where(msg.source), " must be a message object (a dict), got ", py_type(m), " ", py::repr(m));
        }
        if (get(m, "role") == "developer") m["role"] = "system";  // the developer role is rendered as a system turn
        if (!has(m, "role")) fail(where(msg.source), " has no 'role'");
        const ordered_json& role = m["role"];
        if (!role.is_string() ||
            std::find(std::begin(kRoles), std::end(kRoles), role.get<std::string>()) == std::end(kRoles)) {
            fail(where(msg.source), ": unsupported message role: ", py::repr(role), ", expected ", kRolesText);
        }
        // Reasoning content may be passed as `reasoning`.
        if (!has(m, "reasoning_content") && has(m, "reasoning")) {
            ordered_json reasoning = std::move(m["reasoning"]);
            m.erase("reasoning");
            m["reasoning_content"] = std::move(reasoning);
        }
    }

    if (!preserve) {
        // Reasoning survives on and after the last user turn; with no user turn, all of it (a tool or system message
        // does not begin a new task).
        size_t last_user = 0;
        bool any_user = false;
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (get(msgs[i].m, "role") == "user") {
                last_user = i;
                any_user = true;
            }
        }
        for (size_t i = 0; any_user && i < last_user; ++i) {
            if (get(msgs[i].m, "role") == "assistant") msgs[i].m["reasoning_content"] = ordered_json::array();
        }
    }
    return reorder_tool_results(std::move(msgs));
}

// _normalize_tools: each tool as {"type": "function", "function": ...}. A tool already of that shape is kept as it
// is, extra keys included; one with a "function" key but another type is rewrapped (other keys dropped); any other
// object is a bare function schema.
std::vector<ordered_json> normalize_tools(const ordered_json& tools) {
    std::vector<ordered_json> out;
    if (!py::truthy(tools)) return out;
    if (!tools.is_array()) {
        // A non-empty dict or string iterates as keys or characters (no tool specs); a number is not iterable.
        fail("tools must be a list of tool definitions, got ", py_type(tools));
    }
    for (const ordered_json& t : tools) {
        if (!t.is_object()) fail("unsupported tool spec: ", py::repr(t));
        if (get(t, "type") == "function" && has(t, "function")) {
            out.push_back(t);
        } else if (has(t, "function")) {
            out.push_back(ordered_json{{"type", "function"}, {"function", t["function"]}});
        } else {
            out.push_back(ordered_json{{"type", "function"}, {"function", t}});
        }
    }
    return out;
}

// _as_text: a string as is, anything else as json.dumps(ensure_ascii=False).
std::string as_text(const ordered_json& v) {
    return v.is_string() ? v.get<std::string>() : py::dumps(v);
}

// _reasoning_to_text: a string verbatim; a list of parts joined (strings as is, the text of {"type": "text"} or
// untyped parts, any other part as JSON); None as ""; anything else as JSON.
std::string reasoning_to_text(const ordered_json& reasoning, const std::string& context) {
    if (reasoning.is_null()) return "";
    if (reasoning.is_string()) return reasoning.get<std::string>();
    if (!reasoning.is_array()) return py::dumps(reasoning);
    std::string out;
    for (size_t i = 0; i < reasoning.size(); ++i) {
        const ordered_json& part = reasoning[i];
        if (part.is_string()) {
            out += part.get<std::string>();
        } else if (part.is_object() && (get(part, "type").is_null() || get(part, "type") == "text")) {
            const auto it = part.find("text");
            if (it == part.end()) continue;  // part.get("text", "")
            // "".join() refuses anything but strings.
            if (!it->is_string()) {
                fail(context, ".reasoning_content[", i, "].text must be a string, got ", py_type(*it));
            }
            out += it->get<std::string>();
        } else {
            out += py::dumps(part);
        }
    }
    return out;
}

// _normalize_arguments: a tool call's arguments as ordered (key, value) pairs. A JSON string (OpenAI) is parsed
// (empty or whitespace: none); an object (transformers) gives its items; a list of objects gives all their items in
// order, repeated keys included. strict_arguments is on: anything else throws.
std::vector<std::pair<std::string, ordered_json>> normalize_arguments(const ordered_json& arguments,
                                                                      const std::string& context) {
    std::vector<std::pair<std::string, ordered_json>> pairs;
    if (arguments.is_null()) return pairs;
    ordered_json parsed;
    const ordered_json* value = &arguments;
    if (arguments.is_string()) {
        const std::string_view s = py::strip(arguments.get_ref<const std::string&>());
        if (s.empty()) return pairs;
        try {
            parsed = py::loads(s);
        } catch (const Error& e) {
            fail(context, ": tool arguments not valid JSON: ", py::repr(arguments), " (", e.what(), ")");
        }
        value = &parsed;
    }
    if (value->is_object()) {
        for (const auto& [key, v] : value->items())
            pairs.emplace_back(key, v);
        return pairs;
    }
    if (value->is_array()) {
        for (const ordered_json& item : *value) {
            if (!item.is_object()) fail(context, ": list argument element must be dict, got ", py::repr(item));
            for (const auto& [key, v] : item.items())
                pairs.emplace_back(key, v);
        }
        return pairs;
    }
    fail(context, ": unsupported arguments type: <class '", py_type(*value), "'>");
}

class Renderer {
public:
    explicit Renderer(std::vector<Segment>& segs) : segs_(segs) {}

    // _sp: scaffolding, special tokens recognized. _dt: data, special-token spellings stay text. Empty text is
    // dropped.
    static void sp(std::vector<Segment>& segs, std::string_view text) {
        if (!text.empty()) segs.push_back(Segment{std::string(text), true});
    }
    static void dt(std::vector<Segment>& segs, std::string_view text) {
        if (!text.empty()) segs.push_back(Segment{std::string(text), false});
    }

    void system(const Message& msg, const std::vector<ordered_json>* tools) {
        sp(segs_, str_cat(kImStart, "system\n"));
        std::vector<Segment> content;
        render_content(content, get(msg.m, "content"), msg.source);
        const bool has_text =
            std::any_of(content.begin(), content.end(), [](const Segment& s) { return !s.text.empty(); });
        append(content);
        if (tools != nullptr && !tools->empty()) {
            if (has_text) sp(segs_, "\n\n");  // zero-text content adds no separator
            tools_block(*tools);
        }
        sp(segs_, str_cat(kImEnd, "\n"));
    }

    void user(const Message& msg) {
        sp(segs_, str_cat(kImStart, "user\n"));
        render_content(segs_, get(msg.m, "content"), msg.source);
        sp(segs_, str_cat(kImEnd, "\n"));
    }

    void tool(const Message& msg) {
        sp(segs_, str_cat(kImStart, "tool\n"));
        render_content(segs_, get(msg.m, "content"), msg.source);
        // Association ids and the legacy <tool_response> wrappers are not rendered.
        sp(segs_, str_cat("\n", kImEnd, "\n"));
    }

    void assistant(const Message& msg) {
        const ordered_json& m = msg.m;
        const std::string context = where(msg.source);
        sp(segs_, str_cat(kImStart, "assistant\n"));
        const ordered_json& tool_calls = get(m, "tool_calls");

        std::vector<Segment> content;
        render_content(content, get(m, "content"), msg.source);
        // The content's outer whitespace is trimmed up to the first media placeholder on each side; a text part
        // emptied by it stays in the list (with empty text).
        for (Segment& s : content) {
            if (s.text.empty()) continue;
            if (s.allow_special) break;
            s.text = std::string(py::lstrip(s.text));
            if (!s.text.empty()) break;
        }
        for (auto it = content.rbegin(); it != content.rend(); ++it) {
            if (it->text.empty()) continue;
            if (it->allow_special) break;
            it->text = std::string(py::rstrip(it->text));
            if (!it->text.empty()) break;
        }

        // Every assistant turn has exactly one tight think block, its reasoning stripped; empty is <think></think>.
        const std::string reasoning = std::string(py::strip(reasoning_to_text(get(m, "reasoning_content"), context)));
        sp(segs_, kThinkOpen);
        dt(segs_, reasoning);
        sp(segs_, kThinkClose);

        append(content);
        // `m.get("tool_calls") or []`: any false value is no calls; a true one that is no list iterates as keys,
        // characters or not at all, never as tool calls.
        if (py::truthy(tool_calls)) {
            if (!tool_calls.is_array()) fail(context, ".tool_calls must be a list, got ", py_type(tool_calls));
            for (size_t i = 0; i < tool_calls.size(); ++i) {
                tool_call(tool_calls[i], str_cat(context, ".tool_calls[", i, "]"));
            }
        }
        sp(segs_, kImEnd);
        sp(segs_, "\n");
    }

    void generation_prompt(bool thinking_off) {
        sp(segs_, str_cat(kImStart, "assistant\n"));
        // Adaptive mode: the model's next token may be </think> or reasoning. Thinking off pre-fills the empty
        // block. No padding newline either way.
        sp(segs_, kThinkOpen);
        if (thinking_off) sp(segs_, kThinkClose);
    }

    // Where the content parts of the media placeholders are, in the order of the prompt.
    const std::vector<const ordered_json*>& media_parts() const { return media_parts_; }

private:
    void append(std::vector<Segment>& more) {
        for (Segment& s : more)
            segs_.push_back(std::move(s));
    }

    // _render_content: a string as data; a list of parts (strings and text parts as data, media parts as their
    // placeholders); None as nothing; anything else as JSON data.
    void render_content(std::vector<Segment>& segs, const ordered_json& content, size_t source) {
        if (content.is_null()) return;
        if (content.is_string()) {
            dt(segs, content.get_ref<const std::string&>());
            return;
        }
        if (!content.is_array()) {
            dt(segs, py::dumps(content));
            return;
        }
        for (size_t j = 0; j < content.size(); ++j) {
            const ordered_json& part = content[j];
            if (part.is_string()) {
                dt(segs, part.get_ref<const std::string&>());
                continue;
            }
            const std::string context = str_cat(where(source), ".content[", j, "]");
            if (!part.is_object()) fail(context, ": a content part must be a dict or a string, got ", py_type(part));
            const ordered_json& type = get(part, "type");
            if (type == "text") {
                const auto it = part.find("text");
                if (it == part.end() || it->is_string()) {
                    if (it != part.end()) dt(segs, it->get_ref<const std::string&>());
                } else if (py::truthy(*it)) {
                    // The reference keeps it as a segment whose text is no string; its tokenizer then refuses it.
                    fail(context, ".text must be a string, got ", py_type(*it));
                }  // a false non-string (None, 0, false, [], {}) is dropped like empty text
            } else if (type == "image" || type == "image_url") {
                media(segs, Media::image, source, j, part);
            } else if (type == "video" || type == "video_url") {
                media(segs, Media::video, source, j, part);
            } else if (type == "audio" || type == "audio_url") {
                media(segs, Media::audio, source, j, part);
            } else {
                fail(context, ": unsupported content part type: ", py::repr(type));
            }
        }
    }

    void media(std::vector<Segment>& segs, Media kind, size_t source, size_t part_index, const ordered_json& part) {
        segs.push_back(Segment{std::string(media_placeholder(kind)), true, kind, source, part_index});
        media_parts_.push_back(&part);
    }

    // _tool_call_segments: <tool_call>\n and </tool_call> are control tokens; everything between them is one data
    // segment, so its ids are those of tokenizing the rendered text continuously.
    void tool_call(const ordered_json& tc, const std::string& context) {
        if (!tc.is_object()) fail(context, " must be a tool call object (a dict), got ", py_type(tc));
        const ordered_json& function = get(tc, "function");
        const bool nested = function.is_object();  // _tc_fields
        const ordered_json& holder = nested ? function : tc;
        const auto name_it = holder.find("name");
        if (name_it != holder.end() && !name_it->is_string()) {
            fail(context, nested ? ".function" : "", ".name must be a string, got ", py_type(*name_it));
        }
        const std::string name = name_it == holder.end() ? "" : name_it->get<std::string>();
        const auto pairs =
            normalize_arguments(get(holder, "arguments"), str_cat(context, nested ? ".function" : "", ".arguments"));
        std::string body = str_cat("<function=", name, ">\n");
        for (const auto& [key, value] : pairs) {
            body += str_cat("<parameter=", key, ">\n", as_text(value), "\n</parameter>\n");
        }
        body += "</function>\n";
        segs_.push_back(Segment{str_cat(kToolCallOpen, "\n"), true});
        segs_.push_back(Segment{std::move(body), false});
        segs_.push_back(Segment{std::string(kToolCallClose), true});
    }

    // _render_tools_block
    void tools_block(const std::vector<ordered_json>& tools) {
        sp(segs_,
           "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n");
        for (const ordered_json& t : tools) {
            dt(segs_, py::dumps(t));
            sp(segs_, "\n");
        }
        sp(segs_, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        // Only <tool_call> has boundary tokens; function and parameter names follow Qwen's plain-text XML-ish form.
        sp(segs_, str_cat(kToolCallOpen, "\n"));
        dt(segs_,
           "<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
        sp(segs_, kToolCallClose);
    }

    std::vector<Segment>& segs_;
    std::vector<const ordered_json*> media_parts_;
};

}  // namespace

std::string_view media_placeholder(Media kind) {
    switch (kind) {
        case Media::image:
            return "<|vision_start|><|image_pad|><|vision_end|>";
        case Media::video:
            return "<|vision_start|><|video_pad|><|vision_end|>";
        case Media::audio:
            return "<|audio_start|><|audio_pad|><|audio_end|>";
        case Media::none:
            break;
    }
    return "";
}

std::string normalize_thinking_controls(std::optional<bool> enable_thinking,
                                        const std::optional<std::string>& reasoning_effort) {
    if (reasoning_effort &&
        std::find(std::begin(kEfforts), std::end(kEfforts), *reasoning_effort) == std::end(kEfforts)) {
        fail("unsupported reasoning_effort value: ", py::repr(ordered_json(*reasoning_effort)), ", expected one of ",
             kEffortsText);
    }
    // THINKING_MAPPING: no preference means high; enable_thinking false means off and true anything but off.
    const auto conflict = [&] {
        fail("conflict thinking settings: enable_thinking=", *enable_thinking ? "True" : "False",
             " reasoning_effort=", py::repr(ordered_json(*reasoning_effort)));
    };
    if (!enable_thinking) return reasoning_effort.value_or("high");
    if (!*enable_thinking) {
        if (reasoning_effort && *reasoning_effort != "off") conflict();
        return "off";
    }
    if (reasoning_effort == "off") conflict();
    return reasoning_effort.value_or("high");
}

EncodeOptions options_from_kwargs(const ordered_json& kwargs, bool add_generation_prompt) {
    EncodeOptions o;
    o.add_generation_prompt = add_generation_prompt;
    if (kwargs.is_null()) return o;
    if (!kwargs.is_object()) fail("chat template kwargs must be an object, got ", py_type(kwargs));
    if (const auto it = kwargs.find("enable_thinking"); it != kwargs.end() && !it->is_null()) {
        if (!it->is_boolean()) {
            fail("unsupported enable_thinking value: ", py::repr(*it), ", expected True, False, or None");
        }
        o.enable_thinking = it->get<bool>();
    }
    if (const auto it = kwargs.find("reasoning_effort"); it != kwargs.end() && !it->is_null()) {
        if (!it->is_string()) {
            fail("unsupported reasoning_effort value: ", py::repr(*it), ", expected one of ", kEffortsText);
        }
        o.reasoning_effort = it->get<std::string>();
    }
    if (const auto it = kwargs.find("preserve_thinking"); it != kwargs.end()) {
        if (it->is_null()) {
            o.preserve_thinking = std::nullopt;
        } else if (it->is_boolean()) {
            o.preserve_thinking = it->get<bool>();
        } else {
            fail("unsupported preserve_thinking value: ", py::repr(*it), ", expected True, False, or None");
        }
    }
    return o;
}

ordered_json normalize_messages(const ordered_json& messages, std::optional<bool> preserve_thinking) {
    ordered_json out = ordered_json::array();
    for (Message& msg : normalized(messages, preserve_thinking))
        out.push_back(std::move(msg.m));
    return out;
}

std::vector<Segment> encode(const ordered_json& messages, const ordered_json& tools, const EncodeOptions& options) {
    const std::string effort = normalize_thinking_controls(options.enable_thinking, options.reasoning_effort);
    std::vector<Message> msgs = normalized(messages, options.preserve_thinking);
    const std::vector<ordered_json> tools_norm = normalize_tools(tools);

    // The reasoning effort's instruction is a system turn of its own, always the first.
    msgs.insert(msgs.begin(), Message{ordered_json{{"role", "system"},
                                                   {"content", str_cat("Reasoning effort is set to ", effort, ".")}},
                                      kNoSource});
    // The tools block goes into the leading system turn (always the one above; a default one otherwise).
    std::optional<size_t> tools_target;
    if (!tools_norm.empty()) {
        if (get(msgs.front().m, "role") != "system") {
            msgs.insert(
                msgs.begin(),
                Message{ordered_json{{"role", "system"}, {"content", std::string(kDefaultToolSystem)}}, kNoSource});
        }
        tools_target = 0;
    }

    std::vector<Segment> segs;
    Renderer r(segs);
    for (size_t i = 0; i < msgs.size(); ++i) {
        const std::string role = get(msgs[i].m, "role").get<std::string>();
        if (role == "system") {
            r.system(msgs[i], tools_target == i ? &tools_norm : nullptr);
        } else if (role == "user") {
            r.user(msgs[i]);
        } else if (role == "assistant") {
            r.assistant(msgs[i]);
        } else {
            r.tool(msgs[i]);
        }
    }
    if (options.add_generation_prompt) r.generation_prompt(effort == "off");

    if (options.media_hook) {
        size_t counts[4] = {};
        size_t k = 0;
        for (Segment& s : segs) {
            if (s.media == Media::none) continue;
            const MediaRef ref{s.media, s.message, s.part, counts[static_cast<size_t>(s.media)]++,
                               r.media_parts()[k++]};
            const bool vision = s.media != Media::audio;
            s.text =
                str_cat(vision ? kVisionStart : kAudioStart, options.media_hook(ref), vision ? kVisionEnd : kAudioEnd);
        }
    }
    return segs;
}

std::string render_string(const std::vector<Segment>& segments) {
    std::string out;
    for (const Segment& s : segments)
        out += s.text;
    return out;
}

}  // namespace xs::chat::qwen4

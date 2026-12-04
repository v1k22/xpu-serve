#pragma once

// Qwen4's chat encoding: a port of Qwen4ChatEncoder.encode from the checkpoint's encoding_qwen4.py (which its
// tokenizer's apply_chat_template calls), and of everything it calls. A conversation becomes a list of segments, each
// a piece of text and whether special-token spellings in it are control tokens:
//   allow_special = true   protocol pieces (<|im_start|>assistant\n, <think>, <tool_call>\n, a media placeholder,
//                          the tools block's prose, ...): tokenize with special tokens parsed
//   allow_special = false  message text, reasoning, tool schemas, a tool call's body: tokenize as plain text, so a
//                          user who types <think> gets ordinary tokens
// Tokenizing each segment on its own and concatenating the ids gives the reference's token ids; concatenating the
// texts gives the string the reference's render_string returns (and the compat Jinja template renders).
//
// Byte for byte with the reference, including where it fails: invalid input throws xs::Error naming what is wrong
// wherever the reference raises (or yields a segment its tokenizer refuses, e.g. a content part whose "text" is a
// number). Object key order matters (tool schemas and dict arguments are printed in it), so messages and tools are
// nlohmann::ordered_json, as the server's RequestJson is.

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace xs::chat::qwen4 {

using ordered_json = nlohmann::ordered_json;

inline constexpr size_t kNoSource = static_cast<size_t>(-1);

enum class Media { none, image, video, audio };

struct Segment {
    std::string text;
    bool allow_special = false;
    // On the placeholder of an image, video or audio content part (allow_special; by default
    // "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|><|vision_end|>" or
    // "<|audio_start|><|audio_pad|><|audio_end|>"): its kind, and where the part is in the caller's input,
    // messages[message].content[part]. Tool results are reordered (see encode), so placeholders can come in another
    // order than the input's parts.
    Media media = Media::none;
    size_t message = kNoSource;
    size_t part = kNoSource;

    bool operator==(const Segment& o) const { return text == o.text && allow_special == o.allow_special; }
};

// A media part as the encoder meets it, in the order of the rendered prompt.
struct MediaRef {
    Media kind = Media::none;
    size_t message = kNoSource;                  // index in the caller's messages
    size_t part = kNoSource;                     // index in that message's content
    size_t index = 0;                            // among the prompt's parts of this kind, from 0
    const ordered_json* content_part = nullptr;  // the part itself; valid during the call only
};

// Returns the text that replaces the single pad token of a placeholder (<|image_pad|>, <|video_pad|>,
// <|audio_pad|>); the placeholder keeps its start and end tokens and stays one allow_special segment.
using MediaHook = std::function<std::string(const MediaRef&)>;

struct EncodeOptions {
    bool add_generation_prompt = false;
    std::optional<bool> enable_thinking;           // None
    std::optional<std::string> reasoning_effort;   // None, or "xhigh", "high", "low", "off"
    std::optional<bool> preserve_thinking = true;  // None counts as true
    MediaHook media_hook;                          // unset: the reference's placeholders
};

// The options from a request's chat_template_kwargs, typed as the reference checks them: enable_thinking and
// preserve_thinking must be booleans or null, reasoning_effort a supported string or null (else xs::Error). Other keys
// are ignored (the reference's tokenizer logs and ignores them).
EncodeOptions options_from_kwargs(const ordered_json& kwargs, bool add_generation_prompt);

// Qwen4ChatEncoder.encode(messages, tools, add_generation_prompt=..., enable_thinking=..., reasoning_effort=...,
// preserve_thinking=...). messages: the OpenAI-style array the reference accepts (roles system, developer, user,
// assistant, tool; content a string, a list of parts or null; assistant reasoning_content or reasoning, tool_calls
// with arguments as a JSON string, an object or a list of objects). tools: null or an array of tool definitions.
// Segments may have empty text where the reference keeps one (an assistant content part emptied by trimming).
std::vector<Segment> encode(const ordered_json& messages, const ordered_json& tools, const EncodeOptions& options);

// "".join(segment texts): the rendered prompt.
std::string render_string(const std::vector<Segment>& segments);

// Qwen4ChatEncoder.normalize_messages: the message view encode renders (developer as system, reasoning as
// reasoning_content, preserve_thinking applied, tool results reordered to their calls' order), without the prompt's
// own system turn. The reference's processor collects images and videos from this view, in this order.
ordered_json normalize_messages(const ordered_json& messages, std::optional<bool> preserve_thinking = true);

// Qwen4ChatEncoder.normalize_thinking_controls: the effective reasoning effort ("xhigh", "high", "low", "off") of
// enable_thinking x reasoning_effort; throws on an unsupported value or a conflict (enable_thinking false with an
// effort other than off, true with off).
std::string normalize_thinking_controls(std::optional<bool> enable_thinking,
                                        const std::optional<std::string>& reasoning_effort);

// The placeholder text of a media kind ("" for none).
std::string_view media_placeholder(Media kind);

}  // namespace xs::chat::qwen4

#pragma once

#include <memory>

#include "chat/chat_template.h"

namespace xs::chat {

// Qwen4's chat encoding (qwen4_encoding.h) as a ChatTemplate: render() is the reference's render_string, tokens()
// tokenizes each segment on its own, protocol pieces with special tokens parsed and message text with no added token
// (Tokenizer::encode_ordinary), as the reference's tokenizer does. chat_template_kwargs: enable_thinking,
// reasoning_effort ("xhigh", "high", "low", "off"; high when neither is given) and preserve_thinking (default true:
// history keeps its reasoning).
std::unique_ptr<ChatTemplate> make_qwen4_template();

}  // namespace xs::chat

#pragma once

// What AWQ and GPTQ calibrate on when no text is given: conversations on varied tasks and in many languages, each
// rendered through the model's own chat template (so the template's markers and a reply's opening are in the
// statistics, as they are in every request), between pieces of plain prose (encyclopedia articles, commented code),
// then a few thousand tokens of prose written for this project.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer/tokenizer.h"

namespace xs {

// [{"user": ..., "assistant": ...} or {"text": ...}, ...]: the prompts written for xpu-serve, the replies Qwen3-8B
// gave them (tests/parity/quant/make_calibration_chats.py), conversations and prose in turn.
const nlohmann::json& builtin_calibration_chats();

// Varied prose (science, history, code, math, several languages), written for this project.
const std::string& builtin_calibration_text();

// The tokens every sequence the model reads starts with: those tokenizer.json's post-processor puts before a sequence
// (Llama 3's <|begin_of_text|>), or else the tokenizer's bos when the chat template starts a conversation with it
// (Gemma 4, whose tokenizer.json adds nothing); none for a model without one (Qwen). Calibration samples and
// perplexity's chunks start with them, as every request the model serves does.
std::vector<int32_t> sequence_prefix(const std::filesystem::path& model_dir, const tok::Tokenizer& tokenizer);

// The tokens of the built-in data for the model in `model_dir`, in order: each conversation through its chat template
// (as "user\n\nassistant" text when it has none), each piece of prose as it is; then the project's prose.
std::vector<int32_t> builtin_calibration_tokens(const std::filesystem::path& model_dir,
                                                const tok::Tokenizer& tokenizer);

}  // namespace xs

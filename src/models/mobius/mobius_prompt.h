#pragma once

// MOBIUS-1 Flash (vllm-sr/mobius-1-flash): the prompt of the core decision questions (choice, noul, score).
// Reference: the checkpoint's mobius_prompt.py and mobius_request.py (Request.core).
//
// The model reads one state followed by one stretch per question. The state is a ChatML user turn: the system prompt,
// then the optional list of the request's questions, "State:" and the state as text. Text is read as text (ordinary
// tokens: added tokens are never matched); only the template's control tokens are inserted by id. The state ends at
// the last token wholly inside its text, and any token crossing into the trailing blank line opens every question
// instead. Each question tail continues the user turn with the question, its options under the answer codes, the
// fixed reply instruction, and the assistant header with an empty thought; the answer is read at its last token. A
// noul's options are listed false then true, opposite DecisionQuestion::options order. Extensions (extract, span,
// verify, relation, box, track) and pictures/video are not part of this prompt.

#include <cstdint>
#include <string>
#include <vector>

#include "models/decision.h"

namespace xs::mobius {

inline constexpr int64_t kPositions = 65536;  // the state with its longest question
inline constexpr int64_t kTokens = 524288;    // the state with all its questions
inline constexpr int64_t kQuestions = 4096;   // the questions of one request

// The request as tokens: `result[0]` is the state's own tokens; `result[i + 1]` is the tokens of question i behind the
// state (the state's lead followed by the question's prompt), whose last token is its answer read-out token. `codes`
// are the answer codes of the options in prompt order. `most_listed`: list the questions in front of the state up to
// this many. `max_tokens`: cap on the state with its longest question (also capped at kPositions); the state with all
// its questions is capped at kTokens. Throws DecisionRefused for a question the model does not take, a request over
// kQuestions, or one over a token limit (nothing is truncated).
std::vector<std::vector<int32_t>> plan(const DecisionRequest& request, const PromptTools& tools,
                                       const std::vector<std::string>& codes, size_t most_listed, int64_t max_tokens);

}  // namespace xs::mobius

#pragma once

// Mobius-1-Flash: the text decisions of vllm-sr/mobius-1-flash (mobius_network.py and mobius_request.py).
// The state is read once. Each question starts from that state, with its own bidirectional stretch of tokens.

#include "models/decision.h"

namespace xs::mobius {

bool is_checkpoint(const std::filesystem::path& dir, const nlohmann::json& config);
std::unique_ptr<DecisionModel> load(const std::filesystem::path& dir, const nlohmann::json& config);

}  // namespace xs::mobius

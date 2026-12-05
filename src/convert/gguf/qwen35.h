#pragma once

// The Qwen3.5 decoder as llama.cpp's converter writes it (Qwen3_5TextModel, Qwen3_5MoeTextModel), shared by the GGUF
// architectures whose files hold one: qwen35 and qwen35moe, and clef, which writes qwen35's keys under clef.* and adds
// a decision head; and the vision tower's file, which qwen35, qwen35moe and qwen4exp share.

#include <cstdint>
#include <set>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "convert/gguf/layout.h"

namespace xs::gguf_import {

// The MLP of every decoder layer, and of an MTP layer: one gated MLP (feed_forward_length; ffn_gate, ffn_up, ffn_down),
// or a mixture of experts beside a gated shared expert (expert_count, expert_used_count, expert_feed_forward_length,
// expert_shared_feed_forward_length; the router ffn_gate_inp, the banks ffn_gate_exps, ffn_up_exps and ffn_down_exps,
// the shared expert's ffn_*_shexp). The architecture names which; a file never holds both.
enum class Qwen35Mlp : uint8_t { Dense, Experts };

struct Qwen35Decoder {
    // config.json: Qwen3_5ForCausalLM (model_type qwen3_5_text), or with experts Qwen3_5MoeForCausalLM
    // (qwen3_5_moe_text).
    nlohmann::ordered_json config;
    Layout layout;                                 // the decoder's tensors, and an MTP head's
    std::vector<const gguf::TensorInfo*> tensors;  // the file's, and the head's block of an MTP file
    std::vector<const gguf::TensorInfo*> copies;   // an MTP file's copies of the model's tensors (ImportPlan::copies)
};

// The vision tower of the Qwen3.5 family and Qwen4 (Qwen3-VL's without deepstack layers) from llama.cpp's file of it
// (mmproj: general.architecture clip, projector type qwen3vl_merger): the tower's tensors under the checkpoint's names
// (model.visual.*; the patch embedding a kernel a frame, patch_embed.proj.frames.<t>.weight), its vision_config of
// `model_type` and the release's preprocessor_config.json of `processor_class`, which the file does not hold.
struct Qwen3VisionTower {
    nlohmann::ordered_json config;        // vision_config
    nlohmann::ordered_json preprocessor;  // preprocessor_config.json
};
// Adds the tower of `projector` to `plan`, refusing by name, as "<arch>: --mmproj: ...", a file that is not such a
// tower, another model's (projecting to other than `hidden`) and settings the tower here does not read.
Qwen3VisionTower add_qwen3_vision_tower(ImportPlan& plan, const gguf::File& projector, std::string_view arch,
                                        int64_t hidden, std::string_view model_type, std::string_view processor_class);

// The decoder of `f`, its metadata under "<arch>." and its layers' MLP of kind `mlp`, with its MTP head from `mtp` (a
// file of its own) when one is given. Refuses by name, as "<arch>: ...", a key of the namespace that neither the
// decoder nor `keys` (the architecture's own, without the namespace) names, and what the decoder does not implement.
// An MTP head needs "nextn_predict_layers" among `keys`.
Qwen35Decoder read_qwen35_decoder(const gguf::File& f, std::string_view arch, Qwen35Mlp mlp,
                                  const std::set<std::string_view>& keys, const gguf::File* mtp = nullptr);

}  // namespace xs::gguf_import

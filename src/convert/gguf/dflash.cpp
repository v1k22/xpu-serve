// GGUF architecture "dflash": standalone DFlash and DFlash 2 block drafters (e.g.
// dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf, dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf) imported as
// ImportPlan::Kind::Drafter packs for models/drafters/dflash.h (--drafter / -hfd).
//
// What llama.cpp's converter wrote (conversion/muse_glimmer.py, src/models/dflash.cpp, dflash2.cpp):
// - dflash.target_layers stores 1-based target layer input indices (t_layer_inp[il] = output of layer il - 1),
//   whereas HF DFlash/DFlash2 config.json stores 0-based target_layer_ids -> subtract 1 on import.
// - Q/K projections stay in NEOX (rotate_half) layout (no permutation).
// - DFlash 2 dynamic conv base_kernel [2, taps, hidden] (ggml dims [hidden, taps, 2]) and kernel_projection
//   [2*taps*groups, hidden], plus selector codebooks [vocab, rank] and hidden projection [rank, hidden], match HF
//   byte-for-byte.

#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "convert/gguf/architecture.h"
#include "convert/gguf/layout.h"
#include "util/error.h"

namespace xs::gguf_import {
namespace {

constexpr std::string_view kArch = "dflash";

const std::set<std::string_view> kKnownKeys = {
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.causal",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.dimension_sections",
    "block_size",
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
    "target_layers",
};

std::string key(std::string_view rest) { return str_cat(kArch, ".", rest); }

class DFlashDrafter final : public Architecture {
public:
    std::string_view name() const override { return kArch; }

    ImportPlan plan(const gguf::File& f) const override {
        if (f.find_tensor("markov_w1.weight") != nullptr || f.find(key("dspark.markov_rank")) != nullptr ||
            f.find(key("has_markov_context")) != nullptr) {
            fail(kArch, ": this file is an Inkling 2 DSpark drafter; import it alongside the Inkling 2 model with --mtp");
        }
        refuse_unknown_keys(f, kArch, kKnownKeys);

        const int64_t layers = positive(f, kArch, key("block_count"));
        const int64_t hidden = positive(f, kArch, key("embedding_length"));
        const int64_t ffn = positive(f, kArch, key("feed_forward_length"));
        const int64_t heads = positive(f, kArch, key("attention.head_count"));
        const int64_t kv_heads = positive(f, kArch, key("attention.head_count_kv"));
        const int64_t head_dim = positive(f, kArch, key("attention.key_length"));
        if (const gguf::Value* v = f.find(key("attention.value_length")); v != nullptr && v->as_int() != head_dim) {
            fail(kArch, ": ", key("attention.value_length"), " ", v->as_int(), " differs from ",
                 key("attention.key_length"), " ", head_dim);
        }
        if (const gguf::Value* r = f.find(key("rope.dimension_count")); r != nullptr && r->as_int() != head_dim) {
            fail(kArch, ": ", key("rope.dimension_count"), " ", r->as_int(), " differs from head_dim ", head_dim);
        }

        const bool is_dflash2 = f.find_tensor("selector_hidden.weight") != nullptr;
        int64_t vocab = 0;
        if (const gguf::Value* v = f.find(key("vocab_size"))) {
            vocab = v->as_int();
        } else if (const gguf::TensorInfo* pred = f.find_tensor("selector_predecessor.weight")) {
            vocab = pred->rows();
        } else if (const gguf::Value* toks = f.find("tokenizer.ggml.tokens")) {
            vocab = static_cast<int64_t>(toks->size());
        }
        XS_CHECK(vocab > 0, kArch, ": cannot determine vocab_size from metadata or tensors");

        const int64_t block_size = positive(f, kArch, key("block_size"));
        const gguf::Value* mask_val = f.find("tokenizer.ggml.mask_token_id");
        if (mask_val == nullptr) fail(kArch, ": missing tokenizer.ggml.mask_token_id");
        const int64_t mask_token_id = mask_val->as_int();

        const std::vector<int64_t> raw_targets = f.get(key("target_layers")).ints();
        XS_CHECK(!raw_targets.empty(), kArch, ": dflash.target_layers is empty");
        nlohmann::ordered_json target_layer_ids = nlohmann::ordered_json::array();
        for (const int64_t id : raw_targets) {
            // llama.cpp stores 1-based layer-input indices (t_layer_inp[il] = output of layer il - 1).
            XS_CHECK(id >= 1, kArch, ": dflash.target_layers entry ", id, " must be >= 1");
            target_layer_ids.push_back(id - 1);
        }
        const int64_t taps = static_cast<int64_t>(raw_targets.size());

        int64_t conv_kernel = 0, conv_group = 0, selector_rank = 0, selector_top_k = 0;
        if (is_dflash2) {
            conv_kernel = positive(f, kArch, key("conv_kernel_size"));
            conv_group = positive(f, kArch, key("conv_group_size"));
            selector_rank = positive(f, kArch, key("selector_rank"));
            selector_top_k = positive(f, kArch, key("selector_top_k"));
            XS_CHECK(hidden % conv_group == 0, kArch, ": hidden ", hidden, " not divisible by conv_group_size ",
                     conv_group);
        }

        nlohmann::ordered_json cfg;
        cfg["architectures"] = {is_dflash2 ? "DFlash2DraftModel" : "DFlashDraftModel"};
        cfg["model_type"] = "qwen3";
        cfg["hidden_size"] = hidden;
        cfg["intermediate_size"] = ffn;
        cfg["num_hidden_layers"] = layers;
        cfg["num_attention_heads"] = heads;
        cfg["num_key_value_heads"] = kv_heads;
        cfg["head_dim"] = head_dim;
        cfg["vocab_size"] = vocab;
        cfg["max_position_embeddings"] = positive(f, kArch, key("context_length"));
        cfg["rms_norm_eps"] = config_number(f.get(key("attention.layer_norm_rms_epsilon")));
        cfg["rope_parameters"] = {{"rope_theta", config_number(f.get(key("rope.freq_base")))},
                                  {"rope_type", "default"}};
        cfg["hidden_act"] = "silu";
        cfg["attention_bias"] = false;
        if (const gguf::Value* causal = f.find(key("attention.causal"))) {
            cfg["is_causal"] = causal->as_bool();
        }
        if (const gguf::Value* sw = f.find(key("attention.sliding_window")); sw != nullptr && sw->as_int() > 0) {
            cfg["sliding_window"] = sw->as_int();
            nlohmann::ordered_json ltypes = nlohmann::ordered_json::array();
            if (const gguf::Value* pat = f.find(key("attention.sliding_window_pattern"))) {
                const std::vector<bool> bs = pat->bools();
                XS_CHECK(static_cast<int64_t>(bs.size()) == layers, kArch,
                         ": attention.sliding_window_pattern length ", bs.size(), " != ", layers);
                for (const bool s : bs) ltypes.push_back(s ? "sliding_attention" : "full_attention");
            } else {
                for (int64_t i = 0; i < layers; ++i) ltypes.push_back("sliding_attention");
            }
            cfg["layer_types"] = std::move(ltypes);
        }

        nlohmann::ordered_json dcfg;
        dcfg["block_size"] = block_size;
        dcfg["mask_token_id"] = mask_token_id;
        dcfg["target_layer_ids"] = std::move(target_layer_ids);
        if (is_dflash2) {
            dcfg["conv_kernel_size"] = conv_kernel;
            dcfg["conv_group_size"] = conv_group;
            dcfg["selector_rank"] = selector_rank;
            dcfg["selector_top_k"] = selector_top_k;
        }
        cfg["dflash_config"] = std::move(dcfg);

        // Build tensor layout mapping GGUF names -> HF DFlash/DFlash2 names.
        const int64_t q = heads * head_dim;
        const int64_t kv = kv_heads * head_dim;
        Layout l;
        l.top["fc.weight"] = one({hidden, taps * hidden}, "fc.weight");
        l.top["enc.output_norm.weight"] = one({hidden}, "hidden_norm.weight");
        l.top["output_norm.weight"] = one({hidden}, "norm.weight");
        if (is_dflash2) {
            l.top["selector_hidden.weight"] = one({selector_rank, hidden}, "candidate_selector.hidden_projection.weight");
            l.top["selector_predecessor.weight"] = one({vocab, selector_rank}, "candidate_selector.predecessor_codebook");
            l.top["selector_successor.weight"] = one({vocab, selector_rank}, "candidate_selector.successor_codebook");
        }
        l.blocks.resize(static_cast<size_t>(layers));
        l.block_kind = [is_dflash2](int64_t) -> std::string { return is_dflash2 ? "dflash2 block" : "dflash block"; };
        for (int64_t i = 0; i < layers; ++i) {
            const std::string L = "layers." + std::to_string(i) + ".";
            const std::string A = L + "self_attn.";
            const std::string M = L + "mlp.";
            Entries& e = l.blocks[static_cast<size_t>(i)];
            e["attn_norm.weight"] = one({hidden}, L + "input_layernorm.weight");
            e["ffn_norm.weight"] = one({hidden}, L + "post_attention_layernorm.weight");
            e["attn_q.weight"] = one({q, hidden}, A + "q_proj.weight");
            e["attn_k.weight"] = one({kv, hidden}, A + "k_proj.weight");
            e["attn_v.weight"] = one({kv, hidden}, A + "v_proj.weight");
            e["attn_output.weight"] = one({hidden, q}, A + "o_proj.weight");
            e["attn_q_norm.weight"] = one({head_dim}, A + "q_norm.weight");
            e["attn_k_norm.weight"] = one({head_dim}, A + "k_norm.weight");
            e["ffn_gate.weight"] = one({ffn, hidden}, M + "gate_proj.weight");
            e["ffn_up.weight"] = one({ffn, hidden}, M + "up_proj.weight");
            e["ffn_down.weight"] = one({hidden, ffn}, M + "down_proj.weight");
            if (is_dflash2) {
                const int64_t groups = hidden / conv_group;
                const int64_t proj_rows = 2 * conv_kernel * groups;
                e["attn_conv_base"] = one({2, conv_kernel, hidden}, L + "attention_conv.base_kernel");
                e["attn_conv_proj.weight"] = one({proj_rows, hidden}, L + "attention_conv.kernel_projection.weight");
                e["ffn_conv_base"] = one({2, conv_kernel, hidden}, L + "mlp_conv.base_kernel");
                e["ffn_conv_proj.weight"] = one({proj_rows, hidden}, L + "mlp_conv.kernel_projection.weight");
            }
        }

        ImportPlan p;
        p.kind = ImportPlan::Kind::Drafter;
        p.config = std::move(cfg);
        map_tensors(f, kArch, l, p);
        return p;
    }
};

}  // namespace

const Architecture& dflash_gguf() {
    static const DFlashDrafter a;
    return a;
}

}  // namespace xs::gguf_import

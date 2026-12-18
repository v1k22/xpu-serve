#pragma once

// Qwen3.5 (Hugging Face model_type "qwen3_5" / "qwen3_5_text"). Reference: transformers models/qwen3_5/
// modeling_qwen3_5.py (Qwen3_5TextModel, Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet, Qwen3_5Attention). Also SenseNova
// Loop ("sensenova_loop", the checkpoint's modeling_sensenova_loop.py): the same decoder with a block of layers run
// several times (loop_settings) and manifold-constrained hyper-connections inside it (mhc). And Qwen4 ("qwen4_moe",
// transformers models/qwen4_moe/modeling_qwen4_moe.py; docs/decisions/0045): the MoE decoder inside gated residual
// streams in every layer, an n-gram embedding added before one layer, a sigmoid gate on linear attention's output
// norm, no final norm; its MTP head (llama.cpp's qwen4exp graph_mtp) reads the last layer's streams.
//
// A hybrid decoder: most layers are Gated DeltaNet linear attention (a causal depthwise conv over q, k, v, then the
// gated delta rule with a fixed-size state per sequence), every `full_attention_interval`-th layer is gated full
// attention (sigmoid output gate, q/k norms, partial rotary). Norms are zero-centered (x * (1 + w)). Served: the text
// decoder, dense ("qwen3_5") or mixture of experts in every layer ("qwen3_5_moe": softmax router, top-k renormalized,
// expert banks whose gate and up projections come fused, as Hugging Face stores them, or apart, as a GGUF import keeps
// them, a sigmoid-gated shared expert), and its MTP head (mtp.*) as the drafter for speculative decoding. Images
// through the vision tower (Qwen3-VL's without deepstack rows, models/qwen3_vision/; Qwen3_5ForConditionalGeneration):
// an image's rows replace its tokens' embeddings and the full-attention layers read positions on three axes.

#include <filesystem>
#include <memory>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/model.h"

namespace xs::qwen3_5 {

enum class LayerKind { Linear, Full };

// How a checkpoint orders linear attention's value heads, r = value heads / key heads of them per key head, in every
// tensor indexed by value head (in_proj_qkv's value rows, in_proj_z, in_proj_a, in_proj_b, A_log, dt_bias, the conv's
// value channels, out_proj's columns). Grouped (Hugging Face): head k * r + s is the s-th of key head k's. Tiled (GGUF
// files, which llama.cpp's converter writes so): head s * key heads + k is. config.json linear_value_head_order names
// it ("grouped" when absent).
enum class ValueHeadOrder : uint8_t { Grouped, Tiled };

// Manifold-constrained hyper-connections (SenseNova Loop's MHCRouter): layers [start, end) carry `streams` residual
// streams of hidden_size each. Each of a layer's two branches (attention, MLP) reads a weighted sum of the streams and
// writes its output back into every stream, through a router of its own (mhc_attn, mhc_ffn): from the RMS-normed
// streams, read weights sigmoid(.), write weights 2 sigmoid(.) and a stream mix made doubly stochastic by `iterations`
// of Sinkhorn. The first layer copies the hidden state into every stream, the last averages them.
struct Mhc {
    int64_t start = 0;
    int64_t end = 0;
    int64_t streams = 0;  // 0: no hyper-connections
    int iterations = 0;
    float pre_scale = 1.0f;  // multiplies what a branch reads
};

// Qwen4's gated residual (Qwen4MoeTextGatedResidual) around every layer's two branches: `streams` residual streams of
// hidden_size. From the streams RMS-normed one by one (a weight per stream), a branch reads their mean weighted by
// sigmoid(up(silu(down(normed) / streams))) (down to `rank`), and writes its output into stream s times
// 2 sigmoid(inject(normed)_s / streams). The embedding enters as `streams` copies; a last mix without the write
// (hyper_connection_mixer) gives the hidden state.
struct GatedResidual {
    int64_t streams = 0;  // 0: none
    int64_t rank = 0;
};

// Qwen4's n-gram embedding (Qwen4MoeTextNGramEmbedding, Qwen4MoeTextPLELayer), added to the streams before layer
// `layer`. Each token's bigram ... `size`-gram over the tokens before it (an `eos` token ends a segment; before a
// segment's start the history reads as `eos`) is hashed per head (heads_per_ngram heads an n-gram order) to a row of
// one table, read on the host (Model::prepare_step_inputs); the graph projects the rows to a value and a key per
// stream, gates the value per stream and adds a dilated causal depthwise convolution of it.
struct Ngram {
    int64_t layer = -1;  // the decoder layer it is added before; -1: none
    int64_t size = 0;    // the largest n-gram (3: bigrams and trigrams)
    int64_t heads_per_ngram = 0;
    int64_t embed_dim = 0;    // the heads' rows side by side
    int64_t conv_kernel = 0;  // taps of the convolution, `size` apart
    int64_t vocab_base = 0;   // each head's table is the next prime above the previous head's, from here
    int64_t divisible_by = 0;
    int64_t shards = 0;  // the table's tensors in the checkpoint (split_ngram_parts)
    uint64_t seed = 1234;
    int32_t eos = 0;
    int64_t heads() const { return (size - 1) * heads_per_ngram; }
};

// Qwen Sparse Attention's indexer (Qwen4MoeTextQSAIndexer): with `heads` > 0 a full-attention layer's query attends to
// the `budget` tokens of the complete groups of `group` tokens its indexer scores highest, and to its own unfinished
// group. Up to `budget` tokens back nothing is dropped.
struct Qsa {
    int64_t heads = 0;  // 0: plain causal attention
    int64_t head_dim = 0;
    int64_t budget = 0;
    int64_t group = 0;
};

// LoopRes recurrent-depth routing (arXiv:2611.31094, e.g. Sabi-Noema-1.5 on Qwen3.8-27B): runs layers
// [loop_start, loop_end) `num_loops` times with A_FULL per-pass KV/recurrent state slots and learned multi-head
// residual routing over a bank of completed super-block (4-layer) states + prelude anchor.
struct LoopRes {
    int64_t num_loops = 0;           // R >= 2 enables LoopRes
    int64_t max_loops = 0;           // >= num_loops (sizes k_loop, w_pseudo, rel_bias)
    int64_t loop_start = 0;          // start physical layer of recurrent core
    int64_t loop_end = 0;            // end physical layer of recurrent core (multiple of 4 past loop_start)
    int64_t window = 0;              // previous completed loops attended (0: all)
    int64_t query_rank = 0;          // low-rank token query rank (0: pseudo-query only)
    int64_t num_heads = 1;           // router heads (divides hidden_size)
    bool include_prelude = true;     // include prelude anchor h_pre at bank slot 0
    bool exit_attn = true;           // apply exit router site after final loop before coda
    bool granularity_loop = false;   // false: "superblock" (every 4 layers), true: "loop" (once per loop)
    bool enabled() const { return num_loops >= 2 && loop_end > loop_start; }
    int64_t num_superblocks() const { return (loop_end - loop_start) / 4; }
    int64_t num_sites() const { return num_superblocks() + (exit_attn ? 1 : 0); }
    int64_t num_pass_slots() const { return std::max<int64_t>(1, max_loops - 1); }
    int64_t num_key_ids() const { return 1 + max_loops * num_superblocks(); }
};

// The gate of linear attention's output norm: SiLU (Qwen3.5) or a sigmoid (Qwen4's output_gate_type).
enum class LinearGate : uint8_t { Silu, Sigmoid };

struct Config {
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;  // dense MLP (0 for MoE)
    // Mixture of experts (num_experts > 0).
    int64_t num_experts = 0;
    int64_t experts_per_token = 0;
    int64_t moe_intermediate_size = 0;
    int64_t shared_expert_intermediate_size = 0;  // 0: no shared expert
    bool norm_topk_prob = true;
    int64_t num_layers = 0;
    double rms_norm_eps = 1e-6;
    int64_t max_position = 0;
    std::vector<LayerKind> layer_kinds;
    // Full attention.
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    bool attn_output_gate = true;
    double rope_theta = 10000.0;
    int64_t rotary_dim = 0;  // head_dim * partial_rotary_factor
    // Multimodal RoPE (rope_parameters' mrope_section, interleaved): the position axis (0 time, 1 height, 2 width) each
    // rotated frequency reads when the model feeds positions on three axes (images). Empty: none in the config.
    std::vector<int32_t> mrope_axes;
    // Gated DeltaNet.
    int64_t linear_key_heads = 0;
    int64_t linear_value_heads = 0;
    int64_t linear_key_dim = 0;
    int64_t linear_value_dim = 0;
    int64_t conv_kernel = 0;
    ValueHeadOrder value_head_order = ValueHeadOrder::Grouped;
    int64_t mtp_layers = 0;  // decoder layers of the MTP head (mtp.layers.<i>); 0: no head
    // The layers in the order they run (loop_settings: [0, start) once, [start, end) eval_count times, the rest
    // once); every run of a layer has state of its own and the layer's weights. Empty: each layer once, in order.
    std::vector<int64_t> plan;
    Mhc mhc;
    LoopRes loopres;
    // Qwen4.
    GatedResidual residual;
    Ngram ngram;
    Qsa qsa;
    LinearGate linear_gate = LinearGate::Silu;
    bool final_norm = true;  // false: the hidden state goes to the head as the last mix leaves it
    bool looped() const { return loopres.enabled() || (!plan.empty() && static_cast<int64_t>(plan.size()) != num_layers); }
    bool qwen4() const { return residual.streams > 0; }
};

// Parses config.json (the text_config object of a multimodal config, or the root of a text-only one).
Config parse_config(const nlohmann::json& config_json);

// Parses a LoopRes config object (either `config.json`'s `loopres` block from a GGUF import or
// `loopres_adapter/adapter_config.json` from an original checkpoint) into `cfg.loopres`.
void parse_loopres(const nlohmann::json& j, Config& cfg, const std::string& where);

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options);

}  // namespace xs::qwen3_5

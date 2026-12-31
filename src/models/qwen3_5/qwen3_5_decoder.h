#pragma once

// The Qwen3.5 text decoder as graph builders over one checkpoint's weights: what the language model makes its
// programs from, and what models built on this decoder (decision models) make theirs from.

#include <span>
#include <string>
#include <vector>

#include "models/common/blocks.h"
#include "models/qwen3_5/qwen3_5.h"

namespace xs::qwen3_5 {

class Decoder {
public:
    // Causal: a language model fed in steps. WholeStep: bidirectional within a single step, with no cache.
    // Prefix: bidirectional within each step, also seeing all earlier steps (a question after a shared state).
    enum class Attention : uint8_t { Causal, WholeStep, Prefix };

    // The decoder's weights sit under "model.language_model." (multimodal checkpoints), "model." (text-only ones) or
    // "language_model." (a bare Qwen3_5Model). `three_axes`: positions on three axes (time, height, width) through the
    // config's multimodal RoPE (Config::mrope_axes), as a model that reads images feeds them.
    Decoder(const Config& cfg, const WeightStore& weights, bool three_axes = false);

    const Config& config() const { return cfg_; }
    const std::string& prefix() const { return prefix_; }

    struct Inputs {
        graph::Value ids;  // "token_ids" [kT] i32
        graph::Value pos;  // "positions" [kT] i32, or [kT, 3] with three axes
        // "ngram_rows" [kT, Config::ngram.embed_dim] f32: each token's rows of Qwen4's n-gram table, read on the host
        // (ngram_rows()); invalid without an n-gram embedding.
        graph::Value ngram_rows;
        // "row_positions" [kT, 1, 3] f32: the positions on three axes as values, which sparse attention keeps beside
        // the indexer's keys (keeps_row_positions()); invalid otherwise.
        graph::Value row_positions;
    };
    // `ngram_rows` false: no n-gram rows input, for a program that does not read the n-gram embedding (the MTP head).
    Inputs inputs(graph::Graph& g, bool ngram_rows = true) const;
    // Fills those inputs for `tokens` at positions start_pos, start_pos + 1, ... (on every axis).
    void token_inputs(std::span<const int32_t> tokens, int64_t start_pos, TensorMap& inputs) const;
    // The same at each token's position on three axes (a decoder built with three_axes).
    void token_inputs(std::span<const int32_t> tokens, std::span<const RotaryPosition> positions,
                      TensorMap& inputs) const;

    // Whether a step's inputs hold row_positions: positions on three axes with sparse attention, whose group keys
    // rotate at the positions of their first rows (transformers keeps each group's first cos and sin).
    bool keeps_row_positions() const;

    // The full-attention layers' rotary frequencies, and with three axes the axis each one reads.
    struct Rope {
        graph::Value freq;
        graph::Value axes;  // invalid without three axes
        graph::Value rows;  // Inputs::row_positions, for sparse attention's group keys; invalid without them
    };
    Rope rope(graph::Graph& g) const;

    // The embedded tokens through the decoder's layers in the order they run (Config::plan): the state after each
    // run (before the final norm; inside the hyper-connections, their streams [T, streams, hidden]). A layer's first
    // run keeps its state slots under "layers.<i>", a later one under "layers.<i>.pass<n>". With Qwen4's gated
    // residual every layer's state is its streams [T, streams, hidden], which final_norm() mixes into the hidden
    // state.
    std::vector<graph::Value> layers(graph::Graph& g, const Inputs& in, Attention attention = Attention::Causal) const;
    // The same from rows `h` [kT, hidden] in place of the embedded tokens (an image's rows among them).
    std::vector<graph::Value> layers(graph::Graph& g, const Inputs& in, graph::Value h,
                                     Attention attention = Attention::Causal) const;
    // The tokens' rows of the embedding table.
    graph::Value embed(graph::Graph& g, const Inputs& in) const { return g.gather(embedding(g), in.ids); }
    // One decoder layer from the weights under `L` (".../layers.<i>."); `label` names its state slots.
    graph::Value layer(graph::Graph& g, const std::string& L, const std::string& label, LayerKind kind, graph::Value h,
                       graph::Value pos, const Rope& rope, Attention attention = Attention::Causal) const;
    // The norm after the last layer; in Qwen4 the streams' final mix in its place (hyper_connection_mixer).
    graph::Value final_norm(graph::Graph& g, graph::Value h) const;

    // Qwen4 (qwen4_layers.cpp). One decoder layer inside the gated residual's streams r [T, streams, hidden]: its
    // attention branch and its MLP branch, each read from the streams and written back into them.
    graph::Value residual_layer(graph::Graph& g, const std::string& L, const std::string& label, LayerKind kind,
                                graph::Value r, graph::Value pos, const Rope& rope,
                                Attention attention = Attention::Causal) const;
    // The streams r [T, streams, hidden] mixed into one row [T, hidden] by the gated residual's read under `P`
    // (".../hyper_connection_mixer."), without a write: what the output layer reads.
    graph::Value residual_mix(graph::Graph& g, const std::string& P, graph::Value r) const;
    // Qwen4's MTP head before its final mix (llama.cpp's qwen4exp graph_mtp): the target's last-layer streams
    // `hidden` [T, streams * hidden] RMS-normed as one row (mtp.pre_fc_norm_hidden) and the next token's `embedded`
    // row [T, hidden] normed (mtp.pre_fc_norm_embedding), fc_embedding(e) + fc_hidden(h_s) for each stream s (or one
    // projection of [e; h_s], mtp.fc: a GGUF import's eh_proj), then the layer mtp.layers.0 inside those streams,
    // with state slots of its own. Returns its streams [T, streams, hidden]: what a chained draft reads as its hidden,
    // and what mtp.hyper_connection_mixer mixes for the output layer.
    graph::Value mtp_streams(graph::Graph& g, graph::Value embedded, graph::Value hidden, graph::Value pos,
                             const Rope& rope) const;

    // Qwen3_5RMSNorm is zero-centered: x * rsqrt(mean(x^2) + eps) * (1 + w).
    graph::Value norm(graph::Graph& g, graph::Value x, const std::string& name) const;
    graph::Value weight(graph::Graph& g, const std::string& name) const { return g.weight(weights_, name); }
    graph::Value embedding(graph::Graph& g) const { return weight(g, prefix_ + "embed_tokens.weight"); }
    // The output layer: lm_head.weight, or the embedding table of a checkpoint that ties them.
    std::string lm_head_name() const;
    graph::Value lm_head(graph::Graph& g) const { return weight(g, lm_head_name()); }

private:
    float eps() const { return static_cast<float>(cfg_.rms_norm_eps); }
    blocks::Linear proj(graph::Graph& g, const std::string& name) const;
    // A layer's two branches, on their normed inputs: attention of its kind, and the MLP (dense or experts).
    graph::Value mixer(graph::Graph& g, const std::string& L, const std::string& label, LayerKind kind, graph::Value x,
                       graph::Value pos, const Rope& rope, Attention attention) const;
    graph::Value mlp(graph::Graph& g, const std::string& L, graph::Value y) const;
    // Layer `physical` of the hyper-connections (Config::mhc): h is the hidden state [T, hidden] at their first
    // layer, else their streams [T, streams, hidden]; the result is the streams, or their mean after the last layer.
    graph::Value mhc_layer(graph::Graph& g, const std::string& L, const std::string& label, int64_t physical,
                           graph::Value h, graph::Value pos, const Rope& rope, Attention attention) const;
    template <typename Branch>
    graph::Value mhc_branch(graph::Graph& g, const std::string& router, graph::Value r, Branch branch) const;
    graph::Value moe(graph::Graph& g, const std::string& L, graph::Value y) const;
    graph::Value linear_attention(graph::Graph& g, const std::string& layer, const std::string& label,
                                  graph::Value x) const;
    graph::Value full_attention(graph::Graph& g, const std::string& layer, const std::string& label, graph::Value x,
                                graph::Value pos, const Rope& rope, Attention attention) const;

    // LoopRes recurrent-depth layers (Config::loopres): prelude [0, loop_start), pass 1 over [loop_start, loop_end),
    // routed passes 2..R with A_FULL per-pass state slots, optional exit router, and coda [loop_end, num_layers).
    std::vector<graph::Value> loopres_layers(graph::Graph& g, const Inputs& in, graph::Value h, const Rope& rope,
                                             Attention attention) const;
    graph::Value loopres_route(graph::Graph& g, const std::vector<graph::Value>& bank_v,
                               const std::vector<graph::Value>& bank_kn, int64_t pass_idx, int64_t site_idx,
                               const std::string& scope_label) const;

    // Qwen4 (qwen4_layers.cpp). Every layer inside the gated residual's streams, the n-gram embedding added before its
    // layer.
    std::vector<graph::Value> residual_layers(graph::Graph& g, const Inputs& in, graph::Value h, const Rope& rope,
                                              Attention attention) const;
    // Streams r [T, streams, hidden] RMS-normed one by one, times 1 + the weight's row of each.
    graph::Value norm_streams(graph::Graph& g, graph::Value r, const std::string& name) const;
    // What a branch reads from the streams under the gated residual `P` (".../attn_hyper_connection."): the normed
    // streams, flattened [T, streams * hidden], and their weighted mean [T, hidden].
    struct ResidualRead {
        graph::Value normed, flat, x;
    };
    ResidualRead residual_read(graph::Graph& g, const std::string& P, graph::Value r) const;
    // The streams after a branch: r + 2 sigmoid(inject(normed) / streams) (outer) branch(read).
    template <typename Branch>
    graph::Value residual_branch(graph::Graph& g, const std::string& P, graph::Value r, Branch branch) const;
    // Qwen Sparse Attention (Qwen4MoeTextQSAIndexer, Qwen4MoeTextAttention) of the layer's rotated queries over its
    // keys and values: the indexer's queries and its raw keys (kept in a KV slot of their own, two halves of a key a
    // row), then Graph::sparse_attention.
    graph::Value sparse_attend(graph::Graph& g, const std::string& L, const std::string& label, graph::Value x,
                               graph::Value pos, const Rope& rope, graph::Value q, graph::Value k,
                               graph::Value v) const;
    // The n-gram embedding's addition to the streams r (Qwen4MoeTextPLELayer) from the tokens' table rows.
    graph::Value ngram(graph::Graph& g, const std::string& L, const std::string& label, graph::Value r,
                       graph::Value rows) const;

    const Config& cfg_;
    const WeightStore& weights_;
    std::string prefix_;
    bool three_axes_;
};

}  // namespace xs::qwen3_5

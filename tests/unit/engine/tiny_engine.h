#pragma once

// A tiny model with every kind of state (conv, gated delta, KV) for the engine's tests, with a drafter of its own
// (a chain or a block drafter) and a batch graph, and an engine over it on cpu-ref.

#include <doctest/doctest.h>

#include <cmath>
#include <memory>
#include <numeric>

#include "../backend/backend_test_util.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "engine/engine.h"
#include "engine/spec/block_drafter.h"
#include "models/common/blocks.h"
#include "util/error.h"

namespace xs::test {

using graph::Graph;
using graph::kT;
using graph::Value;

using graph::Graph;
using graph::kT;
using graph::Value;

// The next token is mostly f(t) = (5 t + 3) mod V: lm_head's row f(t) is t's embedding. A conv + gated delta layer
// and an attention layer perturb the hidden state enough to change it sometimes. The drafter predicts f of its token
// (but f + 1 after every third token) from the embedding, perturbed a little by the target's hidden and by attention
// over its own KV.
class TinySpecModel final : public Model, public Speculation, public ChainDrafting, public BlockDrafting {
public:
    static constexpr int64_t kVocab = 16, kHidden = 24, kHeads = 2, kDim = 8, kKernel = 4;
    static constexpr float kMix = 4.0f;        // how much the target's layers move the hidden state
    static constexpr float kDraftMix = 0.15f;  // how much the drafter's
    static constexpr int64_t kBlockDrafts = 4;   // of the block drafter, after the pending token
    static constexpr int64_t kWindow = 4;        // of the target's attention, `sliding`

    // `argmax`: the target programs also output each row's argmax (what greedy decoding reads instead of the logits).
    // `block`: the drafter proposes a block a run instead of a token (BlockDrafting): the target's prefill and verify
    // programs append a context row per token to its KV slot, and its program attends over them and its own block.
    // It is handed its guesses, right except after every third token, and gives them back unless its state is off.
    // `batch`: a batch graph too (Model::batch_graph), and a verify graph that allows segments.
    // `sliding`: the target is its attention layer alone, over a sliding window of kWindow tokens (no conv or
    // recurrent state: a model such as Gemma 4).
    // `candidates`: the target programs' rows give that many candidates each (blocks::head_outputs), "argmax" too.
    explicit TinySpecModel(bool argmax = false, bool block = false, bool batch = false, bool sliding = false,
                           int64_t candidates = 0, int64_t sequences = 1, int64_t draft_ring = 32)
        : argmax_(argmax),
          block_(block),
          batch_(batch),
          sliding_(sliding),
          candidates_(candidates),
          sequences_(sequences),
          ring_(draft_ring) {
        test::TensorRng rng(7);
        const HostTensor embed = rng.uniform(DType::F32, {kVocab, kHidden});
        HostTensor head(DType::F32, {kVocab, kHidden}), draft_head(DType::F32, {kVocab, kHidden});
        std::fill_n(draft_head.data<float>(), draft_head.numel(), 0.0f);
        for (int64_t t = 0; t < kVocab; ++t) {
            const int64_t next = (5 * t + 3) % kVocab;
            const float* e = embed.data<float>() + t * kHidden;
            std::copy_n(e, kHidden, head.data<float>() + next * kHidden);
            // The drafter is wrong after every third token.
            float* row = draft_head.data<float>() + (t % 3 == 0 ? (next + 1) % kVocab : next) * kHidden;
            for (int64_t c = 0; c < kHidden; ++c) row[c] += e[c];
        }
        weights_.add("embed", embed);
        weights_.add("lm_head", head);
        weights_.add("draft.head", draft_head);
        const int64_t width = 3 * kHeads * kDim;
        const auto add = [&](const std::string& name, Dims shape) {
            weights_.add(name, rng.uniform(DType::F32, shape, 1.0f / std::sqrt(static_cast<float>(shape.back()))));
        };
        add("in", {width, kHidden});
        add("conv", {width, kKernel});
        add("decay", {kHeads, kHidden});
        add("beta", {kHeads, kHidden});
        add("out", {kHidden, kHeads * kDim});
        for (const std::string p : {"attn.", "draft."}) {
            add(p + "q", {kHeads * kDim, kHidden});
            add(p + "k", {kDim, kHidden});
            add(p + "v", {kDim, kHidden});
            add(p + "o", {kHidden, kHeads * kDim});
        }
        add("draft.hidden", {kHidden, kHidden});
        info_.arch = "tiny";
        info_.id = "tiny-spec";
        info_.vocab_size = kVocab;
        info_.hidden_size = kHidden;
        info_.max_position = 4096;
        build_target(step_, false, false);
        if (batch_) {
            batch_graph_.allow_segments();
            build_target(batch_graph_, true, false);
            batch_graph_.validate();
        }
        build_target(prefill_, false, true);
        if (batch_) verify_.allow_segments();  // speculating, the rounds of several requests verify as one step
        build_target(verify_, true, true);
        verify_.validate();
        block_ ? build_block() : build_draft(draft_, false);
        if (batch_ && !block_) {  // the chain drafter's runs over several sequences as one
            draft_batch_.allow_segments();
            build_draft(draft_batch_, true);
            draft_batch_.validate();
        }
    }

    const ModelInfo& info() const override { return info_; }
    const Graph& graph() const override { return step_; }
    const WeightStore& weights() const override { return weights_; }
    const Speculation* speculation() const override { return this; }
    const Graph* batch_graph() const override { return batch_ ? &batch_graph_ : nullptr; }
    void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos, std::span<const float* const>,
                        TensorMap& inputs) const override {
        const auto n = static_cast<int64_t>(tokens.size());
        std::vector<int32_t> pos(static_cast<size_t>(n));
        std::iota(pos.begin(), pos.end(), static_cast<int32_t>(start_pos));
        inputs["token_ids"] = HostTensor::from_vector(DType::I32, {n}, std::vector<int32_t>(tokens.begin(), tokens.end()));
        inputs["positions"] = HostTensor::from_vector(DType::I32, {n}, pos);
    }

    const Graph& prefill_graph() const override { return prefill_; }
    const Graph& verify_graph() const override { return verify_; }
    const Graph& draft_graph() const override { return draft_; }
    const Graph* batch_draft_graph() const override { return batch_ && !block_ ? &draft_batch_ : nullptr; }
    const ChainDrafting* chain() const override { return block_ ? nullptr : this; }
    const BlockDrafting* block() const override { return block_ ? this : nullptr; }
    std::string_view drafter_name() const override { return block_ ? "tiny-block" : "tiny"; }
    int64_t block_drafts() const override { return kBlockDrafts; }
    void prepare_block(int32_t token, int64_t position, TensorMap& inputs) const override {
        std::vector<int32_t> ids{token};
        for (int64_t j = 0; j < kBlockDrafts; ++j) {
            const int32_t t = ids.back();
            ids.push_back(static_cast<int32_t>((5 * t + 3 + (t % 3 == 0 ? 1 : 0)) % kVocab));
        }
        prepare_inputs(ids, position, {}, inputs);
    }
    bool drafter_keeps_state() const override { return true; }
    int64_t draft_ring() const override { return ring_; }
    int64_t draft_sequences() const override { return sequences_; }
    void prepare_draft(std::span<const int32_t> tokens, std::span<const int32_t> hidden_at,
                       std::span<const int32_t> next_at, std::span<const RotaryPosition> positions,
                       std::span<const float* const>, int depth, TensorMap& inputs) const override {
        prepare_inputs(tokens, positions[0][0] + depth, {}, inputs);
        inputs["hidden_at"] = HostTensor::from_vector(DType::I32, {static_cast<int64_t>(hidden_at.size())},
                                                      std::vector<int32_t>(hidden_at.begin(), hidden_at.end()));
        inputs["next_at"] = HostTensor::from_vector(DType::I32, {static_cast<int64_t>(next_at.size())},
                                                    std::vector<int32_t>(next_at.begin(), next_at.end()));
    }

private:
    Value freq(Graph& g) const { return g.constant(test::make_tensor(DType::F32, {kDim / 2}, std::vector<float>{1.0f, 0.1f, 0.01f, 0.001f})); }

    // Attention over its own KV slot (`label`, within a sliding `window` when not 0), added to h at `mix`.
    Value attention(Graph& g, const std::string& p, const std::string& label, Value h, Value pos, float mix,
                    int64_t window = 0) const {
        const Value x = g.rms_norm(h, 1e-6f);
        const auto w = [&](const char* n) { return g.weight(weights_, p + n); };
        const Value q = g.rope(g.reshape(g.matmul(x, w("q")), {kT, kHeads, kDim}), pos, freq(g));
        const Value k = g.rope(g.reshape(g.matmul(x, w("k")), {kT, 1, kDim}), pos, freq(g));
        const auto [k_all, v_all] =
            g.kv_cache(g.add_kv_slot(1, kDim, window, label), k, g.reshape(g.matmul(x, w("v")), {kT, 1, kDim}));
        graph::AttentionAttrs attrs{1.0f / std::sqrt(float{kDim})};
        attrs.sliding_window = window;
        const Value a = g.attention(q, k_all, v_all, attrs);
        return g.add(h, g.scale(g.matmul(g.reshape(a, {kT, kHeads * kDim}), w("o")), mix));
    }

    void build_target(Graph& g, bool all_logits, bool hidden_out) const {
        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        Value h = g.gather(g.weight(weights_, "embed"), ids);
        if (sliding_) {
            finish_target(g, attention(g, "attn.", "attn", h, pos, kMix, kWindow), pos, all_logits, hidden_out);
            return;
        }
        const Value x = g.rms_norm(h, 1e-6f);
        const int64_t kd = kHeads * kDim;
        const Value qkv = g.silu(g.causal_conv(g.add_conv_slot(3 * kd, kKernel, "conv"),
                                                g.matmul(x, g.weight(weights_, "in")), g.weight(weights_, "conv")));
        const auto part = [&](int64_t i) { return g.reshape(g.slice(qkv, 1, i * kd, (i + 1) * kd), {kT, kHeads, kDim}); };
        const Value decay = g.scale(g.sigmoid(g.matmul(x, g.weight(weights_, "decay"))), -1.0f);
        const Value beta = g.sigmoid(g.matmul(x, g.weight(weights_, "beta")));
        const Value o = g.gated_delta(g.add_recurrent_slot(kHeads, kDim, kDim, "delta"), part(0), part(1), part(2),
                                      decay, beta, 1e-6f);
        h = g.add(h, g.scale(g.matmul(g.reshape(o, {kT, kd}), g.weight(weights_, "out")), kMix));
        finish_target(g, attention(g, "attn.", "attn", h, pos, kMix), pos, all_logits, hidden_out);
    }

    // The target's outputs from its last hidden state `h`.
    void finish_target(Graph& g, Value h, Value pos, bool all_logits, bool hidden_out) const {
        const Value hidden = g.rms_norm(h, 1e-6f);
        const Value logits = g.matmul(all_logits ? hidden : g.slice(hidden, 0, -1), g.weight(weights_, "lm_head"));
        if (candidates_ > 0) {
            blocks::head_outputs(g, logits, candidates_);
        } else {
            g.output("logits", logits);
            if (argmax_) g.output("argmax", blocks::argmax_rows(g, logits));
        }
        if (hidden_out && !block_) {
            const Value hidden_at = g.input("hidden_at", DType::I32, {kT});
            g.buffer_scatter("tiny.rows", {sequences_ * ring_, kHidden}, hidden, hidden_at);
        }
        if (hidden_out && block_) {  // the block drafter's context: a key and a value per token, in its own slot
            const auto row = [&](const char* w) {
                return g.reshape(g.matmul(hidden, g.weight(weights_, std::string("draft.") + w)), {kT, 1, kDim});
            };
            g.kv_cache(g.add_kv_slot(1, kDim, 0, "draft"), g.rope(row("k"), pos, freq(g)), row("v"));
        }
    }

    void build_block() {
        Graph& g = draft_;
        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value h = attention(g, "draft.", "draft", g.gather(g.weight(weights_, "embed"), ids), pos, kDraftMix);
        const Value rows = g.rms_norm(g.slice(h, 0, -kBlockDrafts), 1e-6f);
        g.output("drafts", blocks::argmax_rows(g, g.matmul(rows, g.weight(weights_, "embed"))));
    }

    // `every_row`: the outputs of every row (the drafts of several sequences in one run), not the last's.
    void build_draft(Graph& g, bool every_row) {
        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value hidden_at = g.input("hidden_at", DType::I32, {kT});
        const Value next_at = g.input("next_at", DType::I32, {every_row ? kT : 1});
        const Value hidden = g.buffer_gather("tiny.rows", {sequences_ * ring_, kHidden}, hidden_at);
        Value h = g.add(g.gather(g.weight(weights_, "embed"), ids),
                        g.scale(g.matmul(hidden, g.weight(weights_, "draft.hidden")), kDraftMix));
        h = attention(g, "draft.", "draft", h, pos, kDraftMix);
        const Value last = g.rms_norm(every_row ? h : g.slice(h, 0, -1), 1e-6f);
        g.output("logits", g.matmul(last, g.weight(weights_, "draft.head")));
        g.buffer_scatter("tiny.rows", {sequences_ * ring_, kHidden}, last, next_at);
    }

    bool argmax_ = false;
    bool block_ = false;
    bool batch_ = false;
    bool sliding_ = false;
    int64_t candidates_ = 0;
    int64_t sequences_ = 1;
    int64_t ring_ = 32;
    test::MemoryWeights weights_;
    ModelInfo info_;
    Graph step_, batch_graph_, prefill_, verify_, draft_, draft_batch_;
};

// `batch`: the decode steps of the sequences in flight run as one (EngineOptions::batch): speculating, their
// verifies, of up to `verify_rows` rows (EngineOptions::verify_rows).
// `adaptive_k`: each round's drafts chosen by the engine (EngineOptions::adaptive_k), up to spec_k.
// `sliding`: the model's target is attention alone over a sliding window (TinySpecModel), its session keeping only
// that window when `window_kv` (EngineOptions::window_kv; cpu-ref keeps every key, and the engine reuses a prefix as
// if it did not).
// `candidates`: the target's rows give that many candidates each (TinySpecModel), which sampled requests read.
inline std::unique_ptr<Engine> make_engine(int spec_k, int64_t prefill_chunk, bool argmax = false, bool block = false,
                                           int64_t sequences = 1, bool batch = false, int64_t verify_rows = 64,
                                           bool adaptive_k = false, bool sliding = false, bool window_kv = false,
                                           int64_t candidates = 0) {
    static const auto backend = make_cpu_ref_backend();
    const int64_t ring = std::max<int64_t>({prefill_chunk + 1, spec_k + 2, 16}) + 2;
    auto model = std::make_unique<TinySpecModel>(argmax, block, batch, sliding, candidates, sequences, ring);
    std::vector<const Graph*> programs{&model->graph()};
    if (batch && spec_k == 0) programs.push_back(model->batch_graph());
    SessionOptions options;
    options.precision = DType::F32;
    options.max_context = 256;
    options.sequences = sequences;
    options.window_kv = window_kv;
    if (spec_k > 0) {
        programs.insert(programs.end(), {&model->prefill_graph(), &model->verify_graph(), &model->draft_graph()});
        options.rewind_tokens = spec_k + 1;
        if (batch && model->batch_draft_graph() != nullptr) programs.push_back(model->batch_draft_graph());
    }
    const bool batch_draft = spec_k > 0 && batch && model->batch_draft_graph() != nullptr;
    auto session = backend->compile(programs, model->weights(), options);
    EngineOptions engine;
    engine.max_context = options.max_context;
    engine.prefill_chunk = prefill_chunk;
    engine.spec_k = spec_k;
    engine.sequences = sequences;
    engine.batch = batch;
    engine.verify_rows = verify_rows;
    engine.adaptive_k = adaptive_k;
    engine.batch_draft = batch_draft;
    engine.window_kv = window_kv;
    return std::make_unique<Engine>(std::move(model), std::move(session), EncoderSessions{}, engine);
}

// Speculating by prompt lookup (EngineOptions::ngram): the step graph prefills and the batch graph verifies. `batch`:
// the rounds of the sequences in flight verify as one step of up to `verify_rows` rows.
inline std::unique_ptr<Engine> make_lookup_engine(int spec_k, int64_t prefill_chunk, spec::NgramOptions n,
                                                  bool argmax = false, int64_t sequences = 1, bool batch = false,
                                                  int64_t verify_rows = 64, bool adaptive_k = false,
                                                  int64_t candidates = 0) {
    static const auto backend = make_cpu_ref_backend();
    auto model = std::make_unique<TinySpecModel>(argmax, false, /*batch=*/true, false, candidates);
    const std::vector<const Graph*> programs{&model->graph(), model->batch_graph()};
    SessionOptions options;
    options.precision = DType::F32;
    options.max_context = 256;
    options.sequences = sequences;
    options.rewind_tokens = spec_k + 1;
    auto session = backend->compile(programs, model->weights(), options);
    EngineOptions engine;
    engine.max_context = options.max_context;
    engine.prefill_chunk = prefill_chunk;
    engine.spec_k = spec_k;
    engine.ngram = n;
    engine.sequences = sequences;
    engine.batch = batch;
    engine.verify_rows = verify_rows;
    engine.adaptive_k = adaptive_k;
    return std::make_unique<Engine>(std::move(model), std::move(session), EncoderSessions{}, engine);
}

inline GenerateRequest greedy(std::vector<int32_t> prompt, int max_new, std::vector<int32_t> stops = {}) {
    GenerateRequest r;
    r.prompt = std::move(prompt);
    r.sampling.temperature = 0.0f;
    r.max_new_tokens = max_new;
    r.stop_token_ids = std::move(stops);
    return r;
}

}  // namespace xs::test

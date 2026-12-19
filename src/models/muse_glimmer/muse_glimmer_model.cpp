#include "models/muse_glimmer/muse_glimmer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "io/joined_weights.h"
#include "io/safetensors.h"
#include "models/common/blocks.h"
#include "models/config_util.h"
#include "models/drafters/dflash.h"
#include "quant/quant.h"
#include "util/error.h"
#include "util/log.h"
#include "util/timer.h"

namespace xs::muse_glimmer {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

constexpr const char* kDrafterPrefix = "drafter.";

std::string detect_prefix(const WeightStore& weights) {
    if (weights.contains("model.language_model.embed_tokens.weight")) return "model.language_model.";
    if (weights.contains("model.embed_tokens.weight")) return "model.";
    fail("muse_glimmer: checkpoint has neither model.language_model.embed_tokens.weight nor model.embed_tokens.weight");
}

class MuseGlimmerModel final : public Model, public Speculation {
public:
    MuseGlimmerModel(Config cfg, ModelInfo info, std::unique_ptr<WeightStore> weights, const LoadOptions& options,
                     std::optional<dflash::Config> drafter)
        : cfg_(std::move(cfg)),
          info_(std::move(info)),
          weights_(std::move(weights)),
          prefix_(detect_prefix(*weights_)),
          candidates_(options.candidates) {
        if (options.speculation && drafter) {
            XS_CHECK(drafter->hidden_size == cfg_.hidden_size && drafter->vocab_size == cfg_.vocab_size &&
                         (drafter->num_target_layers == 0 || drafter->num_target_layers == cfg_.num_layers),
                     "muse_glimmer: the drafter was trained for a target of ", drafter->num_target_layers,
                     " layers of ", drafter->hidden_size, " and ", drafter->vocab_size, " tokens; this model has ",
                     cfg_.num_layers, " of ", cfg_.hidden_size, " and ", cfg_.vocab_size);
            for (const int64_t id : drafter->target_layer_ids) {
                if (drafter->from_speculators) {
                    XS_CHECK(id >= 0 && id <= cfg_.num_layers, "muse_glimmer: Speculators drafter aux layer ", id,
                             " outside [0, ", cfg_.num_layers, "]");
                } else {
                    XS_CHECK(id >= 0 && id < cfg_.num_layers, "muse_glimmer: drafter target layer ", id,
                             " outside [0, ", cfg_.num_layers - 1, "]");
                }
            }
            block_ = std::make_unique<dflash::Drafter>(std::move(*drafter), *weights_, kDrafterPrefix, options.drafts);
        }

        build_target(step_, /*all_rows=*/false, /*append_drafter=*/false);
        if (options.batch) build_target(batch_, /*all_rows=*/true, /*append_drafter=*/false);
        batched_ = options.batch;

        if (options.speculation && block_) {
            build_target(prefill_, /*all_rows=*/false, /*append_drafter=*/true);
            build_target(verify_, /*all_rows=*/true, /*append_drafter=*/true);
            const quant::SignSketch* sketch = nullptr;
            const int64_t shortlist = options.draft_shortlist;
            if (shortlist > 0 && shortlist < cfg_.vocab_size && cfg_.hidden_size % 32 == 0) {
                Timer timer;
                sketch_ = quant::sign_sketch(weights_->get(lm_head_name()));
                log::info("muse_glimmer: block drafts pick among ", shortlist, " of ", cfg_.vocab_size,
                          " tokens (a one-bit sketch of the head, ", sketch_->signs.nbytes() >> 20,
                          " MiB, built in ", static_cast<int>(timer.elapsed_ms()), " ms)");
                sketch = &*sketch_;
            }
            block_->build_block(draft_, embed_weight(draft_), lm_head_weight(draft_), sketch, shortlist);
        }
    }

    const ModelInfo& info() const override { return info_; }
    const graph::Graph& graph() const override { return step_; }
    const WeightStore& weights() const override { return *weights_; }
    const graph::Graph* batch_graph() const override { return batched_ ? &batch_ : nullptr; }

    void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos, std::span<const float* const> embeddings,
                        TensorMap& inputs) const override {
        XS_CHECK(embeddings.empty(), "muse_glimmer: image input is not supported yet (text-only)");
        const auto n = static_cast<int64_t>(tokens.size());
        HostTensor ids(DType::I32, {n});
        HostTensor pos(DType::I32, {n});
        std::copy(tokens.begin(), tokens.end(), ids.data<int32_t>());
        for (int64_t i = 0; i < n; ++i) pos.data<int32_t>()[i] = static_cast<int32_t>(start_pos + i);
        inputs["token_ids"] = std::move(ids);
        inputs["positions"] = std::move(pos);
    }

    const Speculation* speculation() const override { return block_ ? this : nullptr; }

    const graph::Graph& prefill_graph() const override { return prefill_; }
    const graph::Graph& verify_graph() const override { return verify_; }
    const graph::Graph& draft_graph() const override { return draft_; }
    const BlockDrafting* block() const override { return block_.get(); }
    std::string_view drafter_name() const override { return dflash::variant_name(block_->config().variant); }
    std::string_view drafter_weights() const override { return kDrafterPrefix; }

private:
    std::string embed_name() const { return prefix_ + "embed_tokens.weight"; }
    std::string lm_head_name() const { return cfg_.tie_word_embeddings ? embed_name() : "lm_head.weight"; }

    Value weight(Graph& g, const std::string& name) const { return g.weight(*weights_, name); }
    Value embed_weight(Graph& g) const { return weight(g, embed_name()); }
    Value lm_head_weight(Graph& g) const { return weight(g, lm_head_name()); }

    void build_target(Graph& g, bool all_rows, bool append_drafter) const {
        if (all_rows && !append_drafter) g.allow_segments();
        const float pre_eps = static_cast<float>(cfg_.rms_norm_eps);
        const float post_eps = static_cast<float>(cfg_.post_norm_eps);
        const float qk_scale = static_cast<float>(cfg_.qk_scale_factor);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        const Value ids = g.input("token_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});

        // Token embedding followed by weightless RMSNorm.
        Value h = g.rms_norm(g.gather(embed_weight(g), ids), pre_eps);
        const Value after_embed = h;

        // Share constant RoPE inv_freq tensors across layers with the same theta.
        std::map<double, Value> freqs;
        const auto inv_freq_for = [&](double theta) -> Value {
            if (theta <= 0.0) return Value{};
            const auto it = freqs.find(theta);
            if (it != freqs.end()) return it->second;
            const Value v =
                g.constant(blocks::rope_inv_freq(theta, cfg_.head_dim, cfg_.head_dim / 2, cfg_.head_dim / 2));
            freqs.emplace(theta, v);
            return v;
        };

        std::vector<Value> after_layer;
        if (append_drafter) after_layer.reserve(static_cast<size_t>(cfg_.num_layers));

        for (int64_t l = 0; l < cfg_.num_layers; ++l) {
            const std::string scope_name = "layers." + std::to_string(l);
            Graph::Scope scope(g, scope_name);
            const std::string L = prefix_ + scope_name + ".";
            const std::string A = L + "self_attn.";
            const std::string M = L + "mlp.";

            const Value x = blocks::rms_norm_one_plus(g, h, *weights_, L + "input_layernorm.weight", pre_eps);

            blocks::AttentionSpec s;
            s.heads = cfg_.num_heads;
            s.kv_heads = cfg_.num_kv_heads;
            s.head_dim = cfg_.head_dim;
            s.attrs.scale = attn_scale;
            s.attrs.causal = true;
            const bool sliding = cfg_.sliding[static_cast<size_t>(l)];
            s.attrs.sliding_window = sliding ? cfg_.sliding_window : 0;
            s.kv_window = sliding ? cfg_.sliding_window : 0;
            s.kv_label = scope_name;
            s.rope_interleaved = cfg_.rope_interleaved;

            blocks::AttentionParts p;
            p.q = blocks::matmul_by(g, weight(g, A + "q_proj.weight"));
            p.k = blocks::matmul_by(g, weight(g, A + "k_proj.weight"));
            p.v = blocks::matmul_by(g, weight(g, A + "v_proj.weight"));
            p.q_norm = [&](Value v) {
                Value n = g.rms_norm(v, pre_eps);
                return qk_scale != 1.0f ? g.scale(n, qk_scale) : n;
            };
            p.k_norm = [&](Value v) { return g.rms_norm(v, pre_eps); };
            // Output gate (reading pre-attention normed x) applied before o_proj.
            const Value w_gate = weight(g, A + "gate_proj.weight");
            const Value w_o = weight(g, A + "o_proj.weight");
            p.o = [&](Value o) {
                const Value gate = g.sigmoid(g.matmul(x, w_gate));
                return g.matmul(g.mul(o, gate), w_o);
            };

            const Value freq = inv_freq_for(cfg_.layer_rope_theta[static_cast<size_t>(l)]);
            Value a = blocks::attention(g, s, p, x, pos, freq).out;
            a = blocks::rms_norm_one_plus(g, a, *weights_, L + "post_attention_layernorm.weight", post_eps);
            h = g.add(h, a);

            const Value y = blocks::rms_norm_one_plus(g, h, *weights_, L + "pre_feedforward_layernorm.weight", pre_eps);
            Value m = blocks::gated_mlp(g, y, blocks::matmul_by(g, weight(g, M + "gate_proj.weight")),
                                        blocks::matmul_by(g, weight(g, M + "up_proj.weight")),
                                        blocks::matmul_by(g, weight(g, M + "down_proj.weight")), blocks::Act::Silu);
            m = blocks::rms_norm_one_plus(g, m, *weights_, L + "post_feedforward_layernorm.weight", post_eps);
            h = g.add(h, m);

            if (append_drafter) after_layer.push_back(h);
        }

        if (append_drafter) {
            std::vector<Value> states;
            const auto& ids_list = block_->config().target_layer_ids;
            states.reserve(ids_list.size());
            const bool speculators = block_->config().from_speculators;
            for (const int64_t id : ids_list) {
                if (speculators) {
                    states.push_back(id == 0 ? after_embed : after_layer[static_cast<size_t>(id - 1)]);
                } else {
                    states.push_back(after_layer[static_cast<size_t>(id)]);
                }
            }
            block_->append_context(g, states, pos);
        }

        Graph::Scope head_scope(g, "head");
        const Value rows = all_rows ? h : g.slice(h, 0, -1);
        // Final norm: standard RMSNorm without +1 offset.
        const Value normed = g.rms_norm(rows, weight(g, prefix_ + "norm.weight"), pre_eps);
        Value logits = g.matmul(normed, lm_head_weight(g));
        if (cfg_.output_multiplier != 1.0) logits = g.scale(logits, static_cast<float>(cfg_.output_multiplier));
        if (cfg_.final_logit_softcapping > 0.0) {
            logits = g.softcap(logits, static_cast<float>(cfg_.final_logit_softcapping));
        }
        blocks::head_outputs(g, logits, candidates_);
        g.validate();
        log::debug("muse_glimmer: graph has ", g.nodes().size(), " nodes and ", g.kv_slots().size(), " kv slots");
    }

    Config cfg_;
    ModelInfo info_;
    std::unique_ptr<WeightStore> weights_;
    std::string prefix_;
    int64_t candidates_ = 0;
    graph::Graph step_, batch_, prefill_, verify_, draft_;
    bool batched_ = false;
    std::unique_ptr<dflash::Drafter> block_;
    std::optional<quant::SignSketch> sketch_;
};

}  // namespace

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options) {
    Config cfg = parse_config(config_json);

    ModelInfo info;
    info.arch = "muse_glimmer";
    info.id = cfg::model_id(dir);
    info.vocab_size = cfg.vocab_size;
    info.hidden_size = cfg.hidden_size;
    info.max_position = cfg.max_position;
    info.dialect = "muse_glimmer";

    std::vector<int32_t> stops;
    info.default_sampling = cfg::read_generation_defaults(dir, &stops);
    for (const nlohmann::json* src : {&config_json,
                                      config_json.contains("text_config") && config_json.at("text_config").is_object()
                                          ? &config_json.at("text_config")
                                          : static_cast<const nlohmann::json*>(nullptr)}) {
        if (src != nullptr && src->contains("eos_token_id")) {
            const auto eos = cfg::get_int_list(*src, "eos_token_id", "config.json");
            stops.insert(stops.end(), eos.begin(), eos.end());
        }
    }
    if (const auto eos = cfg::tokenizer_eos_id(dir)) stops.push_back(*eos);
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    XS_CHECK(!stops.empty(), "muse_glimmer: no end-of-sequence token in config.json or generation_config.json");
    info.stop_token_ids = std::move(stops);

    std::unique_ptr<WeightStore> weights = SafetensorsWeights::open_dir(dir);
    std::optional<dflash::Config> drafter;
    if (options.speculation && !options.drafter.empty()) {
        std::ifstream in(options.drafter / "config.json");
        XS_CHECK(in.good(), "muse_glimmer: cannot read ", (options.drafter / "config.json").string());
        drafter = dflash::parse_config(nlohmann::json::parse(in));
        weights = std::make_unique<JoinedWeights>(std::move(weights), dflash::open_weights(options.drafter),
                                                  kDrafterPrefix);
    }

    return std::make_unique<MuseGlimmerModel>(std::move(cfg), std::move(info), std::move(weights), options,
                                              std::move(drafter));
}

}  // namespace xs::muse_glimmer

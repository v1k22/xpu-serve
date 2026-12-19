#include <algorithm>
#include <fstream>
#include <optional>

#include "io/joined_weights.h"
#include "models/common/blocks.h"
#include "models/common/expert_banks.h"
#include "models/config_util.h"
#include "models/drafters/dflash.h"
#include "models/qwen3_5/qwen3_5.h"
#include "models/qwen3_5/qwen3_5_decoder.h"
#include "models/qwen3_5/qwen4_ngram.h"
#include "models/qwen3_vision/qwen3_vision.h"
#include "quant/quant.h"
#include "util/error.h"
#include "util/log.h"
#include "util/timer.h"

namespace xs::qwen3_5 {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

class OverlayWeights final : public WeightStore {
public:
    OverlayWeights(std::unique_ptr<WeightStore> base, std::unique_ptr<WeightStore> overlay)
        : base_(std::move(base)), overlay_(std::move(overlay)) {}
    const TensorView* find(const std::string& name) const override {
        if (const TensorView* v = overlay_->find(name)) return v;
        return base_->find(name);
    }
    std::vector<std::string> names() const override {
        std::vector<std::string> out = base_->names();
        for (const std::string& n : overlay_->names()) {
            if (!base_->contains(n)) out.push_back(n);
        }
        return out;
    }

private:
    std::unique_ptr<WeightStore> base_, overlay_;
};

// The FP8 releases (and an MTP head's experts in some original checkpoints) store each expert's projections on their
// own: the banks the model reads are joined from them.
void join_expert_banks(SafetensorsWeights& weights, const Config& cfg) {
    if (cfg.num_experts == 0) return;
    std::vector<std::string> experts;
    const std::string prefix = Decoder(cfg, weights).prefix();
    for (int64_t i = 0; i < cfg.num_layers; ++i) {
        experts.push_back(prefix + "layers." + std::to_string(i) + ".mlp.experts.");
    }
    for (int64_t i = 0; i < cfg.mtp_layers; ++i) {
        experts.push_back("mtp.layers." + std::to_string(i) + ".mlp.experts.");
    }
    xs::join_expert_banks(weights, experts, cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size);
}

// Where a block drafter's weights sit beside the target's, and the MTP head's on-device row buffer.
constexpr const char* kDrafterPrefix = "drafter.";
constexpr const char* kMtpBuffer = "mtp.rows";

// The programs of a Qwen3.5 checkpoint, built from one set of layer builders: the step graph, and with speculation the
// prefill and verify programs (the same decoder, other outputs) and the drafter's. The drafter is the checkpoint's MTP
// head (vLLM's Qwen3.5 MTP: one decoder layer of the target's kind over fc(cat(norm(embed(t_{i+1})), norm(h_i))),
// then the target's lm_head), or, with a drafter checkpoint beside the model, a block drafter of the DFlash family
// (models/drafters/dflash.h), whose context the prefill and verify programs append. With the vision tower (Qwen3-VL's,
// without deepstack rows), an image's rows replace its tokens' embeddings and the target's programs read positions on
// three axes; so does the MTP head (SGLang's way: each pair at its row's position, an image's token as its row),
// while a block drafter reads the cache's positions, one a token, an image's rows in its context as the target's
// hidden states of them (vLLM's way). Qwen4's n-gram embedding reads an image's rows as the image token, and its
// sparse attention's group keys rotate at their first rows' positions on the three axes.
class Qwen35Model final : public Model, public Speculation, public ChainDrafting {
public:
    // The vision tower's settings, when it is loaded.
    struct Vision {
        qwen3_vision::Config config;
        qwen3_vision::Processor processor;
        std::string prefix;  // of the tower's weights
        int32_t image_token = 0;
    };
    // `drafter`: a block drafter's config, its weights already in `weights` under kDrafterPrefix.
    Qwen35Model(Config cfg, ModelInfo info, std::unique_ptr<WeightStore> weights, const LoadOptions& options,
                std::optional<dflash::Config> drafter, std::optional<Vision> vision)
        : cfg_(std::move(cfg)),
          info_(std::move(info)),
          weights_(std::move(weights)),
          dec_(cfg_, *weights_, vision.has_value()),
          candidates_(options.candidates),
          draft_ring_(chain_draft_ring(options, /*keeps_state=*/true)),
          draft_sequences_(std::max<int64_t>(1, options.sequences)) {
        if (vision) {
            vision_ = qwen3_vision::make_encoder(vision->config, vision->processor, *weights_, vision->prefix,
                                                 vision->image_token);
            media_token_ = vision->image_token;  // Qwen4's n-gram embedding reads an image's rows as its token
        }
        if (cfg_.ngram.layer >= 0) {
            ngram_ = std::make_unique<NgramTable>(
                cfg_.ngram, cfg_.vocab_size, *weights_,
                dec_.prefix() + "layers." + std::to_string(cfg_.ngram.layer) + ".ple.ple_embedding.");
        }
        // The block drafter first: with the vision tower every target program then takes its context positions.
        if (options.speculation && drafter) {
            if (cfg_.looped()) {
                fail("qwen3_5: a block drafter reads the target's layers by index; this model runs some layers more ",
                     "than once (loop_settings), which no block drafter was trained for (--spec mtp drafts with its ",
                     "own head)");
            }
            XS_CHECK(drafter->hidden_size == cfg_.hidden_size && drafter->vocab_size == cfg_.vocab_size &&
                         (drafter->num_target_layers == 0 || drafter->num_target_layers == cfg_.num_layers),
                     "qwen3_5: the drafter was trained for a target of ", drafter->num_target_layers, " layers of ",
                     drafter->hidden_size, " and ", drafter->vocab_size, " tokens; this model has ", cfg_.num_layers,
                     " of ", cfg_.hidden_size, " and ", cfg_.vocab_size);
            if (drafter->from_speculators) {
                for (const int64_t id : drafter->target_layer_ids) {
                    XS_CHECK(id >= 1 && id <= cfg_.num_layers, "qwen3_5: Speculators drafter aux layer ", id,
                             " outside [1, ", cfg_.num_layers, "]");
                }
            }
            block_ = std::make_unique<dflash::Drafter>(std::move(*drafter), *weights_, kDrafterPrefix, options.drafts);
        }
        build_target(step_, Head::LastLogits);
        if (options.batch) build_target(batch_, Head::AllLogits);
        batched_ = options.batch;
        if (!options.speculation) return;
        if (block_) {
            build_target(prefill_, Head::LastLogitsAllHidden);
            build_target(verify_, Head::AllLogitsAllHidden);
            const quant::SignSketch* sketch = nullptr;
            const int64_t shortlist = options.draft_shortlist;
            if (shortlist > 0 && shortlist < cfg_.vocab_size && cfg_.hidden_size % 32 == 0) {
                if (!sketch_) {
                    Timer timer;
                    sketch_ = quant::sign_sketch(weights_->get(dec_.lm_head_name()));
                    log::info("qwen3_5: block drafts pick among ", shortlist, " of ", cfg_.vocab_size,
                              " tokens (a one-bit sketch of the head, ", sketch_->signs.nbytes() >> 20,
                              " MiB, built in ", static_cast<int>(timer.elapsed_ms()), " ms)");
                }
                sketch = &*sketch_;
            }
            block_->build_block(draft_, dec_.embedding(draft_), dec_.lm_head(draft_), sketch, shortlist);
            return;
        }
        const bool head = weights_->contains("mtp.fc.weight") || weights_->contains("mtp.fc_hidden.weight");
        if (cfg_.mtp_layers == 0 || !head) {
            log::warn("qwen3_5: the checkpoint has no MTP head (mtp.*); speculative decoding is unavailable");
            return;
        }
        if (cfg_.mtp_layers != 1) fail("qwen3_5: an MTP head of ", cfg_.mtp_layers, " layers is not supported (1 is)");
        build_target(prefill_, Head::LastLogitsAllHidden);
        build_target(verify_, Head::AllLogitsAllHidden);
        build_mtp(draft_, options.draft_shortlist, /*every_row=*/false);
        if (options.batch) {
            draft_batch_.allow_segments();
            build_mtp(draft_batch_, options.draft_shortlist, /*every_row=*/true);
        }
        has_mtp_ = true;
        // A pack converted before the model ran its head (Qwen4's) holds the head as the checkpoint does.
        const auto quantized = [this](const std::string& name) {
            const DType t = weights_->get(name).dtype;
            return t == DType::Q4 || t == DType::Q8 || t == DType::Block;
        };
        if (quantized(dec_.lm_head_name()) && !quantized("mtp.layers.0.self_attn.q_proj.weight")) {
            log::warn("qwen3_5: the MTP head of this pack is not quantized (a pack converted before the head ran): it ",
                      "takes its checkpoint's size on the device; convert the checkpoint again for a quantized head");
        }
    }

    const ModelInfo& info() const override { return info_; }
    const graph::Graph& graph() const override { return step_; }
    const WeightStore& weights() const override { return *weights_; }
    const Speculation* speculation() const override { return has_mtp_ || block_ ? this : nullptr; }
    const graph::Graph* batch_graph() const override { return batched_ ? &batch_ : nullptr; }
    const VisionEncoder* vision() const override { return vision_.get(); }
    std::vector<std::string> host_tables() const override {
        return ngram_ ? ngram_->tensors() : std::vector<std::string>{};
    }
    int64_t token_history() const override { return ngram_ ? cfg_.ngram.size - 1 : 0; }

    // Qwen4's n-gram rows hash each token with the ones before it, which a step at a later position needs given.
    void prepare_step_inputs(std::span<const int32_t> history, std::span<const int32_t> tokens, int64_t start,
                             std::span<const RotaryPosition> positions, std::span<const float* const> embeddings,
                             TensorMap& inputs) const override {
        fill(tokens, start, positions, embeddings, inputs);
        if (ngram_) inputs["ngram_rows"] = ngram_->rows(history, tokens, media_token_);
    }
    void prepare_inputs(std::span<const int32_t> tokens, int64_t start_pos, std::span<const float* const> embeddings,
                        TensorMap& inputs) const override {
        std::vector<RotaryPosition> positions(tokens.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            const auto p = static_cast<int32_t>(start_pos + static_cast<int64_t>(i));
            positions[i] = {p, p, p};
        }
        prepare_positioned_inputs(tokens, start_pos, positions, embeddings, inputs);
    }
    void prepare_positioned_inputs(std::span<const int32_t> tokens, int64_t start,
                                   std::span<const RotaryPosition> positions, std::span<const float* const> embeddings,
                                   TensorMap& inputs) const override {
        XS_CHECK(!ngram_ || start == 0, "qwen4: a step at position ", start, " needs the tokens before it ",
                 "(Model::prepare_step_inputs)");
        prepare_step_inputs({}, tokens, start, positions, embeddings, inputs);
    }

    const graph::Graph& prefill_graph() const override { return prefill_; }
    const graph::Graph& verify_graph() const override { return verify_; }
    const graph::Graph& draft_graph() const override { return draft_; }
    const graph::Graph* batch_draft_graph() const override {
        return has_mtp_ && draft_batch_.segmented() ? &draft_batch_ : nullptr;
    }
    const ChainDrafting* chain() const override { return block_ ? nullptr : this; }
    const BlockDrafting* block() const override { return block_.get(); }
    std::string_view drafter_name() const override { return block_ ? dflash::variant_name(block_->config().variant) : "mtp"; }
    std::string_view drafter_weights() const override { return block_ ? kDrafterPrefix : ""; }
    bool drafter_keeps_state() const override { return true; }
    int64_t draft_ring() const override { return draft_ring_; }
    int64_t draft_sequences() const override { return draft_sequences_; }

    // The pair (h_i, token i + 1) runs at the target's position of row i, on three axes with the vision tower, its
    // token with the row the target read in its place (an image's); a chained draft one position past the last pair
    // on every axis per depth.
    void prepare_draft(std::span<const int32_t> tokens, std::span<const int32_t> hidden_at,
                       std::span<const int32_t> next_at, std::span<const RotaryPosition> positions,
                       std::span<const float* const> embeddings, int depth, TensorMap& inputs) const override {
        const auto n = static_cast<int64_t>(tokens.size());
        XS_CHECK(static_cast<int64_t>(hidden_at.size()) == n && !next_at.empty(), "qwen3_5: ", n,
                 " MTP tokens need ", n, " hidden row indices and next_at, got ", hidden_at.size());
        XS_CHECK(positions.size() == tokens.size(), "qwen3_5: ", positions.size(), " positions for ", n, " MTP tokens");
        if (vision_) {
            std::vector<RotaryPosition> at(positions.begin(), positions.end());
            for (RotaryPosition& p : at) {
                for (int32_t& axis : p) axis += depth;
            }
            dec_.token_inputs(tokens, at, inputs);
            blocks::media_inputs(embeddings, n, cfg_.hidden_size, inputs);
        } else {
            XS_CHECK(embeddings.empty(), "qwen3_5: image rows for the MTP head need the vision tower");
            dec_.token_inputs(tokens, positions[0][0] + depth, inputs);  // text: consecutive positions
        }
        inputs["hidden_at"] = HostTensor::from_vector(DType::I32, {n},
                                                      std::vector<int32_t>(hidden_at.begin(), hidden_at.end()));
        inputs["next_at"] = HostTensor::from_vector(DType::I32, {static_cast<int64_t>(next_at.size())},
                                                    std::vector<int32_t>(next_at.begin(), next_at.end()));
    }

private:
    // The width of a row the MTP head reads ("hidden"): the target's state after the final norm, or Qwen4's streams.
    int64_t mtp_width() const { return cfg_.hidden_size * (cfg_.qwen4() ? cfg_.residual.streams : 1); }
    Dims mtp_buffer_shape() const { return {draft_sequences_ * draft_ring_, mtp_width()}; }

    // A step's inputs but the n-gram rows: the tokens at their positions (on three axes with the vision tower), an
    // image's rows, a block drafter's context positions.
    void fill(std::span<const int32_t> tokens, int64_t start, std::span<const RotaryPosition> positions,
              std::span<const float* const> embeddings, TensorMap& inputs) const {
        if (!vision_) {
            XS_CHECK(embeddings.empty(), "qwen3_5: image input needs the vision tower, which was not loaded");
            for (size_t i = 0; i < positions.size(); ++i) {
                const auto p = static_cast<int32_t>(start + static_cast<int64_t>(i));
                XS_CHECK(positions[i] == (RotaryPosition{p, p, p}), info_.id, " reads one position a token, but token ",
                         i, " is at another on some axis");
            }
            dec_.token_inputs(tokens, start, inputs);
            return;
        }
        const auto n = static_cast<int64_t>(tokens.size());
        dec_.token_inputs(tokens, positions, inputs);
        blocks::media_inputs(embeddings, n, cfg_.hidden_size, inputs);
        if (block_) {  // the block drafter's context at the tokens' cache positions, one a token
            HostTensor at(DType::I32, {n});
            for (int64_t i = 0; i < n; ++i) at.data<int32_t>()[i] = static_cast<int32_t>(start + i);
            inputs["context_positions"] = std::move(at);
        }
    }

    enum class Head {
        LastLogits,           // the step graph
        AllLogits,            // a decode step of several requests (batch_graph)
        LastLogitsAllHidden,  // prefill with speculation
        AllLogitsAllHidden,   // verify: of several requests at once when batching
    };

    void build_target(Graph& g, Head head) const {
        if (head == Head::AllLogits || (head == Head::AllLogitsAllHidden && batched_)) g.allow_segments();
        const Decoder::Inputs in = dec_.inputs(g);
        // A block drafter reads one position a token, the cache's (vLLM's DFlash): with the vision tower the target's
        // own positions are on three axes, so every target program takes the cache's as well.
        const Value context_positions =
            block_ && vision_ ? g.input("context_positions", DType::I32, {kT}) : in.pos;
        // The state after each layer; with the vision tower from the embedded tokens with an image's rows in place.
        const Value embedded = dec_.embed(g, in);
        const std::vector<Value> after =
            dec_.layers(g, in, vision_ ? blocks::splice_media(g, embedded, cfg_.hidden_size) : embedded);
        const Value h = after.back();
        if (head == Head::LastLogits || head == Head::AllLogits) {
            Graph::Scope scope(g, "head");
            const Value rows = head == Head::AllLogits ? h : g.slice(h, 0, -1);
            blocks::head_outputs(g, g.matmul(dec_.final_norm(g, rows), dec_.lm_head(g)), candidates_);
        } else {
            const bool all = head == Head::AllLogitsAllHidden;
            // The MTP head reads the state after the final norm, or Qwen4's streams before their final mix, which
            // then gives the logits of the rows that have them alone.
            const bool streams = cfg_.qwen4() && block_ == nullptr;
            const Value hidden = streams ? Value{} : dec_.final_norm(g, h);
            if (block_ != nullptr) {
                // A block drafter's context: Hugging Face's hidden_states after the layers it names, the last of which
                // is the normed one.
                std::vector<Value> states;
                const bool speculators = block_->config().from_speculators;
                for (const int64_t raw_id : block_->config().target_layer_ids) {
                    const int64_t id = speculators ? raw_id - 1 : raw_id;
                    states.push_back(id + 1 < cfg_.num_layers ? after[static_cast<size_t>(id)] : hidden);
                }
                block_->append_context(g, states, context_positions);
            }
            Graph::Scope scope(g, "head");
            const Value rows = streams ? dec_.final_norm(g, all ? h : g.slice(h, 0, -1))
                                       : (all ? hidden : g.slice(hidden, 0, -1));
            blocks::head_outputs(g, g.matmul(rows, dec_.lm_head(g)), candidates_);
            if (block_ == nullptr) {  // what the MTP head takes, kept on the device
                const Value hidden_at = g.input("hidden_at", DType::I32, {kT});
                g.buffer_scatter(kMtpBuffer, mtp_buffer_shape(), streams ? g.reshape(h, {kT, mtp_width()}) : hidden,
                                 hidden_at);
            }
        }
        g.validate();
        log::debug("qwen3_5: graph has ", g.nodes().size(), " nodes, ", g.kv_slots().size(), " kv, ",
                   g.conv_slots().size(), " conv and ", g.recurrent_slots().size(), " recurrent slots");
    }

    // `shortlist` > 0: the drafts pick among that many tokens (blocks::shortlist_head) instead of reading the whole
    // head, which is most of a draft step.
    // The MTP head's program: of the last pair, or (`every_row`) of every row, for the drafts of several sequences.
    // Qwen4's head: the layer inside streams of its own, then its own final mix (graph_mtp); a chained draft reads the
    // layer's streams as its hidden.
    void build_mtp(Graph& g, int64_t shortlist, bool every_row) {
        const Decoder::Inputs in = dec_.inputs(g, /*ngram_rows=*/false);
        const Value hidden_at = g.input("hidden_at", DType::I32, {kT});
        const Value next_at = g.input("next_at", DType::I32, {every_row ? kT : 1});
        Graph::Scope scope(g, "mtp");
        const Value hidden = g.buffer_gather(kMtpBuffer, mtp_buffer_shape(), hidden_at);
        // With the vision tower an image's token takes the row the target read in its place, as the target does.
        Value embedded = g.gather(dec_.embedding(g), in.ids);
        if (vision_) embedded = blocks::splice_media(g, embedded, cfg_.hidden_size);
        Decoder::Rope rope = dec_.rope(g);
        rope.rows = in.row_positions;  // the head's sparse attention rotates its group keys as the target's do
        Value last, next;  // the rows the output layer reads, and what a chained draft reads
        if (cfg_.qwen4()) {
            const Value h = dec_.mtp_streams(g, embedded, hidden, in.pos, rope);
            const Value rows = every_row ? h : g.slice(h, 0, -1);
            last = dec_.residual_mix(g, "mtp.hyper_connection_mixer.", rows);
            next = g.reshape(rows, {g.type(rows).shape[0], mtp_width()});
        } else {
            const Value e = dec_.norm(g, embedded, "mtp.pre_fc_norm_embedding.weight");
            const Value x = g.matmul(g.concat({e, dec_.norm(g, hidden, "mtp.pre_fc_norm_hidden.weight")}, 1),
                                     dec_.weight(g, "mtp.fc.weight"));
            const Value h = dec_.layer(g, "mtp.layers.0.", "mtp.layers.0", LayerKind::Full, x, in.pos, rope);
            last = dec_.norm(g, every_row ? h : g.slice(h, 0, -1), "mtp.norm.weight");
            next = last;
        }
        if (shortlist > 0 && shortlist < cfg_.vocab_size && cfg_.hidden_size % 32 == 0) {
            if (!sketch_) {
                Timer timer;
                sketch_ = quant::sign_sketch(weights_->get(dec_.lm_head_name()));
                log::info("qwen3_5: drafts pick among ", shortlist, " of ", cfg_.vocab_size, " tokens (a one-bit ",
                          "sketch of the head, ", sketch_->signs.nbytes() >> 20, " MiB, built in ",
                          static_cast<int>(timer.elapsed_ms()), " ms)");
            }
            const blocks::Shortlist s = every_row ? blocks::shortlist_head_rows(g, last, dec_.lm_head(g), *sketch_, shortlist)
                                                  : blocks::shortlist_head(g, last, dec_.lm_head(g), *sketch_, shortlist);
            g.output("logits", s.logits);
            g.output("candidates", s.candidates);
        } else {
            g.output("logits", g.matmul(last, dec_.lm_head(g)));
        }
        g.buffer_scatter(kMtpBuffer, mtp_buffer_shape(), next, next_at);
        g.validate();
    }

    Config cfg_;
    ModelInfo info_;
    std::unique_ptr<WeightStore> weights_;
    Decoder dec_;
    graph::Graph step_, batch_, prefill_, verify_, draft_, draft_batch_;
    std::optional<quant::SignSketch> sketch_;  // of the head, which an MTP head's shortlist scores rows with
    bool batched_ = false;
    int64_t candidates_ = 0;  // LoadOptions::candidates
    int64_t draft_ring_ = 0;
    int64_t draft_sequences_ = 1;
    bool has_mtp_ = false;
    std::unique_ptr<dflash::Drafter> block_;  // a block drafter instead of the MTP head
    std::unique_ptr<VisionEncoder> vision_;
    std::unique_ptr<NgramTable> ngram_;  // Qwen4's n-gram table, read on the host
    int32_t media_token_ = 0;            // what a media row stands for in the n-gram hashes
};

}  // namespace

std::unique_ptr<Model> load(const std::filesystem::path& dir, const nlohmann::json& config_json,
                            const LoadOptions& options) {
    Config cfg = parse_config(config_json);
    const std::filesystem::path adapter_dir = dir / "loopres_adapter";
    const std::filesystem::path adapter_cfg = adapter_dir / "adapter_config.json";
    const std::filesystem::path adapter_weights = adapter_dir / "adapter.safetensors";
    bool has_adapter_file = false;
    if (!cfg.loopres.enabled() && std::filesystem::exists(adapter_cfg) && std::filesystem::exists(adapter_weights)) {
        parse_loopres(cfg::read_json(adapter_cfg), cfg, adapter_cfg.string());
        has_adapter_file = cfg.loopres.enabled();
        if (has_adapter_file) {
            log::info("qwen3_5: loaded LoopRes adapter (R=", cfg.loopres.num_loops, ", L", cfg.loopres.loop_start,
                      "..", cfg.loopres.loop_end, ", H=", cfg.loopres.num_heads, ", q_rank=", cfg.loopres.query_rank,
                      ")");
        }
    }
    // Within the indexer's budget (and a group unfinished) a query keeps every token before it: sparse attention is
    // causal attention there, and sessions that never hold more run it as such (no indexer).
    if (cfg.qsa.heads > 0 && options.max_context > 0 && options.max_context <= cfg.qsa.budget + cfg.qsa.group - 1) {
        log::info("qwen4: a context of ", options.max_context, " tokens is within the sparse attention's budget (",
                  cfg.qsa.budget, "): causal attention");
        cfg.qsa.heads = 0;
    }
    std::unique_ptr<SafetensorsWeights> checkpoint = SafetensorsWeights::open_dir(dir);
    std::optional<Qwen35Model::Vision> vision;
    if (options.vision && config_json.contains("vision_config") && !config_json.at("vision_config").is_null()) {
        std::string prefix;
        for (const char* p : {"model.visual.", "visual."}) {
            if (prefix.empty() && checkpoint->contains(std::string(p) + "pos_embed.weight")) prefix = p;
        }
        if (prefix.empty()) {
            log::warn("qwen3_5: config.json names a vision tower the checkpoint has no weights of; loading the text ",
                      "decoder only");
        } else if (!cfg.loopres.enabled() && (cfg.looped() || cfg.mhc.streams > 0)) {
            log::warn("qwen3_5: SenseNova Loop's vision tower is not supported yet; loading the text decoder only");
        } else {
            Qwen35Model::Vision v;
            v.config = qwen3_vision::parse_config(config_json.at("vision_config"), "qwen3_5 vision_config");
            XS_CHECK(v.config.out_hidden == cfg.hidden_size, "qwen3_5: the vision tower's out_hidden_size ",
                     v.config.out_hidden, " is not the decoder's hidden_size ", cfg.hidden_size);
            v.processor = qwen3_vision::processor_spec(dir, v.config, options.image_max_pixels);
            v.prefix = prefix;
            v.image_token = static_cast<int32_t>(cfg::get_int(config_json, "image_token_id", "config.json"));
            vision = std::move(v);
        }
    }

    ModelInfo info;
    info.arch = cfg.qwen4()                ? "qwen4_moe"
                : cfg.loopres.enabled()    ? "qwen3_5_loopres"
                : cfg.looped() || cfg.mhc.streams > 0 ? "sensenova_loop"
                                           : "qwen3_5";
    info.id = cfg::model_id(dir);
    info.vocab_size = cfg.vocab_size;
    info.hidden_size = cfg.hidden_size;
    info.max_position = cfg.max_position;
    info.dialect = cfg.qwen4() ? "qwen4" : "qwen3_5";

    std::vector<int32_t> gen_eos;
    const bool has_generation_config = std::filesystem::exists(dir / "generation_config.json");
    info.default_sampling = cfg::read_generation_defaults(dir, &gen_eos);
    if (!has_generation_config) {
        // The checkpoint ships no generation_config.json; these are the model card's recommended settings.
        info.default_sampling.temperature = 1.0f;
        info.default_sampling.top_p = 0.95f;
        info.default_sampling.top_k = 20;
    }
    const nlohmann::json& text = config_json.contains("text_config") ? config_json.at("text_config") : config_json;
    std::vector<int32_t> stops = gen_eos;
    for (const nlohmann::json* j : {&config_json, &text}) {
        if (j->contains("eos_token_id")) {
            const auto ids = cfg::get_int_list(*j, "eos_token_id", "config.json");
            stops.insert(stops.end(), ids.begin(), ids.end());
        }
    }
    if (const auto eos = cfg::tokenizer_eos_id(dir)) stops.push_back(*eos);  // <|im_end|>: the end of a turn
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    XS_CHECK(!stops.empty(), "qwen3_5: no end-of-sequence token in config.json or tokenizer_config.json");
    info.stop_token_ids = std::move(stops);

    join_expert_banks(*checkpoint, cfg);
    std::unique_ptr<WeightStore> weights = std::move(checkpoint);
    if (has_adapter_file) {
        weights = std::make_unique<OverlayWeights>(std::move(weights), SafetensorsWeights::open_file(adapter_weights));
    }
    std::optional<dflash::Config> drafter;
    if (options.speculation && !options.drafter.empty()) {
        std::ifstream in(options.drafter / "config.json");
        XS_CHECK(in.good(), "qwen3_5: cannot read ", (options.drafter / "config.json").string());
        drafter = dflash::parse_config(nlohmann::json::parse(in));
        weights = std::make_unique<JoinedWeights>(std::move(weights), dflash::open_weights(options.drafter), kDrafterPrefix);
    }
    if (vision) info.media_width = cfg.hidden_size;
    return std::make_unique<Qwen35Model>(std::move(cfg), std::move(info), std::move(weights), options,
                                         std::move(drafter), std::move(vision));
}

}  // namespace xs::qwen3_5

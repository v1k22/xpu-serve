// GGUF architecture "qwen4exp": Qwen4 (Qwen/Qwen4-35B-A3B, model_type qwen4_moe) as llama.cpp's converter writes it
// (conversion/qwen4exp.py: Qwen4ExpTextModel, on Qwen3.5's _LinearAttentionVReorderBase and Qwen3NextModel), imported
// for models/qwen3_5/ (Config::qwen4) in the release's layout: config.json with a text_config, the decoder under
// model.language_model., lm_head.weight. unsloth's files are split in two, the second part holding the n-gram table
// alone; the table can come from a file of its own instead (`--ple`, llama.cpp's option: unsloth's engram/ files).
//
// What the converter changed, and what the import does about it:
// - names: blk.<i>.* for layer i, token_embd / output, the final mix output_hc_*, the n-gram table
//   per_layer_token_embd: mapped back to the release's names.
// - every RMSNorm weight but linear attention's (ssm_norm) is stored as 1 + w: the gated residual's hc_norm
//   (hc_attn_norm, hc_ffn_norm, output_hc_norm), q_norm and k_norm, the indexer's q_layernorm and k_layernorm, the
//   n-gram embedding's norm_key, norm_query and norm_conv, and the MTP head's enorm, hnorm and hc_head_norm: written
//   back as w.
// - A_log is stored as ssm_a = -exp(A_log): written back as log(-ssm_a).
// - the depthwise convolutions' weights [C, 1, K] (linear attention's conv1d, the n-gram embedding's) are stored
//   squeezed, [C, K]: reshaped.
// - linear attention's value heads are stored tiled instead of grouped: kept, and config.json says
//   linear_value_head_order "tiled" (models/qwen3_5/qwen3_5.h), since a quantized weight is never reordered.
// - matmuls that read one input are stored as one tensor of their rows: a gated residual's down and inject
//   projections (hc_attn_down_inject, hc_ffn_down_inject), linear attention's in_proj_qkv and in_proj_z
//   (attn_qkv_gate), its in_proj_b and in_proj_a (ssm_beta_alpha): cut back into their runs of rows. (A file of a
//   pre-quantized checkpoint stores them apart, which is read too.)
// - the indexer's index_qk_proj is stored as two tensors, its query rows (indexer.q_proj) and its key's
//   (indexer.k_proj), which can differ in format: kept apart, as index_q_proj and index_k_proj, which the model code
//   reads in index_qk_proj's place.
// - a mixture of experts' gate_up_proj is stored as two banks, ffn_gate_exps and ffn_up_exps, which can differ in
//   format: kept apart, as experts.gate_proj and experts.up_proj (as qwen35moe's); the shared expert's gate
//   [1, hidden] can be stored 1-D: reshaped.
// - the n-gram table, the release's ngram_embedding.shard_<i> (split_ngram_parts of them), is stored as one tensor
//   (per_layer_token_embd), in a block format or BF16: kept whole and in its format, as one shard
//   (ngram_embedding.weight, which NgramTable reads on the host).
// - the hash constants, the release's int64 buffers layer_multipliers, ngram_heads_vocab_sizes and
//   ngram_heads_offsets, are stored as metadata (ple.*): written back as those buffers, and config.json gets the
//   ngram fields that derive them (checked here; NgramTable checks the buffers against them again at load).
// - config.json's other fields are metadata keys: written back (layer types, the gated residual's, the indexer's, the
//   n-gram embedding's). The n-gram hashing's end of text (ple.eos_token_id) is text_config's eos_token_id, as in the
//   release; the stop tokens (the tokenizer's) are the root's.
// - the MTP head is one more block (nextn_predict_layers 1): its layer mapped to mtp.layers.0.*, nextn.* to mtp.*.
//   Its fc_embedding and fc_hidden are stored as one tensor of their columns (nextn.eh_proj), which a block format
//   cannot be cut into: kept whole as mtp.fc.weight [hidden, 2 hidden] over [embedding; hidden], Qwen3.5's name for
//   that projection, which the head reads in their place (qwen3_5::Decoder::mtp_streams).
// - the vision tower is not in the file: llama.cpp writes it to a file of its own (mmproj, projector type
//   qwen3vl_merger: Qwen3.5's tower file, qwen35.h), which `convert --mmproj` reads into the pack under the release's
//   names (model.visual.*) with config.json's vision_config and image_token_id and the release's
//   preprocessor_config.json.

#include <algorithm>
#include <cmath>

#include "convert/gguf/architecture.h"
#include "convert/gguf/layout.h"
#include "convert/gguf/qwen35.h"
#include "models/qwen3_5/qwen4_ngram.h"
#include "util/error.h"

namespace xs::gguf_import {
namespace {

constexpr std::string_view kArch = "qwen4exp";
// The decoder's weights in the release (Qwen4MoeForConditionalGeneration).
const std::string kPrefix = "model.language_model.";
constexpr std::string_view kTable = "per_layer_token_embd.weight";

float minus_one(float x) {
    return x - 1.0f;
}
float log_of_negative(float x) {
    return std::log(-x);
}
const FloatMap kNorm{"w = (1 + w) - 1 of a norm weight", minus_one};
const FloatMap kALog{"A_log = log(-ssm_a)", log_of_negative};

// The qwen4exp.* keys the import reads, or knows to change nothing it writes.
const std::set<std::string_view> kKeys = {
    "block_count",
    "context_length",
    "embedding_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.recurrent_layers",
    "full_attention_interval",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.dimension_sections",  // multimodal RoPE: text tokens rotate as with plain RoPE
    "rope.scaling.type",        // only "none"
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "expert_count",
    "expert_used_count",
    "expert_feed_forward_length",
    "expert_shared_feed_forward_length",
    "nextn_predict_layers",
    "hyper_connection.count",
    "hyper_connection.low_rank",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "attention.compress_ratios",
    "ple.layers",
    "ple.ngram_size",
    "ple.heads_per_ngram",
    "ple.conv_kernel",
    "ple.eos_token_id",
    "ple.image_token_id",  // what an image's rows hash as: the root's image_token_id
    "embedding_length_per_layer_input",
    "ple.layer_multipliers",
    "ple.head_offsets",
    "ple.head_vocab_sizes",
};

std::string key(std::string_view rest) {
    return str_cat(kArch, ".", rest);
}

int64_t positive_of(const gguf::File& f, std::string_view rest) {
    return positive(f, kArch, key(rest));
}

// The n-gram embedding (ple.*): its layer, hashing and table.
struct Ngram {
    int64_t layer = -1;  // -1: none
    int64_t size = 0, heads_per_ngram = 0, head_dim = 0, kernel = 0;
    int32_t eos = 0;
    int64_t image_token = -1;  // -1: the file names none
    std::vector<int64_t> multipliers, offsets, sizes;
    int64_t rows = 0;  // of the table
    int64_t heads() const { return (size - 1) * heads_per_ngram; }
    int64_t width() const { return heads() * head_dim; }
};

struct Model {
    int64_t vocab = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int64_t key_heads = 0, value_heads = 0, key_dim = 0, value_dim = 0, conv_kernel = 0;
    int64_t experts = 0, experts_used = 0, expert_ffn = 0, shared_ffn = 0;
    int64_t streams = 0, rank = 0;                                  // the gated residual
    int64_t index_heads = 0, index_dim = 0, budget = 0, group = 0;  // the indexer
    Ngram ngram;
    int64_t layers = 0, mtp = 0;
    std::vector<bool> linear;  // per decoder layer
    int64_t key_width() const { return key_heads * key_dim; }
    int64_t value_width() const { return value_heads * value_dim; }
    int64_t conv_width() const { return 2 * key_width() + value_width(); }
    int64_t streams_width() const { return streams * hidden; }
};

// An array of non-negative integers of `count` entries (any count when -1).
std::vector<int64_t> counts(const gguf::File& f, std::string_view rest, int64_t count) {
    const std::vector<int64_t> v = f.get(key(rest)).ints();
    if (count >= 0 && static_cast<int64_t>(v.size()) != count) {
        fail(kArch, ": ", key(rest), " has ", v.size(), " entries, expected ", count);
    }
    for (const int64_t x : v) {
        if (x < 0) fail(kArch, ": ", key(rest), " holds ", x);
    }
    return v;
}

// The n-gram embedding's metadata and table; none without ple.layers.
Ngram read_ngram(const gguf::File& f, const Model& m) {
    Ngram n;
    if (f.find(key("ple.layers")) == nullptr) {
        for (const gguf::Value& v : f.metadata()) {
            if (v.key().starts_with(key("ple."))) fail(kArch, ": ", v.key(), " without ", key("ple.layers"));
        }
        if (f.find_tensor(kTable) != nullptr) fail(kArch, ": the file has ", kTable, " but no ", key("ple.layers"));
        return n;
    }
    const std::vector<int64_t> layers = counts(f, "ple.layers", -1);
    if (layers.size() != 1) {
        fail(kArch, ": ", key("ple.layers"), " lists ", layers.size(), " layers; one n-gram embedding is supported");
    }
    n.layer = layers[0];
    if (n.layer >= m.layers) fail(kArch, ": ", key("ple.layers"), " names layer ", n.layer, " of ", m.layers);
    n.size = positive_of(f, "ple.ngram_size");
    n.heads_per_ngram = positive_of(f, "ple.heads_per_ngram");
    n.head_dim = positive_of(f, "embedding_length_per_layer_input");
    n.kernel = positive_of(f, "ple.conv_kernel");
    if (n.size < 2) fail(kArch, ": ", key("ple.ngram_size"), " is ", n.size, " (bigrams at least)");
    const int64_t eos = f.get_int(key("ple.eos_token_id"));
    if (eos < 0 || eos >= m.vocab) fail(kArch, ": ", key("ple.eos_token_id"), " ", eos, " is not a token");
    n.eos = static_cast<int32_t>(eos);
    if (const gguf::Value* image = f.find(key("ple.image_token_id"))) {
        n.image_token = image->as_int();
        if (n.image_token < 0 || n.image_token >= m.vocab) {
            fail(kArch, ": ", key("ple.image_token_id"), " ", n.image_token, " is not a token");
        }
    }
    n.multipliers = counts(f, "ple.layer_multipliers", n.size);
    n.offsets = counts(f, "ple.head_offsets", n.heads());
    n.sizes = counts(f, "ple.head_vocab_sizes", n.heads());
    const gguf::TensorInfo* table = f.find_tensor(kTable);
    if (table == nullptr) {
        fail(kArch, ": the file has no ", kTable,
             " (the n-gram table: a split model's last part, which must be beside "
             "its first)");
    }
    n.rows = table->rows();
    return n;
}

// The release's n-gram settings (config.json's) that make transformers derive the file's hash constants:
// ngram_vocab_size_base the first head's prime (every base from the prime before it on gives the same primes), and
// make_ngram_vocab_size_divisible_by the largest power of two that pads the heads' rows to the table's. Refuses by
// name constants transformers would not derive (another seed than its 1234, primes not consecutive, heads not side by
// side) and a table of another size.
struct NgramSettings {
    int64_t vocab_base = 0, divisible_by = 0;
};
NgramSettings ngram_settings(const Ngram& n, int64_t vocab) {
    NgramSettings s;
    s.vocab_base = n.sizes.front();
    s.divisible_by = n.rows & -n.rows;  // the largest power of two dividing the rows
    qwen3_5::Ngram cfg;
    cfg.layer = n.layer;
    cfg.size = n.size;
    cfg.heads_per_ngram = n.heads_per_ngram;
    cfg.embed_dim = n.width();
    cfg.conv_kernel = n.kernel;
    cfg.vocab_base = s.vocab_base;
    cfg.divisible_by = s.divisible_by;
    cfg.shards = 1;
    cfg.eos = n.eos;
    const qwen3_5::NgramHash hash(cfg, vocab);
    const auto check = [](const std::vector<int64_t>& file, const std::vector<int64_t>& derived, std::string_view rest,
                          std::string_view what) {
        if (file != derived) {
            fail(kArch, ": ", key(rest), " ", dims_to_string(file), " are not ", what, " transformers derives (",
                 dims_to_string(derived), "): the n-gram hashing would not be the model's");
        }
    };
    check(n.multipliers, hash.multipliers(), "ple.layer_multipliers",
          str_cat("the multipliers for seed ", cfg.seed, " and ", vocab, " tokens"));
    check(n.sizes, hash.head_sizes(), "ple.head_vocab_sizes", str_cat("the primes from ", s.vocab_base, " on"));
    check(n.offsets, hash.head_offsets(), "ple.head_offsets", "the heads' first rows side by side");
    if (hash.rows() != n.rows) {
        fail(kArch, ": ", kTable, " has ", n.rows, " rows; the n-gram heads hold ", n.offsets.back() + n.sizes.back(),
             ", which transformers pads to a multiple of a power of two");
    }
    return s;
}

Model read_model(const gguf::File& f) {
    refuse_unknown_keys(f, kArch, kKeys);
    if (const gguf::Value* s = f.find(key("rope.scaling.type")); s != nullptr && s->as_string() != "none") {
        fail(kArch, ": ", key("rope.scaling.type"), " '", s->as_string(), "' is not supported (supported: none)");
    }
    const gguf::TensorInfo* embed = f.find_tensor("token_embd.weight");
    if (embed == nullptr) fail(kArch, ": the file has no token_embd.weight");
    Model m;
    m.vocab = embed->rows();
    m.hidden = positive_of(f, "embedding_length");
    if (const gguf::Value* v = f.find(key("vocab_size")); v != nullptr && v->as_int() != m.vocab) {
        fail(kArch, ": vocab_size ", v->as_int(), " differs from token_embd.weight's ", m.vocab, " rows");
    }
    if (f.get("tokenizer.ggml.tokens").size() > static_cast<uint64_t>(m.vocab)) {
        fail(kArch, ": the tokenizer has ", f.get("tokenizer.ggml.tokens").size(), " tokens for ", m.vocab,
             " embedding rows");
    }
    if (f.find(key("expert_count")) == nullptr) {
        fail(kArch, ": the file has no ", key("expert_count"), ": a Qwen4 without experts is not supported");
    }
    m.experts = positive_of(f, "expert_count");
    m.experts_used = positive_of(f, "expert_used_count");
    m.expert_ffn = positive_of(f, "expert_feed_forward_length");
    m.shared_ffn = positive_of(f, "expert_shared_feed_forward_length");
    if (m.experts_used > m.experts) fail(kArch, ": expert_used_count ", m.experts_used, " of ", m.experts, " experts");
    m.heads = positive_of(f, "attention.head_count");
    m.kv_heads = positive_of(f, "attention.head_count_kv");
    m.head_dim = positive_of(f, "attention.key_length");
    if (f.get_int(key("attention.value_length")) != m.head_dim) {
        fail(kArch, ": attention.value_length ", f.get_int(key("attention.value_length")), " differs from key_length ",
             m.head_dim);
    }
    m.key_heads = positive_of(f, "ssm.group_count");
    m.value_heads = positive_of(f, "ssm.time_step_rank");
    m.key_dim = positive_of(f, "ssm.state_size");
    m.conv_kernel = positive_of(f, "ssm.conv_kernel");
    const int64_t inner = positive_of(f, "ssm.inner_size");
    if (inner % m.value_heads != 0 || m.value_heads % m.key_heads != 0) {
        fail(kArch, ": ssm.inner_size ", inner, ", time_step_rank ", m.value_heads, " and group_count ", m.key_heads,
             " are not whole value heads per key head");
    }
    m.value_dim = inner / m.value_heads;
    m.streams = positive_of(f, "hyper_connection.count");
    m.rank = positive_of(f, "hyper_connection.low_rank");
    if (m.streams < 2) fail(kArch, ": hyper_connection.count ", m.streams, " (a gated residual has 2 streams or more)");
    m.index_heads = positive_of(f, "attention.indexer.head_count");
    m.index_dim = positive_of(f, "attention.indexer.key_length");
    m.budget = positive_of(f, "attention.indexer.top_k");

    const int64_t blocks = positive_of(f, "block_count");
    m.mtp = f.find(key("nextn_predict_layers")) ? f.get_int(key("nextn_predict_layers")) : 0;
    if (m.mtp != 0 && m.mtp != 1) fail(kArch, ": nextn_predict_layers ", m.mtp, " (an MTP head is one layer)");
    m.layers = blocks - m.mtp;
    if (m.layers < 1) fail(kArch, ": block_count ", blocks, " with nextn_predict_layers ", m.mtp);
    // Which layers are linear attention: the file's list, or every one but each full_attention_interval-th.
    m.linear.resize(static_cast<size_t>(m.layers));
    if (const gguf::Value* r = f.find(key("attention.recurrent_layers"))) {
        const std::vector<bool> list = r->bools();
        if (static_cast<int64_t>(list.size()) != blocks) {
            fail(kArch, ": attention.recurrent_layers has ", list.size(), " entries for ", blocks, " blocks");
        }
        for (int64_t i = 0; i < blocks; ++i) {
            if (i < m.layers) {
                m.linear[static_cast<size_t>(i)] = list[static_cast<size_t>(i)];
            } else if (list[static_cast<size_t>(i)]) {
                fail(kArch, ": attention.recurrent_layers marks MTP block ", i, " recurrent");
            }
        }
    } else {
        const int64_t interval = f.find(key("full_attention_interval")) ? positive_of(f, "full_attention_interval") : 4;
        for (int64_t i = 0; i < m.layers; ++i)
            m.linear[static_cast<size_t>(i)] = (i + 1) % interval != 0;
    }
    // Sparse attention's group of keys (compress ratio): one for every full-attention block, the MTP head's included,
    // 0 for linear attention.
    const std::vector<int64_t> ratios = counts(f, "attention.compress_ratios", blocks);
    for (int64_t i = 0; i < blocks; ++i) {
        const bool linear = i < m.layers && m.linear[static_cast<size_t>(i)];
        const int64_t r = ratios[static_cast<size_t>(i)];
        if (linear != (r == 0) || (r != 0 && m.group != 0 && r != m.group)) {
            fail(kArch, ": attention.compress_ratios ", dims_to_string(ratios), " is not one ratio for every ",
                 "full-attention block and 0 for linear attention");
        }
        if (r != 0) m.group = r;
    }
    if (m.group < 2 || m.budget % m.group != 0) {
        fail(kArch, ": attention.indexer.top_k ", m.budget, " is not a whole number of groups of ", m.group,
             " (compress_ratios; a group of 2 or more)");
    }
    m.ngram = read_ngram(f, m);
    return m;
}

// A gated residual's tensors under `P` (".../attn_hyper_connection."), stored as `hc` ("hc_attn"): its norm, its up
// projection, and its down and inject projections, merged as the converter writes them or apart.
void add_residual(Entries& e, const Model& m, const std::string& hc, const std::string& P) {
    const int64_t w = m.streams_width();
    const Piece down{P + "input_mix_weight_down.weight", {m.rank, w}};
    const Piece inject{P + "block_inject_weight.weight", {m.streams, w}};
    e[hc + "_norm.weight"] = one({w}, P + "hc_norm.weight", &kNorm);
    e[hc + "_up.weight"] = one({w, m.rank}, P + "input_mix_weight_up.weight");
    e[hc + "_down_inject.weight"] = Entry{{m.rank + m.streams, w}, {down, inject}};
    e[hc + "_down.weight"] = Entry{down.shape, {down}};
    e[hc + "_inject.weight"] = Entry{inject.shape, {inject}};
}

// A layer's mixture of experts under `M` (".../mlp."): the router, the banks with gate and up apart, the gated shared
// expert.
void add_experts(Entries& e, const Model& m, const std::string& M) {
    e["ffn_gate_inp.weight"] = one({m.experts, m.hidden}, M + "gate.weight");
    e["ffn_gate_exps.weight"] = one({m.experts, m.expert_ffn, m.hidden}, M + "experts.gate_proj");
    e["ffn_up_exps.weight"] = one({m.experts, m.expert_ffn, m.hidden}, M + "experts.up_proj");
    e["ffn_down_exps.weight"] = one({m.experts, m.hidden, m.expert_ffn}, M + "experts.down_proj");
    e["ffn_gate_shexp.weight"] = one({m.shared_ffn, m.hidden}, M + "shared_expert.gate_proj.weight");
    e["ffn_up_shexp.weight"] = one({m.shared_ffn, m.hidden}, M + "shared_expert.up_proj.weight");
    e["ffn_down_shexp.weight"] = one({m.hidden, m.shared_ffn}, M + "shared_expert.down_proj.weight");
    e["ffn_gate_inp_shexp.weight"] = one({1, m.hidden}, M + "shared_expert_gate.weight");
}

// A layer of either kind under `L`: its two gated residuals and its experts.
Entries layer_common(const Model& m, const std::string& L) {
    Entries e;
    add_residual(e, m, "hc_attn", L + "attn_hyper_connection.");
    add_residual(e, m, "hc_ffn", L + "mlp_hyper_connection.");
    add_experts(e, m, L + "mlp.");
    return e;
}

// Gated full attention with its indexer: q_proj holds each head's query and output gate.
Entries full_attention_layer(const Model& m, const std::string& L) {
    Entries e = layer_common(m, L);
    const std::string A = L + "self_attn.", I = A + "indexer.";
    e["attn_q.weight"] = one({2 * m.heads * m.head_dim, m.hidden}, A + "q_proj.weight");
    e["attn_k.weight"] = one({m.kv_heads * m.head_dim, m.hidden}, A + "k_proj.weight");
    e["attn_v.weight"] = one({m.kv_heads * m.head_dim, m.hidden}, A + "v_proj.weight");
    e["attn_output.weight"] = one({m.hidden, m.heads * m.head_dim}, A + "o_proj.weight");
    e["attn_q_norm.weight"] = one({m.head_dim}, A + "q_norm.weight", &kNorm);
    e["attn_k_norm.weight"] = one({m.head_dim}, A + "k_norm.weight", &kNorm);
    e["indexer.q_proj.weight"] = one({m.index_heads * m.index_dim, m.hidden}, I + "index_q_proj.weight");
    e["indexer.k_proj.weight"] = one({m.index_dim, m.hidden}, I + "index_k_proj.weight");
    e["indexer.q_norm.weight"] = one({m.index_dim}, I + "q_layernorm.weight", &kNorm);
    e["indexer.k_norm.weight"] = one({m.index_dim}, I + "k_layernorm.weight", &kNorm);
    return e;
}

// Gated DeltaNet; in_proj_qkv / in_proj_z and in_proj_b / in_proj_a merged as the converter writes them, or apart.
Entries linear_attention_layer(const Model& m, const std::string& L) {
    Entries e = layer_common(m, L);
    const std::string A = L + "linear_attn.";
    const Piece qkv{A + "in_proj_qkv.weight", {m.conv_width(), m.hidden}};
    const Piece z{A + "in_proj_z.weight", {m.value_width(), m.hidden}};
    const Piece b{A + "in_proj_b.weight", {m.value_heads, m.hidden}};
    const Piece a{A + "in_proj_a.weight", {m.value_heads, m.hidden}};
    e["attn_qkv_gate.weight"] = Entry{{m.conv_width() + m.value_width(), m.hidden}, {qkv, z}};
    e["attn_qkv.weight"] = Entry{qkv.shape, {qkv}};
    e["attn_gate.weight"] = Entry{z.shape, {z}};
    e["ssm_beta_alpha.weight"] = Entry{{2 * m.value_heads, m.hidden}, {b, a}};
    e["ssm_beta.weight"] = Entry{b.shape, {b}};
    e["ssm_alpha.weight"] = Entry{a.shape, {a}};
    e["ssm_a"] = one({m.value_heads}, A + "A_log", &kALog);
    e["ssm_dt.bias"] = one({m.value_heads}, A + "dt_bias");
    e["ssm_conv1d.weight"] =
        Entry{{m.conv_width(), m.conv_kernel}, {Piece{A + "conv1d.weight", {m.conv_width(), 1, m.conv_kernel}}}};
    e["ssm_norm.weight"] = one({m.value_dim}, A + "norm.weight");
    e["ssm_out.weight"] = one({m.hidden, m.value_width()}, A + "out_proj.weight");
    return e;
}

// The n-gram embedding's projections, norms and convolution under `L`.
void add_ngram(Entries& e, const Model& m, const std::string& L) {
    const std::string P = L + "ple.";
    const int64_t w = m.streams_width(), k = m.ngram.kernel;
    e["ple_key.weight"] = one({w, m.ngram.width()}, P + "key_proj.weight");
    e["ple_value.weight"] = one({m.hidden, m.ngram.width()}, P + "value_proj.weight");
    e["ple_norm_key.weight"] = one({w}, P + "norm_key.weight", &kNorm);
    e["ple_norm_query.weight"] = one({w}, P + "norm_query.weight", &kNorm);
    e["ple_norm_conv.weight"] = one({w}, P + "norm_conv.weight", &kNorm);
    e["ple_conv1d.weight"] = Entry{{w, k}, {Piece{P + "conv1d.weight", {w, 1, k}}}};
}

// The MTP head (block m.layers): a full-attention layer, its input projection and norms, and its own final mix.
Entries mtp_layer(const Model& m) {
    Entries e = full_attention_layer(m, "mtp.layers.0.");
    const int64_t w = m.streams_width();
    e["nextn.eh_proj.weight"] = one({m.hidden, 2 * m.hidden}, "mtp.fc.weight");
    e["nextn.enorm.weight"] = one({m.hidden}, "mtp.pre_fc_norm_embedding.weight", &kNorm);
    e["nextn.hnorm.weight"] = one({w}, "mtp.pre_fc_norm_hidden.weight", &kNorm);
    e["nextn.hc_head_norm.weight"] = one({w}, "mtp.hyper_connection_mixer.hc_norm.weight", &kNorm);
    e["nextn.hc_head_down.weight"] = one({m.rank, w}, "mtp.hyper_connection_mixer.input_mix_weight_down.weight");
    e["nextn.hc_head_up.weight"] = one({w, m.rank}, "mtp.hyper_connection_mixer.input_mix_weight_up.weight");
    return e;
}

// The table's pack tensor: one shard, which NgramTable reads whole.
std::string table_name(const Model& m) {
    return str_cat(kPrefix, "layers.", m.ngram.layer, ".ple.ple_embedding.ngram_embedding.weight");
}

Layout layout(const Model& m) {
    Layout l;
    const int64_t w = m.streams_width();
    const std::string mixer = kPrefix + "hyper_connection_mixer.";
    l.top["token_embd.weight"] = one({m.vocab, m.hidden}, kPrefix + "embed_tokens.weight");
    l.top["output.weight"] = one({m.vocab, m.hidden}, "lm_head.weight");
    l.top["output.weight"].optional = true;
    l.top["output_hc_norm.weight"] = one({w}, mixer + "hc_norm.weight", &kNorm);
    l.top["output_hc_down.weight"] = one({m.rank, w}, mixer + "input_mix_weight_down.weight");
    l.top["output_hc_up.weight"] = one({w, m.rank}, mixer + "input_mix_weight_up.weight");
    if (m.ngram.layer >= 0) l.top[std::string(kTable)] = one({m.ngram.rows, m.ngram.head_dim}, table_name(m));
    l.blocks.resize(static_cast<size_t>(m.layers + m.mtp));
    for (int64_t i = 0; i < m.layers; ++i) {
        const std::string L = kPrefix + "layers." + std::to_string(i) + ".";
        Entries& e = l.blocks[static_cast<size_t>(i)];
        e = m.linear[static_cast<size_t>(i)] ? linear_attention_layer(m, L) : full_attention_layer(m, L);
        if (i == m.ngram.layer) add_ngram(e, m, L);
    }
    if (m.mtp == 1) l.blocks.back() = mtp_layer(m);
    l.block_kind = [m](int64_t i) -> std::string {
        if (i >= m.layers) return "the MTP head";
        const std::string kind = m.linear[static_cast<size_t>(i)] ? "linear attention" : "full attention";
        return i == m.ngram.layer ? kind + " with the n-gram embedding" : kind;
    };
    return l;
}

nlohmann::ordered_json config(const gguf::File& f, const Model& m) {
    nlohmann::ordered_json t;
    t["model_type"] = "qwen4_moe_text";
    t["vocab_size"] = m.vocab;
    t["hidden_size"] = m.hidden;
    t["num_hidden_layers"] = m.layers;
    nlohmann::ordered_json types = nlohmann::ordered_json::array();
    for (const bool l : m.linear)
        types.push_back(l ? "linear_attention" : "full_attention");
    t["layer_types"] = std::move(types);
    if (f.find(key("full_attention_interval"))) {
        t["full_attention_interval"] = f.get_int(key("full_attention_interval"));
    }
    t["num_attention_heads"] = m.heads;
    t["num_key_value_heads"] = m.kv_heads;
    t["head_dim"] = m.head_dim;
    t["attention_bias"] = false;
    t["hidden_act"] = "silu";
    t["output_gate_type"] = "sigmoid";
    t["linear_num_key_heads"] = m.key_heads;
    t["linear_num_value_heads"] = m.value_heads;
    t["linear_key_head_dim"] = m.key_dim;
    t["linear_value_head_dim"] = m.value_dim;
    t["linear_conv_kernel_dim"] = m.conv_kernel;
    t["linear_value_head_order"] = "tiled";
    t["mamba_ssm_dtype"] = "float32";
    t["num_experts"] = m.experts;
    t["num_experts_per_tok"] = m.experts_used;
    t["moe_intermediate_size"] = m.expert_ffn;
    t["shared_expert_intermediate_size"] = m.shared_ffn;
    t["rms_norm_eps"] = config_number(f.get(key("attention.layer_norm_rms_epsilon")));
    t["max_position_embeddings"] = positive_of(f, "context_length");
    const int64_t rotary = f.find(key("rope.dimension_count")) ? positive_of(f, "rope.dimension_count") : m.head_dim;
    if (rotary > m.head_dim || rotary % 2 != 0) {
        fail(kArch, ": rope.dimension_count ", rotary, " does not fit head_dim ", m.head_dim);
    }
    nlohmann::ordered_json rope;
    rope["rope_type"] = "default";
    rope["rope_theta"] = config_number(f.get(key("rope.freq_base")));
    rope["partial_rotary_factor"] = static_cast<double>(rotary) / static_cast<double>(m.head_dim);
    if (const gguf::Value* s = f.find(key("rope.dimension_sections"))) {
        std::vector<int64_t> sections = s->ints();
        while (sections.size() > 3 && sections.back() == 0)
            sections.pop_back();
        rope["mrope_section"] = sections;
        rope["mrope_interleaved"] = true;
    }
    t["rope_parameters"] = std::move(rope);
    t["hc_count"] = m.streams;
    t["hc_lowrank"] = m.rank;
    t["indexer_n_heads"] = m.index_heads;
    t["indexer_kv_heads"] = 1;
    t["indexer_head_dim"] = m.index_dim;
    t["indexer_budget"] = m.budget;
    t["indexer_compress_ratio"] = m.group;
    if (m.ngram.layer >= 0) {
        const NgramSettings s = ngram_settings(m.ngram, m.vocab);
        t["ple_layer_ids"] = nlohmann::ordered_json::array({m.ngram.layer + 1});  // one-indexed
        t["ple_embed_dim"] = m.ngram.width();
        t["ple_conv_kernel_size"] = m.ngram.kernel;
        t["ngram_size"] = m.ngram.size;
        t["heads_per_ngram"] = m.ngram.heads_per_ngram;
        t["ngram_vocab_size_base"] = s.vocab_base;
        t["make_ngram_vocab_size_divisible_by"] = s.divisible_by;
        t["split_ngram_parts"] = 1;
        t["eos_token_id"] = m.ngram.eos;
    }
    t["mtp_num_hidden_layers"] = m.mtp;
    t["mtp_use_dedicated_embeddings"] = false;
    t["tie_word_embeddings"] = f.find_tensor("output.weight") == nullptr;

    nlohmann::ordered_json c;
    c["architectures"] = nlohmann::ordered_json::array({"Qwen4MoeForConditionalGeneration"});
    c["model_type"] = "qwen4_moe";
    if (m.ngram.image_token >= 0) c["image_token_id"] = m.ngram.image_token;
    c["text_config"] = std::move(t);
    c["tie_word_embeddings"] = f.find_tensor("output.weight") == nullptr;
    return c;
}

// The release's int64 buffers beside its table.
void add_hash_buffers(ImportPlan& p, const Model& m) {
    const std::string E = str_cat(kPrefix, "layers.", m.ngram.layer, ".ple.ple_embedding.");
    for (const auto& [name, values] :
         {std::pair{"layer_multipliers", &m.ngram.multipliers}, std::pair{"ngram_heads_vocab_sizes", &m.ngram.sizes},
          std::pair{"ngram_heads_offsets", &m.ngram.offsets}}) {
        p.made.emplace_back(E + name,
                            HostTensor::from_vector(DType::I64, {static_cast<int64_t>(values->size())}, *values));
    }
}

class Qwen4Exp final : public Architecture {
public:
    std::string_view name() const override { return kArch; }

    ImportPlan plan(const gguf::File& f) const override {
        const Model m = read_model(f);
        ImportPlan p;
        p.config = config(f, m);
        map_tensors(f, kArch, layout(m), p);
        if (m.ngram.layer >= 0) add_hash_buffers(p, m);
        return p;
    }

    bool reads_projector() const override { return true; }

    // The tower's tensors under the release's names, its vision_config and the image token beside the text config.
    void add_projector(ImportPlan& p, const gguf::File& f, const gguf::File& projector) const override {
        Qwen3VisionTower tower = add_qwen3_vision_tower(p, projector, kArch, positive_of(f, "embedding_length"),
                                                        "qwen4_moe_vision", "Qwen4VLProcessor");
        const int32_t image = token_id(f, kArch, "<|image_pad|>");
        if (p.config.contains("image_token_id") && p.config.at("image_token_id").get<int64_t>() != image) {
            fail(kArch, ": ", key("ple.image_token_id"), " ", p.config.at("image_token_id").get<int64_t>(),
                 " is not <|image_pad|> (", image, "), the image token of --mmproj's tower");
        }
        p.config["image_token_id"] = image;
        p.config["vision_config"] = std::move(tower.config);
        p.files["preprocessor_config.json"] = std::move(tower.preprocessor);
    }

    // `table`: a file of the n-gram table alone (unsloth's engram/ files: no metadata but the split numbering), of
    // the model's table's shape.
    void replace_table(ImportPlan& p, const gguf::File& f, const gguf::File& table) const override {
        const std::string named = table.path().filename().string();
        const gguf::TensorInfo* ours = f.find_tensor(kTable);
        if (ours == nullptr) fail(kArch, ": --ple: the model has no n-gram table (", kTable, ") to replace");
        if (table.tensors().size() != 1 || table.tensors().front().name != kTable) {
            fail(kArch, ": --ple: '", named, "' holds ", table.tensors().size(), " tensors (the first '",
                 table.tensors().empty() ? std::string() : table.tensors().front().name, "'); a table's file holds ",
                 kTable, " alone");
        }
        if (const gguf::Value* a = table.find("general.architecture"); a != nullptr && a->as_string() != kArch) {
            fail(kArch, ": --ple: '", named, "' is general.architecture '", a->as_string(), "'");
        }
        const gguf::TensorInfo& theirs = table.tensors().front();
        if (theirs.shape() != ours->shape()) {
            fail(kArch, ": --ple: '", named, "' holds a table of shape ", dims_to_string(theirs.shape()),
                 "; the model's is ", dims_to_string(ours->shape()), ": another model's");
        }
        const auto it =
            std::find_if(p.tensors.begin(), p.tensors.end(), [&](const PackTensor& t) { return t.source == ours; });
        XS_CHECK(it != p.tensors.end(), kArch, ": the plan has no tensor from ", kTable);
        it->source = &theirs;
        p.left_out.push_back(ours);
        p.left_out_why = str_cat("the model's own n-gram table: --ple's, ", theirs.type_name(), ", replaces it");
    }
};

}  // namespace

const Architecture& qwen4exp() {
    static const Qwen4Exp arch;
    return arch;
}

}  // namespace xs::gguf_import

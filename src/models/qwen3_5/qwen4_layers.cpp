// Qwen4's layers (transformers models/qwen4_moe/modeling_qwen4_moe.py; docs/decisions/0045): the Qwen3.5 MoE decoder's
// branches inside the gated residual's streams (Qwen4MoeTextGatedResidual, Qwen4MoeTextDecoderLayer), the n-gram
// embedding before one layer (Qwen4MoeTextPLELayer), the final mix (Qwen4MoeTextModel.hyper_connection_mixer), and the
// MTP head (llama.cpp's src/models/qwen4exp.cpp, graph_mtp; transformers has none).

#include <cmath>
#include <cstring>

#include "models/qwen3_5/qwen3_5_decoder.h"
#include "util/error.h"

namespace xs::qwen3_5 {

using graph::Graph;
using graph::kT;
using graph::Value;

std::vector<Value> Decoder::residual_layers(Graph& g, const Inputs& in, Value h, const Rope& rope,
                                            Attention attention) const {
    const int64_t streams = cfg_.residual.streams, hidden = cfg_.hidden_size;
    XS_CHECK(cfg_.ngram.layer < 0 || in.ngram_rows.valid(), "qwen3_5: the n-gram embedding's rows are not an input");
    // The embedding enters every stream.
    Value r = g.concat(std::vector<Value>(static_cast<size_t>(streams), g.reshape(h, {kT, 1, hidden})), 1);
    std::vector<Value> after;
    for (int64_t i = 0; i < cfg_.num_layers; ++i) {
        const std::string label = "layers." + std::to_string(i);
        const std::string L = prefix_ + label + ".";
        Graph::Scope s(g, label);
        if (i == cfg_.ngram.layer) r = g.add(r, ngram(g, L, label, r, in.ngram_rows));
        r = residual_layer(g, L, label, cfg_.layer_kinds[static_cast<size_t>(i)], r, in.pos, rope, attention);
        after.push_back(r);
    }
    return after;
}

Value Decoder::residual_layer(Graph& g, const std::string& L, const std::string& label, LayerKind kind, Value r,
                              Value pos, const Rope& rope, Attention attention) const {
    r = residual_branch(g, L + "attn_hyper_connection.", r,
                        [&](Value x) { return mixer(g, L, label, kind, x, pos, rope, attention); });
    return residual_branch(g, L + "mlp_hyper_connection.", r, [&](Value x) { return mlp(g, L, x); });
}

Value Decoder::residual_mix(Graph& g, const std::string& P, Value r) const {
    Graph::Scope s(g, "hyper_connection_mixer");
    return residual_read(g, P, r).x;
}

// graph_mtp: h_norm = build_norm(h, nextn.hnorm) over all streams * hidden values of a row (llama.cpp #33778, as
// vLLM's and SGLang's heads), then split into streams; e_norm = build_norm(embedding, nextn.enorm) repeated over the
// streams; res_hc = eh_proj(concat(e_norm, h_norm_s)); then the block's two gated-residual branches. Every norm
// zero-centered, as the checkpoint stores them (the converter writes 1 + w).
Value Decoder::mtp_streams(Graph& g, Value embedded, Value hidden, Value pos, const Rope& rope) const {
    const int64_t streams = cfg_.residual.streams, width = cfg_.hidden_size;
    XS_CHECK(g.type(hidden).shape.back() == streams * width, "qwen4: the MTP head reads ", streams, " streams of ",
             width, ", given rows of ", g.type(hidden).shape.back());
    const Value e = norm(g, embedded, "mtp.pre_fc_norm_embedding.weight");
    const Value h = g.reshape(norm(g, hidden, "mtp.pre_fc_norm_hidden.weight"), {kT, streams, width});
    // Its input projection: fc_embedding and fc_hidden (the release's), or both as the columns of one, mtp.fc (a GGUF
    // import's: a block format is not cut into columns).
    const bool joined = weights_.contains("mtp.fc.weight");
    const bool apart = weights_.contains("mtp.fc_embedding.weight") || weights_.contains("mtp.fc_hidden.weight");
    if (joined == apart) {
        fail("qwen4: the MTP head has ",
             joined ? "mtp.fc beside mtp.fc_embedding or mtp.fc_hidden"
                    : "no mtp.fc, mtp.fc_embedding or mtp.fc_hidden",
             ": its input projection comes apart (fc_embedding and fc_hidden) or joined (fc)");
    }
    const auto projection = [&](const std::string& name, int64_t in) {
        const Value w = weight(g, name);
        XS_CHECK(g.type(w).shape == (Dims{width, in}), "qwen4: ", name, " has shape ", dims_to_string(g.type(w).shape),
                 ", expected [", width, ", ", in, "]");
        return w;
    };
    Value x;
    if (joined) {
        const Value each = g.concat(std::vector<Value>(static_cast<size_t>(streams), g.reshape(e, {kT, 1, width})), 1);
        x = g.matmul(g.concat({each, h}, 2), projection("mtp.fc.weight", 2 * width));
    } else {
        const Value from_e = g.matmul(e, projection("mtp.fc_embedding.weight", width));
        x = g.add(g.matmul(h, projection("mtp.fc_hidden.weight", width)), g.reshape(from_e, {kT, 1, width}));
    }
    Graph::Scope s(g, "mtp.layers.0");
    return residual_layer(g, "mtp.layers.0.", "mtp.layers.0", LayerKind::Full, x, pos, rope);
}

// Qwen4MoeTextRMSNorm with group_size hidden: each stream normed alone, x * rsqrt(mean(x^2) + eps) * (1 + w).
Value Decoder::norm_streams(Graph& g, Value r, const std::string& name) const {
    const int64_t streams = cfg_.residual.streams, hidden = cfg_.hidden_size;
    const HostTensor w = blocks::float_values(weights_, name);
    XS_CHECK(w.numel() == streams * hidden, "qwen3_5: ", name, " has ", w.numel(), " values for ", streams,
             " streams of ", hidden);
    HostTensor scale(DType::F32, {streams, hidden});
    for (int64_t i = 0; i < w.numel(); ++i)
        scale.data<float>()[i] = 1.0f + w.data<float>()[i];
    return g.rms_norm(r, g.constant(std::move(scale)), eps());
}

// Qwen4MoeTextGatedResidual's read: the weights sigmoid(up(silu(down(normed) / streams))) [T, streams * hidden], and
// the mean over the streams of weight times normed stream.
Decoder::ResidualRead Decoder::residual_read(Graph& g, const std::string& P, Value r) const {
    const int64_t streams = cfg_.residual.streams, hidden = cfg_.hidden_size;
    const int64_t rows = g.type(r).shape[0];  // kT, or a step's last rows (a head's)
    const float inv = 1.0f / static_cast<float>(streams);
    ResidualRead out;
    out.normed = norm_streams(g, r, P + "hc_norm.weight");
    out.flat = g.reshape(out.normed, {rows, streams * hidden});
    const Value w = g.silu(g.scale(g.matmul(out.flat, weight(g, P + "input_mix_weight_down.weight")), inv));
    const Value u = g.matmul(w, weight(g, P + "input_mix_weight_up.weight"));
    out.x = g.gated_stream_read(g.reshape(u, {rows, streams, hidden}), out.normed, inv);
    return out;
}

template <typename Branch>
Value Decoder::residual_branch(Graph& g, const std::string& P, Value r, Branch branch) const {
    const int64_t streams = cfg_.residual.streams;
    const float inv = 1.0f / static_cast<float>(streams);
    const ResidualRead read = residual_read(g, P, r);
    const Value inject = g.matmul(read.flat, weight(g, P + "block_inject_weight.weight"));
    const Value y = branch(read.x);
    return g.gated_stream_write(r, inject, y, inv, 2.0f);
}

Value Decoder::sparse_attend(Graph& g, const std::string& L, const std::string& label, Value x, Value pos,
                             const Rope& rope, Value q, Value k, Value v) const {
    Graph::Scope s(g, "indexer");
    const Qsa& a = cfg_.qsa;
    const std::string I = L + "indexer.";
    const int64_t half = a.head_dim / 2;
    // The query rows and the key's: one projection (index_qk_proj, the release's), or two (index_q_proj and
    // index_k_proj, a GGUF import's, each in the format its file stores).
    const bool joined = weights_.contains(I + "index_qk_proj.weight");
    const bool apart = weights_.contains(I + "index_q_proj.weight") || weights_.contains(I + "index_k_proj.weight");
    if (joined == apart) {
        fail("qwen4: the indexer ", I, "* has ",
             joined ? "index_qk_proj beside index_q_proj or index_k_proj"
                    : "no index_qk_proj, index_q_proj or index_k_proj",
             ": its projection comes joined (index_qk_proj) or apart (index_q_proj and index_k_proj)");
    }
    Value iq, ik;
    if (joined) {
        const Value qk = g.matmul(x, weight(g, I + "index_qk_proj.weight"));
        XS_CHECK(g.type(qk).shape.back() == (a.heads + 1) * a.head_dim, "qwen4: ", I, "index_qk_proj gives ",
                 g.type(qk).shape.back(), " values, expected ", (a.heads + 1) * a.head_dim);
        iq = g.slice(qk, 1, 0, a.heads * a.head_dim);
        ik = g.slice(qk, 1, a.heads * a.head_dim, (a.heads + 1) * a.head_dim);
    } else {
        iq = g.matmul(x, weight(g, I + "index_q_proj.weight"));
        ik = g.matmul(x, weight(g, I + "index_k_proj.weight"));
        XS_CHECK(g.type(iq).shape.back() == a.heads * a.head_dim && g.type(ik).shape.back() == a.head_dim, "qwen4: ",
                 I, "index_q_proj and index_k_proj give ", g.type(iq).shape.back(), " and ", g.type(ik).shape.back(),
                 " values, expected ", a.heads * a.head_dim, " and ", a.head_dim);
    }
    iq = g.reshape(iq, {kT, a.heads, a.head_dim});
    iq = g.rope(norm(g, iq, I + "q_layernorm.weight"), pos, rope.freq, cfg_.rotary_dim, rope.axes);
    // The raw keys in a slot of their own, a key's halves as its keys and its values (nothing of a slot wasted).
    const auto keys =
        g.kv_cache(g.add_kv_slot(1, half, 0, label + ".indexer"), g.reshape(g.slice(ik, 1, 0, half), {kT, 1, half}),
                   g.reshape(g.slice(ik, 1, half, a.head_dim), {kT, 1, half}));
    HostTensor key_norm = blocks::float_values(weights_, I + "k_layernorm.weight");
    XS_CHECK(key_norm.numel() == a.head_dim, "qwen4: ", I, "k_layernorm.weight has ", key_norm.numel(), " values");
    for (int64_t i = 0; i < key_norm.numel(); ++i)
        key_norm.data<float>()[i] += 1.0f;  // zero-centered
    graph::SparseAttentionAttrs attrs;
    attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg_.head_dim)));
    attrs.budget = a.budget;
    attrs.group = a.group;
    attrs.eps = eps();
    attrs.rotary_dim = cfg_.rotary_dim;
    const Value key_norm_value = g.constant(std::move(key_norm));
    if (!rope.rows.valid()) {
        return g.sparse_attention(q, k, v, iq, keys.first, keys.second, key_norm_value, rope.freq, attrs);
    }
    // Positions on three axes (an image's rows among the tokens): each row's kept beside its keys, so a group's key
    // rotates at its first row's, as transformers keeps the group's first cos and sin.
    const Value at = g.kv_cache(g.add_kv_slot(1, 3, 0, label + ".indexer_at"), rope.rows, rope.rows).first;
    return g.sparse_attention(q, k, v, iq, keys.first, keys.second, key_norm_value, rope.freq, attrs, at, rope.axes);
}

// Qwen4MoeTextPLELayer: a value and a key per stream from the rows; each stream's gate is the signed square root of its
// normed key and normed stream's dot product over sqrt(hidden); the gated value plus a dilated causal depthwise
// convolution (SiLU) of it normed.
Value Decoder::ngram(Graph& g, const std::string& L, const std::string& label, Value r, Value rows) const {
    Graph::Scope s(g, "ple");
    const Ngram& n = cfg_.ngram;
    const int64_t streams = cfg_.residual.streams, hidden = cfg_.hidden_size;
    const std::string P = L + "ple.";
    const Value key = norm_streams(
        g, g.reshape(g.matmul(rows, weight(g, P + "key_proj.weight")), {kT, streams, hidden}), P + "norm_key.weight");
    const Value value = g.matmul(rows, weight(g, P + "value_proj.weight"));
    const Value query = norm_streams(g, r, P + "norm_query.weight");
    Value gate = g.scale(g.reduce_sum(g.mul(key, query), 2), static_cast<float>(1.0 / std::sqrt(double(hidden))));
    gate = g.signed_sqrt(gate, 1e-6f);
    const Value gated = g.mul(g.reshape(g.sigmoid(gate), {kT, streams, 1}), g.reshape(value, {kT, 1, hidden}));
    const Value normed = norm_streams(g, gated, P + "norm_conv.weight");

    // Taps `size` apart (the conv's dilation): one causal conv over (kernel - 1) * size + 1 taps, the others zero.
    const int64_t channels = streams * hidden, taps = (n.conv_kernel - 1) * n.size + 1;
    const HostTensor w = blocks::float_values(weights_, P + "conv1d.weight");
    XS_CHECK(w.shape() == (Dims{channels, 1, n.conv_kernel}), "qwen3_5: ", P, "conv1d.weight has shape ",
             dims_to_string(w.shape()), ", expected [", channels, ", 1, ", n.conv_kernel, "]");
    HostTensor dilated(DType::F32, {channels, taps});
    std::memset(dilated.raw(), 0, dilated.nbytes());
    for (int64_t c = 0; c < channels; ++c) {
        for (int64_t k = 0; k < n.conv_kernel; ++k) {
            dilated.data<float>()[c * taps + k * n.size] = w.data<float>()[c * n.conv_kernel + k];
        }
    }
    const int slot = g.add_conv_slot(channels, taps, label + ".ple");
    const Value conv = g.silu(g.causal_conv(slot, g.reshape(normed, {kT, channels}), g.constant(std::move(dilated))));
    return g.add(gated, g.reshape(conv, {kT, streams, hidden}));
}

}  // namespace xs::qwen3_5

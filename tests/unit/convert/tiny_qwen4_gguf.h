#pragma once

// A tiny qwen4exp GGUF written the way llama.cpp's converter writes one (conversion/qwen4exp.py, Qwen4ExpTextModel on
// Qwen3.5's classes): four layers inside gated residuals of four streams (three of linear attention, the second with
// the n-gram embedding before it, then full attention with its indexer), experts in every layer, an MTP block, the
// n-gram table and its hash constants as metadata. GGUF names; every norm weight but linear attention's stored as
// 1 + w; A_log as ssm_a = -exp(A_log); the depthwise convolutions squeezed; linear attention's value heads tiled; a
// gated residual's down and inject rows as one tensor, as linear attention's [qkv; z] and [b; a] (layer 2 stores them
// apart, as a file of a pre-quantized checkpoint does); the indexer's projection as its query rows and its key rows,
// in two formats; the experts' gate and up banks apart; the MTP head's fc_embedding and fc_hidden as one tensor of
// their columns. Matrices Q8_0 and Q4_0, some BF16 and F16; the table Q8_0, the file's last tensor (unsloth's files
// hold it alone in their second part).
//
// And its twin: the release's layout of the checkpoint those bytes stand for (config.json with a text_config, the
// decoder under model.language_model., the table in two shards beside the hash constants' int64 buffers), every weight
// as the f32 values the file's blocks decode to, in the grouped order, with the norms and A_log computed back the way
// the import computes them.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "convert/tiny_gguf.h"
#include "io/gguf_test_util.h"
#include "io/safetensors_writer.h"
#include "models/qwen3_5/qwen4_ngram.h"

namespace xs::test {

struct TinyQwen4 {
    int64_t vocab = 288, hidden = 64, heads = 4, kv_heads = 2, head_dim = 32;
    int64_t lin_k_heads = 2, lin_v_heads = 4, lin_dim = 16, conv = 4;
    int64_t streams = 4, rank = 32;
    int64_t index_heads = 2, index_dim = 8, budget = 16, group = 4;
    int64_t experts = 8, top_k = 2, moe_ffn = 32, shared_ffn = 64;
    // The n-gram embedding before layer `ple_layer`: bigrams and trigrams, two heads each, rows of 32; heads of the
    // primes from 50 on (53 + 59 + 61 + 67 = 240 rows), padded to 256.
    int64_t ngram = 3, heads_per_ngram = 2, ple_dim = 32, ple_kernel = 4, ple_layer = 1;
    int64_t vocab_base = 50, divisible_by = 64, shards = 2;
    std::vector<std::string> layers{"linear_attention", "linear_attention", "linear_attention", "full_attention"};

    int64_t streams_width() const { return streams * hidden; }
    int64_t ple_width() const { return (ngram - 1) * heads_per_ngram * ple_dim; }
    qwen3_5::Ngram ngram_config() const {
        qwen3_5::Ngram n;
        n.layer = ple_layer;
        n.size = ngram;
        n.heads_per_ngram = heads_per_ngram;
        n.embed_dim = ple_width();
        n.conv_kernel = ple_kernel;
        n.vocab_base = vocab_base;
        n.divisible_by = divisible_by;
        n.shards = shards;
        n.eos = 265;
        return n;
    }
};

// The tiny tokenizer (tiny_gguf.h's vocabulary) as Qwen4's tokenizer-compat/tokenizer.json lays it out: no normalizer,
// ignore_merges.
inline nlohmann::json tiny_qwen4_tokenizer_json() {
    nlohmann::json t = tiny_tokenizer_json();
    t["normalizer"] = nullptr;
    t["model"]["ignore_merges"] = true;
    return t;
}

// The n-gram hashing's end of text (<|endoftext|>) and the image token (<|image_pad|>) of the tiny vocabulary.
inline int32_t tiny_qwen4_text_end() {
    return tiny_tokenizer_json()["added_tokens"][0]["id"];
}
inline int32_t tiny_qwen4_image_token() {
    return tiny_tokenizer_json()["added_tokens"][9]["id"];
}

inline std::string u64_array(const std::vector<int64_t>& v) {
    std::vector<uint64_t> u(v.begin(), v.end());
    return pod_bytes(u);
}

// Writes `dir`/twin (the checkpoint the file stands for) and returns the writer of the tiny qwen4exp GGUF; the test
// writes it, whole or in parts.
inline GgufWriter build_tiny_qwen4_gguf(const std::filesystem::path& dir, uint32_t seed, const TinyQwen4& m = {}) {
    namespace fs = std::filesystem;
    const int64_t h = m.hidden, w = m.streams_width(), hk = m.lin_k_heads, hv = m.lin_v_heads, dv = m.lin_dim;
    const int64_t key_width = hk * dv, value_width = hv * dv, conv_width = 2 * key_width + value_width;
    const auto layers = static_cast<int64_t>(m.layers.size());
    const qwen3_5::NgramHash hash(m.ngram_config(), m.vocab);

    GgufWriter g;
    g.string("general.architecture", "qwen4exp")
        .string("general.type", "model")
        .string("general.name", "Tiny Qwen4")
        .u32("general.file_type", 7)
        .u32("general.quantization_version", 2);
    const auto key = [](const char* rest) { return std::string("qwen4exp.") + rest; };
    std::vector<bool> recurrent;
    std::vector<int32_t> ratios;
    for (const std::string& kind : m.layers) {
        recurrent.push_back(kind == "linear_attention");
        ratios.push_back(kind == "linear_attention" ? 0 : static_cast<int32_t>(m.group));
    }
    recurrent.push_back(false);  // the MTP block
    ratios.push_back(static_cast<int32_t>(m.group));
    using T = gguf::ValueType;
    g.u32(key("block_count"), static_cast<uint32_t>(layers + 1))
        .u32(key("context_length"), 4096)
        .u32(key("embedding_length"), static_cast<uint32_t>(h))
        .u32(key("attention.head_count"), static_cast<uint32_t>(m.heads))
        .u32(key("attention.head_count_kv"), static_cast<uint32_t>(m.kv_heads))
        .i32s(key("rope.dimension_sections"), {11, 11, 10, 0})
        .f32(key("rope.freq_base"), 1e4f)
        .f32(key("attention.layer_norm_rms_epsilon"), 1e-6f)
        .u32(key("expert_count"), static_cast<uint32_t>(m.experts))
        .u32(key("expert_used_count"), static_cast<uint32_t>(m.top_k))
        .u32(key("attention.key_length"), static_cast<uint32_t>(m.head_dim))
        .u32(key("attention.value_length"), static_cast<uint32_t>(m.head_dim))
        .u32(key("expert_feed_forward_length"), static_cast<uint32_t>(m.moe_ffn))
        .u32(key("expert_shared_feed_forward_length"), static_cast<uint32_t>(m.shared_ffn))
        .u32(key("nextn_predict_layers"), 1)
        .u32(key("ssm.conv_kernel"), static_cast<uint32_t>(m.conv))
        .u32(key("ssm.state_size"), static_cast<uint32_t>(dv))
        .u32(key("ssm.group_count"), static_cast<uint32_t>(hk))
        .u32(key("ssm.time_step_rank"), static_cast<uint32_t>(hv))
        .u32(key("ssm.inner_size"), static_cast<uint32_t>(value_width))
        .bools(key("attention.recurrent_layers"), recurrent)
        .u32(key("full_attention_interval"), 4)
        .u32(key("rope.dimension_count"), static_cast<uint32_t>(m.head_dim / 4))
        .u32(key("hyper_connection.count"), static_cast<uint32_t>(m.streams))
        .u32(key("hyper_connection.low_rank"), static_cast<uint32_t>(m.rank))
        .u32(key("attention.indexer.head_count"), static_cast<uint32_t>(m.index_heads))
        .u32(key("attention.indexer.key_length"), static_cast<uint32_t>(m.index_dim))
        .u32(key("attention.indexer.top_k"), static_cast<uint32_t>(m.budget))
        .i32s(key("attention.compress_ratios"), ratios)
        .i32s(key("ple.layers"), {static_cast<int32_t>(m.ple_layer)})
        .u32(key("ple.ngram_size"), static_cast<uint32_t>(m.ngram))
        .u32(key("ple.heads_per_ngram"), static_cast<uint32_t>(m.heads_per_ngram))
        .u32(key("ple.conv_kernel"), static_cast<uint32_t>(m.ple_kernel))
        .u32(key("ple.eos_token_id"), static_cast<uint32_t>(tiny_qwen4_text_end()))
        .u32(key("ple.image_token_id"), static_cast<uint32_t>(tiny_qwen4_image_token()))
        .u32(key("embedding_length_per_layer_input"), static_cast<uint32_t>(m.ple_dim))
        .array(key("ple.layer_multipliers"), T::U64, hash.multipliers().size(), u64_array(hash.multipliers()))
        .array(key("ple.head_offsets"), T::U64, hash.head_offsets().size(), u64_array(hash.head_offsets()))
        .array(key("ple.head_vocab_sizes"), T::U64, hash.head_sizes().size(), u64_array(hash.head_sizes()));
    add_tokenizer_metadata(g, tiny_qwen4_tokenizer_json(), m.vocab, tiny_eos());
    g.drop_value("tokenizer.ggml.pre").string("tokenizer.ggml.pre", "qwen4");

    TinyGgufBuilder b(g);
    std::mt19937 rng(seed);
    const auto random = [&](const Dims& shape, float range) {
        std::uniform_real_distribution<float> dist(-range, range);
        std::vector<float> out(static_cast<size_t>(numel(shape)));
        for (float& x : out)
            x = bf16_to_f32(f32_to_bf16(dist(rng)));
        return out;
    };
    const auto fan_in = [&](const Dims& shape) { return random(shape, 1.0f / std::sqrt(float(shape.back()))); };
    const auto same = [](const std::vector<float>& v) { return v; };
    const auto unnorm = [](std::vector<float> v) {
        for (float& x : v)
            x -= 1.0f;
        return v;
    };
    int matrices = 0;
    const auto next_block = [&] { return matrices++ % 2 == 0 ? Storage::Q8_0 : Storage::Q4_0; };
    const auto matrix = [&](const std::string& gguf, const std::string& hf, const Dims& shape, Storage s) {
        b.put(gguf, shape, fan_in(shape), s, same, {{hf, shape}});
    };
    // A zero-centered norm weight: 1 + w in the file, w within `range`.
    const auto norm = [&](const std::string& gguf, const std::string& hf, int64_t width, float range = 0.1f) {
        std::vector<float> v = random({width}, range);
        for (float& x : v)
            x += 1.0f;
        b.put(gguf, {width}, v, Storage::F32, unnorm, {{hf, {width}}});
    };
    // Tensors of `shape` stored as one, their rows one after another, as the converter merges them.
    const auto merged = [&](const std::string& gguf, const std::vector<std::pair<std::string, Dims>>& parts,
                            Storage s) {
        std::vector<float> v;
        int64_t rows = 0;
        for (const auto& [name, shape] : parts) {
            const std::vector<float> part = fan_in(shape);
            v.insert(v.end(), part.begin(), part.end());
            rows += shape[0];
        }
        b.put(gguf, {rows, parts[0].second[1]}, v, s, same, parts);
    };

    // A gated residual (`hc`: hc_attn, hc_ffn) under P; its down and inject rows merged, or apart.
    const auto residual = [&](const std::string& B, const std::string& hc, const std::string& P, bool apart) {
        norm(B + hc + "_norm.weight", P + "hc_norm.weight", w);
        matrix(B + hc + "_up.weight", P + "input_mix_weight_up.weight", {w, m.rank}, next_block());
        const std::pair<std::string, Dims> down{P + "input_mix_weight_down.weight", {m.rank, w}};
        const std::pair<std::string, Dims> inject{P + "block_inject_weight.weight", {m.streams, w}};
        if (apart) {
            matrix(B + hc + "_down.weight", down.first, down.second, next_block());
            matrix(B + hc + "_inject.weight", inject.first, inject.second, Storage::BF16);
        } else {
            merged(B + hc + "_down_inject.weight", {down, inject}, next_block());
        }
    };
    // Experts under M: gate and up banks apart in two formats, the shared expert, its gate stored 1-D.
    const auto experts = [&](const std::string& B, const std::string& M) {
        const Dims router{m.experts, h}, bank{m.experts, m.moe_ffn, h}, fused{m.experts, 2 * m.moe_ffn, h};
        b.put(B + "ffn_gate_inp.weight", router, random(router, 8.0f / std::sqrt(float(h))), Storage::F32, same,
              {{M + "gate.weight", router}});
        const std::vector<float> gate = b.store(B + "ffn_gate_exps.weight", bank, fan_in(bank), Storage::Q4_0);
        const std::vector<float> up = b.store(B + "ffn_up_exps.weight", bank, fan_in(bank), Storage::Q8_0);
        std::vector<float> held;
        const int64_t half = m.moe_ffn * h;
        for (int64_t e = 0; e < m.experts; ++e) {
            held.insert(held.end(), gate.begin() + e * half, gate.begin() + (e + 1) * half);
            held.insert(held.end(), up.begin() + e * half, up.begin() + (e + 1) * half);
        }
        b.twin(M + "experts.gate_up_proj", fused, std::move(held));
        matrix(B + "ffn_down_exps.weight", M + "experts.down_proj", {m.experts, h, m.moe_ffn}, Storage::Q8_0);
        matrix(B + "ffn_gate_shexp.weight", M + "shared_expert.gate_proj.weight", {m.shared_ffn, h}, next_block());
        matrix(B + "ffn_up_shexp.weight", M + "shared_expert.up_proj.weight", {m.shared_ffn, h}, next_block());
        matrix(B + "ffn_down_shexp.weight", M + "shared_expert.down_proj.weight", {h, m.shared_ffn}, next_block());
        b.put(B + "ffn_gate_inp_shexp.weight", {h}, fan_in({1, h}), Storage::F32, same,
              {{M + "shared_expert_gate.weight", {1, h}}});
    };
    // Gated full attention with its indexer under L; the indexer's index_qk_proj as q rows (BF16) and k rows (Q8_0).
    const auto full_attention = [&](const std::string& B, const std::string& L) {
        const std::string A = L + "self_attn.", I = A + "indexer.";
        matrix(B + "attn_q.weight", A + "q_proj.weight", {2 * m.heads * m.head_dim, h}, next_block());
        matrix(B + "attn_k.weight", A + "k_proj.weight", {m.kv_heads * m.head_dim, h}, next_block());
        matrix(B + "attn_v.weight", A + "v_proj.weight", {m.kv_heads * m.head_dim, h}, next_block());
        matrix(B + "attn_output.weight", A + "o_proj.weight", {h, m.heads * m.head_dim}, Storage::F16);
        norm(B + "attn_q_norm.weight", A + "q_norm.weight", m.head_dim);
        norm(B + "attn_k_norm.weight", A + "k_norm.weight", m.head_dim);
        const Dims q{m.index_heads * m.index_dim, h}, k{m.index_dim, h};
        std::vector<float> qk = b.store(B + "indexer.q_proj.weight", q, fan_in(q), Storage::BF16);
        const std::vector<float> kk = b.store(B + "indexer.k_proj.weight", k, fan_in(k), Storage::Q8_0);
        qk.insert(qk.end(), kk.begin(), kk.end());
        b.twin(I + "index_qk_proj.weight", {q[0] + k[0], h}, std::move(qk));
        // Far from 1, so that exchanging the two changes which groups a query keeps.
        norm(B + "indexer.q_norm.weight", I + "q_layernorm.weight", m.index_dim, 0.9f);
        norm(B + "indexer.k_norm.weight", I + "k_layernorm.weight", m.index_dim, 0.9f);
    };
    const auto tiled = [&](const std::vector<float>& v, const Dims& shape, int axis, int64_t first, int64_t unit) {
        return retile(v, shape, axis, first, unit, hk, hv, true);
    };
    const auto grouped = [&](const Dims& shape, int axis, int64_t first, int64_t unit) {
        return [=](const std::vector<float>& v) { return retile(v, shape, axis, first, unit, hk, hv, false); };
    };
    // Gated DeltaNet under L, value heads tiled; [qkv; z] and [b; a] merged, or apart.
    const auto linear_attention = [&](const std::string& B, const std::string& L, bool apart) {
        const std::string A = L + "linear_attn.";
        const Dims qkv{conv_width, h}, z{value_width, h}, ab{hv, h};
        const std::vector<float> qkv_t = tiled(fan_in(qkv), qkv, 0, 2 * key_width, dv);
        const std::vector<float> z_t = tiled(fan_in(z), z, 0, 0, dv);
        const std::vector<float> b_t = tiled(fan_in(ab), ab, 0, 0, 1), a_t = tiled(fan_in(ab), ab, 0, 0, 1);
        if (apart) {
            b.put(B + "attn_qkv.weight", qkv, qkv_t, next_block(), grouped(qkv, 0, 2 * key_width, dv),
                  {{A + "in_proj_qkv.weight", qkv}});
            b.put(B + "attn_gate.weight", z, z_t, next_block(), grouped(z, 0, 0, dv), {{A + "in_proj_z.weight", z}});
            b.put(B + "ssm_beta.weight", ab, b_t, Storage::Q8_0, grouped(ab, 0, 0, 1), {{A + "in_proj_b.weight", ab}});
            b.put(B + "ssm_alpha.weight", ab, a_t, Storage::Q8_0, grouped(ab, 0, 0, 1), {{A + "in_proj_a.weight", ab}});
        } else {
            std::vector<float> qkvz = qkv_t;
            qkvz.insert(qkvz.end(), z_t.begin(), z_t.end());
            b.put(B + "attn_qkv_gate.weight", {conv_width + value_width, h}, qkvz, next_block(),
                  [&](const std::vector<float>& v) {
                      const auto cut = v.begin() + static_cast<std::ptrdiff_t>(numel(qkv));
                      std::vector<float> a = grouped(qkv, 0, 2 * key_width, dv)(std::vector<float>(v.begin(), cut));
                      const std::vector<float> c = grouped(z, 0, 0, dv)(std::vector<float>(cut, v.end()));
                      a.insert(a.end(), c.begin(), c.end());
                      return a;
                  },
                  {{A + "in_proj_qkv.weight", qkv}, {A + "in_proj_z.weight", z}});
            std::vector<float> ba = b_t;
            ba.insert(ba.end(), a_t.begin(), a_t.end());
            b.put(B + "ssm_beta_alpha.weight", {2 * hv, h}, ba, Storage::Q8_0, grouped({2, hv, h}, 1, 0, 1),
                  {{A + "in_proj_b.weight", ab}, {A + "in_proj_a.weight", ab}});
        }
        std::vector<float> ssm_a = random({hv}, 0.5f);
        for (float& x : ssm_a)
            x = -std::exp(x);
        b.put(B + "ssm_a", {hv}, tiled(ssm_a, {hv}, 0, 0, 1), Storage::F32,
              [&](const std::vector<float>& v) {
                  std::vector<float> a = grouped({hv}, 0, 0, 1)(v);
                  for (float& x : a)
                      x = std::log(-x);
                  return a;
              },
              {{A + "A_log", {hv}}});
        b.put(B + "ssm_dt.bias", {hv}, tiled(random({hv}, 0.1f), {hv}, 0, 0, 1), Storage::F32, grouped({hv}, 0, 0, 1),
              {{A + "dt_bias", {hv}}});
        b.put(B + "ssm_conv1d.weight", {conv_width, m.conv},
              tiled(random({conv_width, m.conv}, 0.3f), {conv_width, m.conv}, 0, 2 * key_width, dv), Storage::F32,
              grouped({conv_width, m.conv}, 0, 2 * key_width, dv), {{A + "conv1d.weight", {conv_width, 1, m.conv}}});
        b.put(B + "ssm_norm.weight", {dv}, random({dv}, 0.1f), Storage::F32, same, {{A + "norm.weight", {dv}}});
        b.put(B + "ssm_out.weight", {h, value_width}, tiled(fan_in({h, value_width}), {h, value_width}, 1, 0, dv),
              next_block(), grouped({h, value_width}, 1, 0, dv), {{A + "out_proj.weight", {h, value_width}}});
    };

    const std::string P = "model.language_model.";
    matrix("token_embd.weight", P + "embed_tokens.weight", {m.vocab, h}, Storage::Q8_0);
    matrix("output.weight", "lm_head.weight", {m.vocab, h}, Storage::Q4_0);
    norm("output_hc_norm.weight", P + "hyper_connection_mixer.hc_norm.weight", w);
    matrix("output_hc_down.weight", P + "hyper_connection_mixer.input_mix_weight_down.weight", {m.rank, w},
           Storage::Q8_0);
    matrix("output_hc_up.weight", P + "hyper_connection_mixer.input_mix_weight_up.weight", {w, m.rank}, Storage::Q8_0);
    for (int64_t i = 0; i < layers; ++i) {
        const std::string B = "blk." + std::to_string(i) + ".", L = P + "layers." + std::to_string(i) + ".";
        residual(B, "hc_attn", L + "attn_hyper_connection.", i == 2);
        residual(B, "hc_ffn", L + "mlp_hyper_connection.", i == 2);
        experts(B, L + "mlp.");
        if (m.layers[static_cast<size_t>(i)] == "full_attention") {
            full_attention(B, L);
        } else {
            linear_attention(B, L, i == 2);
        }
        if (i != m.ple_layer) continue;
        const std::string E = L + "ple.";
        b.put(B + "ple_key.weight", {w, m.ple_width()}, fan_in({w, m.ple_width()}), Storage::BF16, same,
              {{E + "key_proj.weight", {w, m.ple_width()}}});
        b.put(B + "ple_value.weight", {h, m.ple_width()}, fan_in({h, m.ple_width()}), Storage::BF16, same,
              {{E + "value_proj.weight", {h, m.ple_width()}}});
        norm(B + "ple_norm_key.weight", E + "norm_key.weight", w);
        norm(B + "ple_norm_query.weight", E + "norm_query.weight", w);
        norm(B + "ple_norm_conv.weight", E + "norm_conv.weight", w);
        b.put(B + "ple_conv1d.weight", {w, m.ple_kernel}, random({w, m.ple_kernel}, 0.3f), Storage::F16, same,
              {{E + "conv1d.weight", {w, 1, m.ple_kernel}}});
    }

    // The MTP head: block `layers`.
    const std::string B = "blk." + std::to_string(layers) + ".", M = "mtp.layers.0.";
    residual(B, "hc_attn", M + "attn_hyper_connection.", false);
    residual(B, "hc_ffn", M + "mlp_hyper_connection.", false);
    experts(B, M + "mlp.");
    full_attention(B, M);
    // eh_proj = [fc_embedding | fc_hidden], the halves of each row.
    const std::vector<float> eh = b.store(B + "nextn.eh_proj.weight", {h, 2 * h}, fan_in({h, 2 * h}), next_block());
    std::vector<float> fc_embedding, fc_hidden;
    for (int64_t r = 0; r < h; ++r) {
        fc_embedding.insert(fc_embedding.end(), eh.begin() + 2 * r * h, eh.begin() + (2 * r + 1) * h);
        fc_hidden.insert(fc_hidden.end(), eh.begin() + (2 * r + 1) * h, eh.begin() + (2 * r + 2) * h);
    }
    b.twin("mtp.fc_embedding.weight", {h, h}, std::move(fc_embedding));
    b.twin("mtp.fc_hidden.weight", {h, h}, std::move(fc_hidden));
    norm(B + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", h);
    norm(B + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", w);
    norm(B + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", w);
    matrix(B + "nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", {m.rank, w},
           next_block());
    matrix(B + "nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", {w, m.rank},
           next_block());

    // The n-gram table, last; the twin's in shards, as the release's.
    const int64_t rows = hash.rows(), shard = rows / m.shards;
    const std::vector<float> table =
        b.store("per_layer_token_embd.weight", {rows, m.ple_dim}, random({rows, m.ple_dim}, 0.5f), Storage::Q8_0);
    const std::string E = P + "layers." + std::to_string(m.ple_layer) + ".ple.ple_embedding.";
    for (int64_t s = 0; s < m.shards; ++s) {
        const auto at = table.begin() + s * shard * m.ple_dim;
        b.twin(E + "ngram_embedding.shard_" + std::to_string(s) + ".weight", {shard, m.ple_dim},
               std::vector<float>(at, at + shard * m.ple_dim));
    }

    // The twin: its weights, the hash constants' buffers, config.json, the tokenizer.
    fs::create_directories(dir / "twin");
    std::vector<OutUnit> units = b.twin_units();
    for (const auto& [name, values] :
         {std::pair{"layer_multipliers", hash.multipliers()}, std::pair{"ngram_heads_vocab_sizes", hash.head_sizes()},
          std::pair{"ngram_heads_offsets", hash.head_offsets()}}) {
        OutUnit u;
        u.tensors = {OutTensor{E + name, DType::I64, {static_cast<int64_t>(values.size())}}};
        const auto held = std::make_shared<std::vector<int64_t>>(values);
        u.write = [held](std::ostream& out) {
            out.write(reinterpret_cast<const char*>(held->data()),
                      static_cast<std::streamsize>(held->size() * sizeof(int64_t)));
        };
        units.push_back(std::move(u));
    }
    write_safetensors(dir / "twin" / "model.safetensors", units);
    nlohmann::json text = {{"model_type", "qwen4_moe_text"},
                           {"vocab_size", m.vocab},
                           {"hidden_size", h},
                           {"num_hidden_layers", layers},
                           {"layer_types", m.layers},
                           {"full_attention_interval", 4},
                           {"num_attention_heads", m.heads},
                           {"num_key_value_heads", m.kv_heads},
                           {"head_dim", m.head_dim},
                           {"attention_bias", false},
                           {"hidden_act", "silu"},
                           {"output_gate_type", "sigmoid"},
                           {"linear_num_key_heads", hk},
                           {"linear_num_value_heads", hv},
                           {"linear_key_head_dim", dv},
                           {"linear_value_head_dim", dv},
                           {"linear_conv_kernel_dim", m.conv},
                           {"mamba_ssm_dtype", "float32"},
                           {"num_experts", m.experts},
                           {"num_experts_per_tok", m.top_k},
                           {"moe_intermediate_size", m.moe_ffn},
                           {"shared_expert_intermediate_size", m.shared_ffn},
                           {"rms_norm_eps", 1e-6},
                           {"max_position_embeddings", 4096},
                           {"rope_parameters",
                            {{"rope_type", "default"},
                             {"rope_theta", 1e4},
                             {"partial_rotary_factor", 0.25},
                             {"mrope_section", {11, 11, 10}},
                             {"mrope_interleaved", true}}},
                           {"hc_count", m.streams},
                           {"hc_lowrank", m.rank},
                           {"indexer_n_heads", m.index_heads},
                           {"indexer_kv_heads", 1},
                           {"indexer_head_dim", m.index_dim},
                           {"indexer_budget", m.budget},
                           {"indexer_compress_ratio", m.group},
                           {"ple_layer_ids", nlohmann::json::array({m.ple_layer + 1})},
                           {"ple_embed_dim", m.ple_width()},
                           {"ple_conv_kernel_size", m.ple_kernel},
                           {"ngram_size", m.ngram},
                           {"heads_per_ngram", m.heads_per_ngram},
                           {"ngram_vocab_size_base", m.vocab_base},
                           {"make_ngram_vocab_size_divisible_by", m.divisible_by},
                           {"split_ngram_parts", m.shards},
                           {"eos_token_id", tiny_qwen4_text_end()},
                           {"mtp_num_hidden_layers", 1},
                           {"mtp_use_dedicated_embeddings", false},
                           {"tie_word_embeddings", false}};
    const nlohmann::json config = {{"architectures", nlohmann::json::array({"Qwen4MoeForConditionalGeneration"})},
                                   {"model_type", "qwen4_moe"},
                                   {"image_token_id", tiny_qwen4_image_token()},
                                   {"text_config", text},
                                   {"tie_word_embeddings", false}};
    std::ofstream(dir / "twin" / "config.json") << config.dump(1);
    const nlohmann::json tokenizer = tiny_qwen4_tokenizer_json();
    std::ofstream(dir / "twin" / "tokenizer.json") << tokenizer.dump();
    nlohmann::json decoder = nlohmann::json::object();
    for (const auto& added : tokenizer["added_tokens"]) {
        decoder[std::to_string(added["id"].get<int>())] = {{"content", added["content"]},
                                                           {"special", added["special"]}};
    }
    const nlohmann::json tokenizer_config = {{"added_tokens_decoder", decoder},
                                             {"eos_token", "<|im_end|>"},
                                             {"bos_token", nullptr},
                                             {"pad_token", "<|endoftext|>"},
                                             {"tokenizer_class", "Qwen4Tokenizer"}};
    std::ofstream(dir / "twin" / "tokenizer_config.json") << tokenizer_config.dump(1);
    return g;
}

// The tiny file as unsloth publishes its quants: in two parts, the table alone in the second. Returns the first.
inline std::filesystem::path write_tiny_qwen4_parts(const GgufWriter& file, const std::string& prefix) {
    return GgufWriter::write_parts(file.split(file.tensor_count() - 1), prefix);
}

// A pack tensor's values in the twin's order: the import keeps linear attention's value heads tiled.
inline std::vector<float> qwen4_grouped_values(const std::string& name, const TensorView& v, const TinyQwen4& m = {}) {
    const int64_t hk = m.lin_k_heads, hv = m.lin_v_heads, d = m.lin_dim;
    std::vector<float> values(static_cast<size_t>(v.numel()));
    quant::read_rows(v, 0, quant::matrix_rows(v.shape), values.data());
    if (name.find("linear_attn.") == std::string::npos) return values;
    const auto back = [&](int axis, int64_t first, int64_t unit) {
        return retile(values, v.shape, axis, first, unit, hk, hv, false);
    };
    if (name.ends_with("in_proj_qkv.weight") || name.ends_with("conv1d.weight")) return back(0, 2 * hk * d, d);
    if (name.ends_with("in_proj_z.weight")) return back(0, 0, d);
    if (name.ends_with("in_proj_a.weight") || name.ends_with("in_proj_b.weight") || name.ends_with("A_log") ||
        name.ends_with("dt_bias")) {
        return back(0, 0, 1);
    }
    if (name.ends_with("out_proj.weight")) return back(1, 0, d);
    return values;
}

}  // namespace xs::test

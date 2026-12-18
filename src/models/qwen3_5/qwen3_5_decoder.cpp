#include "models/qwen3_5/qwen3_5_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "util/error.h"
#include "util/half.h"

namespace xs::qwen3_5 {
namespace {

using graph::Graph;
using graph::kT;
using graph::Value;

std::string probe_prefix(const WeightStore& weights) {
    for (const char* prefix : {"model.language_model.", "model.", "language_model."}) {
        if (weights.contains(std::string(prefix) + "embed_tokens.weight")) return prefix;
    }
    fail("qwen3_5: no embed_tokens.weight under model.language_model., model. or language_model.; is this a Qwen3.5 ",
         "checkpoint?");
}

HostTensor to_f32(const std::string& name, const TensorView& t) {
    HostTensor out(DType::F32, t.shape);
    const auto n = static_cast<size_t>(t.numel());
    switch (t.dtype) {
        case DType::F32:
            std::memcpy(out.raw(), t.data, n * sizeof(float));
            break;
        case DType::BF16:
            convert_bf16_to_f32(static_cast<const uint16_t*>(t.data), out.data<float>(), n);
            break;
        case DType::F16:
            convert_f16_to_f32(static_cast<const uint16_t*>(t.data), out.data<float>(), n);
            break;
        default:
            fail("qwen3_5: '", name, "' has dtype ", dtype_name(t.dtype));
    }
    return out;
}

// Heads of x [kT, a * b, d] (or [kT, a * b] when d is 0) with head i * b + j moved to j * a + i: value heads from the
// tiled order to the grouped one with a = r (value heads per key head), b = key heads; back with a and b swapped.
Value swap_head_order(Graph& g, Value x, int64_t a, int64_t b, int64_t d) {
    if (d == 0) return g.reshape(g.transpose(g.reshape(x, {kT, a, b}), {0, 2, 1}), {kT, a * b});
    return g.reshape(g.transpose(g.reshape(x, {kT, a, b, d}), {0, 2, 1, 3}), {kT, a * b, d});
}

}  // namespace

Decoder::Decoder(const Config& cfg, const WeightStore& weights, bool three_axes)
    : cfg_(cfg), weights_(weights), prefix_(probe_prefix(weights)), three_axes_(three_axes) {
    XS_CHECK(!three_axes_ || !cfg_.mrope_axes.empty(), "qwen3_5: images need positions on three axes, which need an ",
             "interleaved mrope_section in rope_parameters covering the ", cfg_.rotary_dim / 2, " rotated frequencies");
}

Decoder::Inputs Decoder::inputs(Graph& g, bool ngram_rows) const {
    const Dims pos = three_axes_ ? Dims{kT, 3} : Dims{kT};
    Inputs in{g.input("token_ids", DType::I32, {kT}), g.input("positions", DType::I32, pos), {}, {}};
    if (ngram_rows && cfg_.ngram.layer >= 0) {
        in.ngram_rows = g.input("ngram_rows", DType::F32, {kT, cfg_.ngram.embed_dim});
    }
    if (keeps_row_positions()) in.row_positions = g.input("row_positions", DType::F32, {kT, 1, 3});
    return in;
}

bool Decoder::keeps_row_positions() const {
    return three_axes_ && cfg_.qsa.heads > 0;
}

void Decoder::token_inputs(std::span<const int32_t> tokens, int64_t start_pos, TensorMap& inputs) const {
    const auto n = static_cast<int64_t>(tokens.size());
    XS_CHECK(n > 0, "qwen3_5: a step needs at least one token");
    const int64_t axes = three_axes_ ? 3 : 1;
    HostTensor ids(DType::I32, {n});
    HostTensor pos(DType::I32, three_axes_ ? Dims{n, 3} : Dims{n});
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = tokens[static_cast<size_t>(i)];
        if (t < 0 || t >= cfg_.vocab_size)
            fail("qwen3_5: token id ", t, " outside the vocabulary (", cfg_.vocab_size, ")");
        ids.data<int32_t>()[i] = t;
        std::fill_n(pos.data<int32_t>() + axes * i, axes, static_cast<int32_t>(start_pos + i));
    }
    inputs["token_ids"] = std::move(ids);
    if (keeps_row_positions()) {
        HostTensor rows(DType::F32, {n, 1, 3});
        for (int64_t i = 0; i < 3 * n; ++i) rows.data<float>()[i] = static_cast<float>(pos.data<int32_t>()[i]);
        inputs["row_positions"] = std::move(rows);
    }
    inputs["positions"] = std::move(pos);
}

void Decoder::token_inputs(std::span<const int32_t> tokens, std::span<const RotaryPosition> positions,
                           TensorMap& inputs) const {
    const auto n = static_cast<int64_t>(tokens.size());
    XS_CHECK(three_axes_ && positions.size() == tokens.size(), "qwen3_5: ", positions.size(),
             " positions for a step of ", n, " tokens on ", three_axes_ ? "three axes" : "one axis");
    token_inputs(tokens, 0, inputs);
    int32_t* pos = inputs.at("positions").data<int32_t>();
    for (int64_t i = 0; i < n; ++i) std::copy_n(positions[static_cast<size_t>(i)].data(), 3, pos + 3 * i);
    if (keeps_row_positions()) {
        float* rows = inputs.at("row_positions").data<float>();
        for (int64_t i = 0; i < 3 * n; ++i) rows[i] = static_cast<float>(pos[i]);
    }
}

Decoder::Rope Decoder::rope(Graph& g) const {
    const int64_t pairs = cfg_.rotary_dim / 2;
    Rope r{g.constant(blocks::rope_inv_freq(cfg_.rope_theta, cfg_.rotary_dim, pairs, pairs)), {}, {}};
    if (three_axes_) r.axes = g.constant(HostTensor::from_vector(DType::I32, {pairs}, cfg_.mrope_axes));
    return r;
}

std::vector<Value> Decoder::layers(Graph& g, const Inputs& in, Attention attention) const {
    return layers(g, in, embed(g, in), attention);
}

std::vector<Value> Decoder::layers(Graph& g, const Inputs& in, Value h, Attention attention) const {
    Rope r = rope(g);
    r.rows = in.row_positions;
    if (cfg_.qwen4()) return residual_layers(g, in, h, r, attention);
    if (cfg_.loopres.enabled()) return loopres_layers(g, in, h, r, attention);
    std::vector<int64_t> plan = cfg_.plan;
    if (plan.empty()) {
        for (int64_t i = 0; i < cfg_.num_layers; ++i) plan.push_back(i);
    }
    std::vector<int64_t> runs(static_cast<size_t>(cfg_.num_layers), 0);
    std::vector<Value> after;
    for (const int64_t i : plan) {
        const std::string name = "layers." + std::to_string(i);
        const int64_t pass = runs[static_cast<size_t>(i)]++;
        const std::string label = pass == 0 ? name : name + ".pass" + std::to_string(pass);
        const std::string L = prefix_ + name + ".";
        if (cfg_.mhc.streams > 0 && i >= cfg_.mhc.start && i < cfg_.mhc.end) {
            h = mhc_layer(g, L, label, i, h, in.pos, r, attention);
        } else {
            h = layer(g, L, label, cfg_.layer_kinds[static_cast<size_t>(i)], h, in.pos, r, attention);
        }
        after.push_back(h);
    }
    return after;
}

Value Decoder::layer(Graph& g, const std::string& L, const std::string& label, LayerKind kind, Value h, Value pos,
                     const Rope& rope, Attention attention) const {
    Graph::Scope s(g, label);
    h = g.add(h, mixer(g, L, label, kind, norm(g, h, L + "input_layernorm.weight"), pos, rope, attention));
    return g.add(h, mlp(g, L, norm(g, h, L + "post_attention_layernorm.weight")));
}

std::vector<Value> Decoder::loopres_layers(Graph& g, const Inputs& in, Value h, const Rope& r,
                                           Attention attention) const {
    const LoopRes& lr = cfg_.loopres;
    const int64_t S = lr.num_superblocks();
    const int64_t R = lr.num_loops;
    std::vector<Value> bank_v(static_cast<size_t>(1 + R * S));
    std::vector<Value> bank_kn(static_cast<size_t>(1 + R * S));
    std::vector<Value> after;

    const auto store_bank = [&](int64_t slot, Value v, int64_t owner_layer) {
        Graph::Scope sc(g, "layers." + std::to_string(owner_layer) + ".loopres_key");
        bank_v[static_cast<size_t>(slot)] = v;
        bank_kn[static_cast<size_t>(slot)] = norm(g, v, "loopres.norm_key.weight");
    };

    // 1. Prelude: [0, loop_start)
    for (int64_t il = 0; il < lr.loop_start; ++il) {
        const std::string name = "layers." + std::to_string(il);
        h = layer(g, prefix_ + name + ".", name, cfg_.layer_kinds[static_cast<size_t>(il)], h, in.pos, r, attention);
        after.push_back(h);
    }
    store_bank(0, h, std::max<int64_t>(0, lr.loop_start - 1));

    // 2. Recurrent core pass r == 1 (unmodified path, physical state slots)
    for (int64_t s = 0; s < S; ++s) {
        const int64_t sb_base = lr.loop_start + 4 * s;
        for (int64_t k = 0; k < 4; ++k) {
            const int64_t il = sb_base + k;
            const std::string name = "layers." + std::to_string(il);
            h = layer(g, prefix_ + name + ".", name, cfg_.layer_kinds[static_cast<size_t>(il)], h, in.pos, r,
                      attention);
            after.push_back(h);
        }
        store_bank(1 + s, h, sb_base + 3);
    }

    // 3. Recurrent core passes r = 2..R (LoopRes routing + A_FULL per-pass state slots)
    for (int64_t pass = 2; pass <= R; ++pass) {
        const std::string pass_suffix = ".pass" + std::to_string(pass - 1);
        for (int64_t s = 0; s < S; ++s) {
            const int64_t sb_base = lr.loop_start + 4 * s;
            if (!lr.granularity_loop || s == 0) {
                h = loopres_route(g, bank_v, bank_kn, pass, s,
                                  "layers." + std::to_string(sb_base) + ".loopres");
            }
            for (int64_t k = 0; k < 4; ++k) {
                const int64_t il = sb_base + k;
                const std::string name = "layers." + std::to_string(il);
                h = layer(g, prefix_ + name + ".", name + pass_suffix, cfg_.layer_kinds[static_cast<size_t>(il)], h,
                          in.pos, r, attention);
                after.push_back(h);
            }
            store_bank(1 + (pass - 1) * S + s, h, sb_base + 3);
        }
        if (pass == R && lr.exit_attn) {
            const int64_t exit_owner = std::min<int64_t>(lr.loop_end, cfg_.num_layers - 1);
            h = loopres_route(g, bank_v, bank_kn, pass, S,
                              "layers." + std::to_string(exit_owner) + ".loopres");
        }
    }

    // 4. Coda: [loop_end, num_layers)
    for (int64_t il = lr.loop_end; il < cfg_.num_layers; ++il) {
        const std::string name = "layers." + std::to_string(il);
        h = layer(g, prefix_ + name + ".", name, cfg_.layer_kinds[static_cast<size_t>(il)], h, in.pos, r, attention);
        after.push_back(h);
    }
    return after;
}

Value Decoder::loopres_route(Graph& g, const std::vector<Value>& bank_v, const std::vector<Value>& bank_kn,
                             int64_t pass_idx, int64_t site_idx, const std::string& scope_label) const {
    Graph::Scope sc(g, scope_label);
    const LoopRes& lr = cfg_.loopres;
    const int64_t S = lr.num_superblocks();
    const int64_t num_sites = lr.num_sites();
    const int64_t num_pass_slots = lr.num_pass_slots();
    const int64_t num_key_ids = lr.num_key_ids();
    const int64_t p_idx = std::min<int64_t>(pass_idx - 2, num_pass_slots - 1);
    const int64_t H = lr.num_heads;
    const int64_t hidden = cfg_.hidden_size;
    const int64_t d_h = hidden / H;

    std::vector<Value> src_v, src_kn;
    std::vector<int64_t> key_ids, rel_ids;
    const auto add_src = [&](int64_t slot, int64_t kid, int64_t rid) {
        if (slot >= 0 && static_cast<size_t>(slot) < bank_v.size() && bank_v[static_cast<size_t>(slot)].valid()) {
            src_v.push_back(bank_v[static_cast<size_t>(slot)]);
            src_kn.push_back(bank_kn[static_cast<size_t>(slot)]);
            key_ids.push_back(std::min<int64_t>(kid, num_key_ids - 1));
            rel_ids.push_back(std::min<int64_t>(rid, num_key_ids - 1));
        }
    };

    // 1. Prelude anchor h_pre
    if (lr.include_prelude) add_src(0, 0, 0);

    // 2. Windowed previous completed loops r' in [max(1, r - W) .. r - 1]
    const int64_t r_start = lr.window == 0 ? 1 : std::max<int64_t>(1, pass_idx - lr.window);
    for (int64_t r_prev = r_start; r_prev < pass_idx; ++r_prev) {
        const int64_t lag = pass_idx - r_prev;
        if (!lr.granularity_loop) {
            for (int64_t s_prev = 0; s_prev < S; ++s_prev) {
                const int64_t slot = 1 + (r_prev - 1) * S + s_prev;
                add_src(slot, slot, 1 + lag * S + s_prev);
            }
        } else {
            const int64_t s_prev = S - 1;
            const int64_t slot = 1 + (r_prev - 1) * S + s_prev;
            add_src(slot, slot, 1 + lag * S + s_prev);
        }
    }

    // 3. Completed super-blocks of current loop r
    if (site_idx > 0) {
        if (!lr.granularity_loop) {
            const int64_t s_upper = std::min<int64_t>(site_idx, S);
            for (int64_t s_cur = 0; s_cur < s_upper; ++s_cur) {
                const int64_t slot = 1 + (pass_idx - 1) * S + s_cur;
                add_src(slot, slot, 1 + s_cur);
            }
        } else {
            const int64_t s_cur = S - 1;
            const int64_t slot = 1 + (pass_idx - 1) * S + s_cur;
            add_src(slot, slot, 1 + s_cur);
        }
    }

    const auto K = static_cast<int64_t>(src_v.size());
    XS_CHECK(K > 0, "qwen3_5: LoopRes router has no sources");

    // Extract F32 router slices as small graph constants.
    const HostTensor w_pseudo_all = blocks::float_values(weights_, "loopres.w_pseudo");
    XS_CHECK(w_pseudo_all.shape() == (Dims{num_pass_slots, num_sites, hidden}), "qwen3_5: loopres.w_pseudo has shape ",
             dims_to_string(w_pseudo_all.shape()));
    HostTensor w_ps(DType::F32, {1, hidden});
    std::copy_n(w_pseudo_all.data<float>() + (p_idx * num_sites + site_idx) * hidden, hidden, w_ps.data<float>());

    const HostTensor k_loop_all = blocks::float_values(weights_, "loopres.k_loop");
    XS_CHECK(k_loop_all.shape() == (Dims{num_key_ids, hidden}), "qwen3_5: loopres.k_loop has shape ",
             dims_to_string(k_loop_all.shape()));

    const HostTensor rel_bias_all = blocks::float_values(weights_, "loopres.rel_bias");
    const bool bias_2d = (H == 1 && rel_bias_all.shape() == (Dims{num_sites, num_key_ids}));
    XS_CHECK(bias_2d || rel_bias_all.shape() == (Dims{num_sites, H, num_key_ids}),
             "qwen3_5: loopres.rel_bias has shape ", dims_to_string(rel_bias_all.shape()));
    HostTensor bias_hk(DType::F32, {1, H, K});
    for (int64_t head = 0; head < H; ++head) {
        const float* src_row = rel_bias_all.data<float>() + (site_idx * H + head) * num_key_ids;
        float* dst_row = bias_hk.data<float>() + head * K;
        for (int64_t j = 0; j < K; ++j) dst_row[j] = src_row[rel_ids[static_cast<size_t>(j)]];
    }

    // Hybrid pseudo-query + optional low-rank token query
    const Value h_curr = src_v.back();
    Value q;
    if (lr.query_rank > 0) {
        const Value hc_norm = norm(g, h_curr, "loopres.norm_query.weight");
        const Value a_q = weight(g, "loopres.A_q." + std::to_string(site_idx));
        const Value b_q = weight(g, "loopres.B_q." + std::to_string(site_idx));
        const Value q_tok = g.matmul(g.silu(g.matmul(hc_norm, a_q)), b_q);
        q = g.add(q_tok, g.constant(std::move(w_ps)));
    } else {
        q = g.add(g.scale(h_curr, 0.0f), g.constant(std::move(w_ps)));
    }
    const Value q_h = g.reshape(q, {kT, H, 1, d_h});

    // Keys [kT, H, K, d_h] -> dot-product logits [kT, H, K]
    std::vector<Value> k_list, v_list;
    k_list.reserve(static_cast<size_t>(K));
    v_list.reserve(static_cast<size_t>(K));
    for (int64_t j = 0; j < K; ++j) {
        HostTensor kl(DType::F32, {1, hidden});
        std::copy_n(k_loop_all.data<float>() + key_ids[static_cast<size_t>(j)] * hidden, hidden, kl.data<float>());
        const Value k_j = g.add(src_kn[static_cast<size_t>(j)], g.constant(std::move(kl)));
        k_list.push_back(g.reshape(k_j, {kT, H, 1, d_h}));
        v_list.push_back(g.reshape(src_v[static_cast<size_t>(j)], {kT, H, 1, d_h}));
    }
    const Value k_all = K == 1 ? k_list[0] : g.concat(k_list, 2);
    const Value v_all = K == 1 ? v_list[0] : g.concat(v_list, 2);

    Value logits = g.reduce_sum(g.mul(q_h, k_all), 3);  // [kT, H, K]
    logits = g.add(g.scale(logits, static_cast<float>(1.0 / std::sqrt(static_cast<double>(d_h)))),
                   g.constant(std::move(bias_hk)));
    const Value alpha = g.softmax(logits);  // [kT, H, K]

    const Value out = g.stream_mix(g.reshape(alpha, {kT, H, 1, K}), v_all);  // [kT, H, 1, d_h]
    return g.reshape(out, {kT, hidden});
}

Value Decoder::mixer(Graph& g, const std::string& L, const std::string& label, LayerKind kind, Value x, Value pos,
                     const Rope& rope, Attention attention) const {
    return kind == LayerKind::Linear ? linear_attention(g, L, label, x)
                                     : full_attention(g, L, label, x, pos, rope, attention);
}

Value Decoder::mlp(Graph& g, const std::string& L, Value y) const {
    if (cfg_.num_experts > 0) return moe(g, L + "mlp.", y);
    return blocks::gated_mlp(g, y, proj(g, L + "mlp.gate_proj.weight"), proj(g, L + "mlp.up_proj.weight"),
                             proj(g, L + "mlp.down_proj.weight"), blocks::Act::Silu);
}

// MHCDecoderLayer: enter (copy into the streams), each branch through its router, leave (mean of the streams).
Value Decoder::mhc_layer(Graph& g, const std::string& L, const std::string& label, int64_t physical, Value h, Value pos,
                         const Rope& rope, Attention attention) const {
    Graph::Scope s(g, label);
    const int64_t streams = cfg_.mhc.streams, hidden = cfg_.hidden_size;
    Value r = h;
    if (physical == cfg_.mhc.start) {
        r = g.concat(std::vector<Value>(static_cast<size_t>(streams), g.reshape(h, {kT, 1, hidden})), 1);
    }
    const LayerKind kind = cfg_.layer_kinds[static_cast<size_t>(physical)];
    r = mhc_branch(g, L + "mhc_attn.", r, [&](Value x) {
        return mixer(g, L, label, kind, norm(g, x, L + "input_layernorm.weight"), pos, rope, attention);
    });
    r = mhc_branch(g, L + "mhc_ffn.", r,
                   [&](Value x) { return mlp(g, L, norm(g, x, L + "post_attention_layernorm.weight")); });
    if (physical == cfg_.mhc.end - 1) return g.scale(g.reduce_sum(r, 1), 1.0f / static_cast<float>(streams));
    return r;
}

// MHCRouter around one branch of streams r [T, S, hidden]: from W rms(flatten(r)) + b the read weights (pre), the
// write weights (post) and the stream mix (graph.h, MhcRoute); the new streams are mix @ r + post (outer)
// branch(pre @ r).
template <typename Branch>
Value Decoder::mhc_branch(Graph& g, const std::string& router, Value r, Branch branch) const {
    const int64_t s = cfg_.mhc.streams, hidden = cfg_.hidden_size, width = 2 * s + s * s;
    const Value w = weight(g, router + "weight");
    const Value b = weight(g, router + "bias");
    XS_CHECK(g.type(w).shape == (Dims{width, s * hidden}) && g.type(b).shape == Dims{width}, "qwen3_5: ", router,
             "weight and bias have shapes ", dims_to_string(g.type(w).shape), " and ", dims_to_string(g.type(b).shape),
             ", expected [", width, ", ", s * hidden, "] and [", width, "]");
    const graph::MhcMaps maps =
        g.mhc_route(g.matmul(g.rms_norm(g.reshape(r, {kT, s * hidden}), 1e-6f), w), b, s, cfg_.mhc.iterations);
    Value x = g.reshape(g.stream_mix(g.reshape(maps.pre, {kT, 1, s}), r), {kT, hidden});
    if (cfg_.mhc.pre_scale != 1.0f) x = g.scale(x, cfg_.mhc.pre_scale);
    return g.stream_mix(maps.mix, r, maps.post, branch(x));
}

Value Decoder::final_norm(Graph& g, Value h) const {
    if (cfg_.qwen4()) return residual_mix(g, prefix_ + "hyper_connection_mixer.", h);
    return cfg_.final_norm ? norm(g, h, prefix_ + "norm.weight") : h;
}

Value Decoder::norm(Graph& g, Value x, const std::string& name) const {
    return blocks::rms_norm_one_plus(g, x, weights_, name, eps());
}

std::string Decoder::lm_head_name() const {
    return weights_.contains("lm_head.weight") ? "lm_head.weight" : prefix_ + "embed_tokens.weight";
}

// A projection whose weight node is made when the block uses it.
blocks::Linear Decoder::proj(Graph& g, const std::string& name) const {
    return [this, &g, name](Value x) { return g.matmul(x, weight(g, name)); };
}

// Qwen3_5MoeSparseMoeBlock. The gate and up banks come fused (experts.gate_up_proj: an expert's gate rows, then its up
// rows), or apart (experts.gate_proj and experts.up_proj: a GGUF import's, each in the format its file stores).
Value Decoder::moe(Graph& g, const std::string& L, Value y) const {
    blocks::MoeSpec spec;
    spec.experts = cfg_.num_experts;
    spec.top_k = cfg_.experts_per_token;
    spec.router = blocks::Router::Softmax;
    spec.normalize = cfg_.norm_topk_prob;
    blocks::MoeParts parts;
    parts.router = weight(g, L + "gate.weight");
    const int64_t e = cfg_.num_experts, h = cfg_.hidden_size, inter = cfg_.moe_intermediate_size;
    const std::string E = L + "experts.";
    const auto bank = [&](const char* name, const Dims& shape) {
        const Value w = weight(g, E + name);
        XS_CHECK(g.type(w).shape == shape, "qwen3_5: ", E, name, " has shape ", dims_to_string(g.type(w).shape),
                 ", expected ", dims_to_string(shape));
        return w;
    };
    const bool fused = weights_.contains(E + "gate_up_proj");
    const bool apart = weights_.contains(E + "gate_proj") || weights_.contains(E + "up_proj");
    if (fused && apart) {
        fail("qwen3_5: ", L, "experts holds the fused bank (gate_up_proj) and the banks apart (gate_proj, up_proj): ",
             "a checkpoint has one layout or the other");
    }
    if (fused) {
        parts.gate_up = bank("gate_up_proj", {e, 2 * inter, h});
    } else if (apart) {
        parts.gate = bank("gate_proj", {e, inter, h});
        parts.up = bank("up_proj", {e, inter, h});
    } else {
        fail("qwen3_5: ", L, "experts has no gate and up banks: they come fused (experts.gate_up_proj), apart ",
             "(experts.gate_proj and experts.up_proj), or expert by expert (experts.<e>.gate_proj.weight)");
    }
    parts.down = bank("down_proj", {e, h, inter});
    if (cfg_.shared_expert_intermediate_size > 0) {
        parts.shared_gate = proj(g, L + "shared_expert.gate_proj.weight");
        parts.shared_up = proj(g, L + "shared_expert.up_proj.weight");
        parts.shared_down = proj(g, L + "shared_expert.down_proj.weight");
        parts.shared_expert_gate = weight(g, L + "shared_expert_gate.weight");
    }
    return blocks::moe(g, y, spec, parts);
}

// Qwen3_5GatedDeltaNet.
Value Decoder::linear_attention(Graph& g, const std::string& layer, const std::string& label, Value x) const {
    Graph::Scope s(g, "linear_attn");
    const std::string L = layer + "linear_attn.";
    const int64_t hk = cfg_.linear_key_heads, hv = cfg_.linear_value_heads;
    const int64_t dk = cfg_.linear_key_dim, dv = cfg_.linear_value_dim;
    const int64_t key_width = hk * dk, value_width = hv * dv;
    const int64_t conv_width = 2 * key_width + value_width;

    // q, k and v share one projection and one causal conv (with SiLU), then split.
    const Value conv_w = weight(g, L + "conv1d.weight");
    XS_CHECK(g.type(conv_w).shape == (Dims{conv_width, 1, cfg_.conv_kernel}), "qwen3_5: ", L, "conv1d.weight has ",
             "shape ", dims_to_string(g.type(conv_w).shape));
    const int conv_slot = g.add_conv_slot(conv_width, cfg_.conv_kernel, label);
    const Value qkv = g.silu(g.causal_conv(conv_slot, g.matmul(x, weight(g, L + "in_proj_qkv.weight")),
                                           g.reshape(conv_w, {conv_width, cfg_.conv_kernel})));
    const Value q = g.reshape(g.slice(qkv, 1, 0, key_width), {kT, hk, dk});
    const Value k = g.reshape(g.slice(qkv, 1, key_width, 2 * key_width), {kT, hk, dk});
    Value v = g.reshape(g.slice(qkv, 1, 2 * key_width, conv_width), {kT, hv, dv});

    // beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias), the per-token log decay.
    Value beta = g.sigmoid(g.matmul(x, weight(g, L + "in_proj_b.weight")));
    HostTensor neg_a = to_f32(L + "A_log", weights_.get(L + "A_log"));
    for (int64_t j = 0; j < neg_a.numel(); ++j)
        neg_a.data<float>()[j] = -std::exp(neg_a.data<float>()[j]);
    Value decay = g.mul(g.softplus(g.add(g.matmul(x, weight(g, L + "in_proj_a.weight")), weight(g, L + "dt_bias"))),
                        g.constant(std::move(neg_a)));

    // The recurrence pairs value head h with key head h / r: a tiled checkpoint's value heads go to that order, and
    // its outputs back to the order of z, the norm and out_proj. With one key head, or one value head per key head,
    // the two orders are the same.
    const int64_t r = hv / hk;
    const bool tiled = cfg_.value_head_order == ValueHeadOrder::Tiled && hk > 1 && r > 1;
    if (tiled) {
        v = swap_head_order(g, v, r, hk, dv);
        beta = swap_head_order(g, beta, r, hk, 0);
        decay = swap_head_order(g, decay, r, hk, 0);
    }
    const int slot = g.add_recurrent_slot(hv, dk, dv, label);
    Value o = g.gated_delta(slot, q, k, v, decay, beta, 1e-6f);
    if (tiled) o = swap_head_order(g, o, hk, r, dv);

    // Qwen3_5RMSNormGated: rms_norm(o) * w * silu(z), per value head; Qwen4's gate is sigmoid(z).
    const Value z = g.reshape(g.matmul(x, weight(g, L + "in_proj_z.weight")), {kT, hv, dv});
    if (cfg_.linear_gate == LinearGate::Sigmoid) {
        o = g.mul(g.rms_norm(o, weight(g, L + "norm.weight"), eps()), g.sigmoid(z));
    } else {
        o = blocks::gated_rms_norm(g, o, weight(g, L + "norm.weight"), z, eps());
    }
    return g.matmul(g.reshape(o, {kT, value_width}), weight(g, L + "out_proj.weight"));
}

// Qwen3_5Attention: q_proj yields [query | gate] per head; the output is gated by sigmoid(gate).
Value Decoder::full_attention(Graph& g, const std::string& layer, const std::string& label, Value x, Value pos,
                              const Rope& rope, Attention attention) const {
    Graph::Scope s(g, "self_attn");
    const std::string L = layer + "self_attn.";
    blocks::AttentionSpec spec;
    spec.heads = cfg_.num_heads;
    spec.kv_heads = cfg_.num_kv_heads;
    spec.head_dim = cfg_.head_dim;
    spec.attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg_.head_dim)));
    spec.rotary_dim = cfg_.rotary_dim;
    spec.output_gate = cfg_.attn_output_gate;
    spec.kv_label = label;
    spec.rope_axes = rope.axes;
    if (attention == Attention::WholeStep) {
        spec.kv_cache = false;
        spec.attrs.causal = false;
    }
    blocks::AttentionParts parts;
    parts.q = proj(g, L + "q_proj.weight");
    parts.k = proj(g, L + "k_proj.weight");
    parts.v = proj(g, L + "v_proj.weight");
    parts.o = proj(g, L + "o_proj.weight");
    parts.q_norm = [this, &g, L](Value q) { return norm(g, q, L + "q_norm.weight"); };
    parts.k_norm = [this, &g, L](Value k) { return norm(g, k, L + "k_norm.weight"); };
    if (cfg_.qsa.heads > 0) {
        spec.attend = [&, L, label](Value q, Value k, Value v) {
            return sparse_attend(g, L, label, x, pos, rope, q, k, v);
        };
    }
    return blocks::attention(g, spec, parts, x, pos, rope.freq).out;
}

}  // namespace xs::qwen3_5

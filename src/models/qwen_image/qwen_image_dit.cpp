// Qwen-Image 2.1's denoiser (QwenImage21Transformer2DModel) as two programs over one session's KV slots: the prefix
// program keys a prompt's rows once, the step program runs a flow step over the image's latent tokens.

#include <cmath>

#include "models/common/blocks.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"

namespace xs::qwen_image {
namespace {

using graph::AttentionAttrs;
using graph::Graph;
using graph::kT;
using graph::Value;

constexpr int64_t kTimeDim = 256;  // the sinusoidal timestep embedding's width (QwenImage21TemporalTimesteps)

std::string slot_label(int64_t layer) {
    return "denoiser.layers." + std::to_string(layer);
}

class Builder {
public:
    Builder(Graph& g, const DitConfig& c, const WeightStore& w) : g_(g), c_(c), w_(w) {}

    Value weight(const std::string& name) const { return g_.weight(w_, name); }
    Value linear(Value x, const std::string& name) const { return g_.matmul(x, weight(name)); }

    // The shared modulation of every block, and the final norm's scale, from the flow time's embedding [1, 256]:
    // temb = linear_2(silu(linear_1(e))); block's = modulation(silu(temb)) = [scale1, gate1, scale2, gate2];
    // norm_out's = linear(silu(temb)). Each scale as 1 + scale, each gate as tanh(gate), as the blocks read them.
    struct Modulation {
        Value scale1, gate1, scale2, gate2, scale_out;  // [hidden]
    };
    Modulation modulation(Value time_embedding) const {
        Graph::Scope s(g_, "modulation");
        const int64_t d = c_.hidden();
        const Value temb = linear(g_.silu(linear(time_embedding, "time_text_embed.timestep_embedder.linear_1.weight")),
                                  "time_text_embed.timestep_embedder.linear_2.weight");
        const Value act = g_.silu(temb);
        const Value mod = g_.reshape(linear(act, "modulation.1.weight"), {4 * d});
        const Value one = g_.constant(HostTensor::from_vector(DType::F32, {1}, std::vector<float>{1.0f}));
        Modulation m;
        m.scale1 = g_.add(g_.slice(mod, 0, 0, d), one);
        m.gate1 = g_.tanh(g_.slice(mod, 0, d, 2 * d));
        m.scale2 = g_.add(g_.slice(mod, 0, 2 * d, 3 * d), one);
        m.gate2 = g_.tanh(g_.slice(mod, 0, 3 * d, 4 * d));
        m.scale_out = g_.add(g_.reshape(linear(act, "norm_out.linear.weight"), {d}), one);
        return m;
    }

    // LayerNorm without its own weight and bias, times (1 + scale): the scale is the norm's weight.
    Value modulated_norm(Value x, Value scale) const {
        const Value zeros = g_.constant(HostTensor(DType::F32, {c_.hidden()}));
        return g_.layer_norm(x, scale, zeros, static_cast<float>(c_.eps));
    }

    // q, k and v of a block over its modulated input: RMS-normed per head, rotated on three axes over pairs of
    // adjacent channels.
    struct Qkv {
        Value q, k, v;
    };
    Qkv qkv(const std::string& L, Value h, Value positions) const {
        const int64_t t = g_.type(h).shape[0];
        const auto heads = [&](Value x) { return g_.reshape(x, {t, c_.heads, c_.head_dim}); };
        const float eps = static_cast<float>(c_.eps);
        Value q = g_.rms_norm(heads(linear(h, L + "attn.to_q.weight")), weight(L + "attn.norm_q.weight"), eps);
        Value k = g_.rms_norm(heads(linear(h, L + "attn.to_k.weight")), weight(L + "attn.norm_k.weight"), eps);
        const Value v = heads(linear(h, L + "attn.to_v.weight"));
        q = g_.rope(q, positions, inv_freq_, 0, pair_axes_, true);
        k = g_.rope(k, positions, inv_freq_, 0, pair_axes_, true);
        return {q, k, v};
    }

    // The rest of a block after its attention: output projection, the gated residuals, the SwiGLU MLP.
    Value finish(const std::string& L, Value x, Value attn, const Modulation& m) const {
        const int64_t t = g_.type(x).shape[0];
        const Value o = linear(g_.reshape(attn, {t, c_.hidden()}), L + "attn.to_out.0.weight");
        x = g_.add(x, g_.mul(o, m.gate1));
        const Value h = modulated_norm(x, m.scale2);
        const Value mlp = blocks::gated_mlp(g_, h, blocks::matmul_by(g_, weight(L + "img_mlp.gate_layer.weight")),
                                            blocks::matmul_by(g_, weight(L + "img_mlp.proj.weight")),
                                            blocks::matmul_by(g_, weight(L + "img_mlp.out.weight")), blocks::Act::Silu);
        return g_.add(x, g_.mul(mlp, m.gate2));
    }

    AttentionAttrs attrs(bool causal) const {
        AttentionAttrs a;
        a.causal = causal;
        a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(c_.head_dim)));
        return a;
    }

    // RoPE's tables: per axis a, pair j of its axes_dims[a] / 2 rotates by position * 10000^(-2j / axes_dims[a]),
    // computed in float32 as QwenImage21Rope.rope_params does.
    void rope_tables() {
        std::vector<float> freq;
        std::vector<int32_t> axes;
        for (int32_t a = 0; a < 3; ++a) {
            const int64_t dim = c_.axes_dims[static_cast<size_t>(a)];
            for (int64_t j = 0; j < dim / 2; ++j) {
                const float e = static_cast<float>(2 * j) / static_cast<float>(dim);
                freq.push_back(1.0f / std::pow(10000.0f, e));
                axes.push_back(a);
            }
        }
        const auto pairs = static_cast<int64_t>(freq.size());
        inv_freq_ = g_.constant(HostTensor::from_vector(DType::F32, {pairs}, freq));
        pair_axes_ = g_.constant(HostTensor::from_vector(DType::I32, {pairs}, axes));
    }

    // One KV slot a layer, shared by label between the two programs.
    std::vector<int> slots() const {
        std::vector<int> out;
        for (int64_t l = 0; l < c_.layers; ++l)
            out.push_back(g_.add_kv_slot(c_.heads, c_.head_dim, 0, slot_label(l)));
        return out;
    }

private:
    Graph& g_;
    const DitConfig& c_;
    const WeightStore& w_;
    Value inv_freq_, pair_axes_;
};

// A prompt's rows through txt_in and every block at t = 0, each layer's keys and values appended to its slot; text
// rows attend causally.
Graph prefix_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    b.rope_tables();
    const std::vector<int> slots = b.slots();
    const Value text = g.input("text", DType::F32, {kT, c.context_dim});
    const Value positions = g.input("positions", DType::I32, {kT, 3});
    const Value time = g.input("timestep", DType::F32, {1, kTimeDim});
    const Builder::Modulation m = b.modulation(time);
    Value x;
    {
        Graph::Scope s(g, "txt_in");
        const Value h = blocks::rms_norm_one_plus(g, text, w, "txt_in.text_norm.weight", static_cast<float>(c.eps));
        x = b.linear(g.gelu_tanh(b.linear(h, "txt_in.in_layer.weight")), "txt_in.out_layer.weight");
    }
    for (int64_t l = 0; l < c.layers; ++l) {
        Graph::Scope s(g, "layers." + std::to_string(l));
        const std::string L = "transformer_blocks." + std::to_string(l) + ".";
        const Builder::Qkv a = b.qkv(L, b.modulated_norm(x, m.scale1), positions);
        const auto [k_all, v_all] = g.kv_cache(slots[static_cast<size_t>(l)], a.k, a.v);
        x = b.finish(L, x, g.attention(a.q, k_all, v_all, b.attrs(true)), m);
    }
    g.output("hidden", x);
    g.validate();
    return g;
}

// A flow step: the latent tokens through img_in and every block, attending to the prefix's keys and their own, then
// norm_out and proj_out: the velocity.
Graph step_program(const DitConfig& c, const WeightStore& w) {
    Graph g;
    Builder b(g, c, w);
    b.rope_tables();
    const std::vector<int> slots = b.slots();
    const Value latents = g.input("latents", DType::F32, {kT, c.in_channels});
    const Value positions = g.input("positions", DType::I32, {kT, 3});
    const Value time = g.input("timestep", DType::F32, {1, kTimeDim});
    const Builder::Modulation m = b.modulation(time);
    Value x = b.linear(latents, "img_in.weight");
    for (int64_t l = 0; l < c.layers; ++l) {
        Graph::Scope s(g, "layers." + std::to_string(l));
        const std::string L = "transformer_blocks." + std::to_string(l) + ".";
        const Builder::Qkv a = b.qkv(L, b.modulated_norm(x, m.scale1), positions);
        const auto [k_cache, v_cache] = g.kv_read(slots[static_cast<size_t>(l)]);
        AttentionAttrs attrs = b.attrs(false);
        attrs.after_cache = true;
        x = b.finish(L, x, g.attention_after_cache(a.q, k_cache, v_cache, a.k, a.v, Value{}, attrs), m);
    }
    {
        Graph::Scope s(g, "norm_out");
        g.output("velocity", b.linear(b.modulated_norm(x, m.scale_out), "proj_out.weight"));
    }
    g.validate();
    return g;
}

// QwenImage21TemporalTimesteps at flow time `sigma`, as the pipeline feeds it: the scheduler's timestep (sigma *
// 1000) over 1000, times time_factor 1000, against exp(-ln(10000) i / 128); cosines then sines, in float32.
HostTensor time_embedding(float sigma) {
    const float t = (sigma * 1000.0f) / 1000.0f * 1000.0f;
    constexpr int64_t half = kTimeDim / 2;
    const auto ln = static_cast<float>(-std::log(10000.0));
    HostTensor e(DType::F32, {1, kTimeDim});
    float* p = e.data<float>();
    for (int64_t i = 0; i < half; ++i) {
        const float freq = std::exp(ln * static_cast<float>(i) / static_cast<float>(half));
        const float arg = t * freq;
        p[i] = std::cos(arg);
        p[half + i] = std::sin(arg);
    }
    return e;
}

}  // namespace

std::vector<graph::Graph> denoiser_programs(const DitConfig& c, const WeightStore& w) {
    std::vector<graph::Graph> out;
    out.push_back(prefix_program(c, w));
    out.push_back(step_program(c, w));
    return out;
}

void prefix_inputs(const DitConfig& c, const HostTensor& rows, TensorMap& inputs) {
    XS_CHECK(rows.dtype() == DType::F32 && rows.rank() == 2 && rows.dim(1) == c.context_dim && rows.dim(0) > 0,
             "qwen_image: a prompt's rows must be f32 [N, ", c.context_dim, "], got ", dims_to_string(rows.shape()));
    const int64_t n = rows.dim(0);
    HostTensor pos(DType::I32, {n, 3});
    for (int64_t i = 0; i < n; ++i) {  // text rows advance all three axes
        for (int64_t a = 0; a < 3; ++a)
            pos.data<int32_t>()[i * 3 + a] = static_cast<int32_t>(i);
    }
    inputs["text"] = rows;
    inputs["positions"] = std::move(pos);
    inputs["timestep"] = time_embedding(0.0f);
}

void step_inputs(const DitConfig& c, const VaeConfig& vae, int64_t width, int64_t height, int64_t prompt_rows,
                 float sigma, const HostTensor& latents, TensorMap& inputs) {
    const int64_t h = height / vae.scale, w = width / vae.scale;
    XS_CHECK(latents.dtype() == DType::F32 && latents.shape() == (Dims{h * w, c.in_channels}),
             "qwen_image: latents of a ", width, "x", height, " image must be f32 [", h * w, ", ", c.in_channels,
             "], got ", dims_to_string(latents.shape()));
    // The image block's frame is the text's length; its rows and columns are centred on zero (QwenImage21Rope).
    HostTensor pos(DType::I32, {h * w, 3});
    int32_t* p = pos.data<int32_t>();
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            int32_t* r = p + (y * w + x) * 3;
            r[0] = static_cast<int32_t>(prompt_rows);
            r[1] = static_cast<int32_t>(y - (h - h / 2));
            r[2] = static_cast<int32_t>(x - (w - w / 2));
        }
    }
    inputs["latents"] = latents;
    inputs["positions"] = std::move(pos);
    inputs["timestep"] = time_embedding(sigma);
}

}  // namespace xs::qwen_image

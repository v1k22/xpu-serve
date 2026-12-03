// Fish Audio S2 Pro's release under the model's weight names: the backbone and the predictor shown in place (a fused
// wqkv as the row ranges of q, k and v, the semantic tokens' head as rows of the embedding table), the codec read from
// codec.pth with its weight norms folded, Snake's 1 / (alpha + 1e-9) computed, its quantizer's output projections
// folded into tables (a code's row is what the decoder adds for it) and its transposed convolutions laid out as their
// phases. A pack (a GGUF import) already holds these names.

#include <cmath>
#include <map>
#include <memory>

#include "io/safetensors.h"
#include "io/torch_checkpoint.h"
#include "models/fish_s2/fish_s2.h"
#include "util/error.h"

namespace xs::fish_s2 {

namespace {

namespace fs = std::filesystem;

class ReleaseWeights final : public WeightStore {
public:
    const TensorView* find(const std::string& name) const override {
        const auto it = views_.find(name);
        return it == views_.end() ? nullptr : &it->second;
    }
    std::vector<std::string> names() const override {
        std::vector<std::string> out;
        for (const auto& [name, view] : views_)
            out.push_back(name);
        return out;
    }

    void show(const std::string& name, const TensorView& v) { views_[name] = v; }
    void own(const std::string& name, HostTensor t) {
        owned_[name] = std::move(t);
        views_[name] = owned_[name].view();
    }

    std::unique_ptr<SafetensorsWeights> model;
    std::unique_ptr<TorchCheckpoint> codec;

private:
    std::map<std::string, TensorView> views_;
    std::map<std::string, HostTensor> owned_;
};

// Rows [begin, end) of a dense tensor's first axis, in place.
TensorView rows(const TensorView& v, int64_t begin, int64_t end, const std::string& what) {
    XS_CHECK(is_float(v.dtype) && !v.shape.empty() && begin >= 0 && begin < end && end <= v.shape[0], "fish_s2: rows ",
             begin, "..", end, " of ", what, " ", dims_to_string(v.shape));
    TensorView out = v;
    out.shape[0] = end - begin;
    const int64_t row = v.numel() / v.shape[0];
    out.data = static_cast<const uint8_t*>(v.data) + static_cast<size_t>(begin * row) * dtype_size(v.dtype);
    return out;
}

class Codec {
public:
    explicit Codec(const TorchCheckpoint& ckpt) : t_(ckpt.tensors()), where_(ckpt.path().string()) {}

    const TensorView& get(const std::string& name) const {
        const auto it = t_.find(name);
        if (it == t_.end()) fail(where_, ": no ", name);
        XS_CHECK(it->second.dtype == DType::F32, where_, ": ", name, " is ", dtype_name(it->second.dtype),
                 ", float32 expected");
        return it->second;
    }
    std::vector<float> values(const std::string& name) const {
        const TensorView& v = get(name);
        const auto* p = static_cast<const float*>(v.data);
        return {p, p + v.numel()};
    }
    bool has(const std::string& name) const { return t_.count(name) != 0; }

    // A convolution's weight [O, I, K] with its weight norm folded: g * v / |v| over all but the first axis. Either
    // name style: <prefix>.conv.parametrizations.weight.original{0,1}, or <prefix>.weight_{g,v}; or a plain weight.
    HostTensor conv(const std::string& prefix) const {
        if (has(prefix + ".conv.weight")) return copy(prefix + ".conv.weight");
        const bool param = has(prefix + ".conv.parametrizations.weight.original0");
        const std::string g = param ? prefix + ".conv.parametrizations.weight.original0" : prefix + ".weight_g";
        const std::string v = param ? prefix + ".conv.parametrizations.weight.original1" : prefix + ".weight_v";
        const TensorView& vv = get(v);
        const std::vector<float> gs = values(g), vs = values(v);
        const int64_t outer = vv.shape[0], inner = vv.numel() / outer;
        XS_CHECK(static_cast<int64_t>(gs.size()) == outer, where_, ": ", g, " does not match ", v);
        HostTensor w(DType::F32, vv.shape);
        for (int64_t o = 0; o < outer; ++o) {
            double norm = 0;
            for (int64_t i = 0; i < inner; ++i)
                norm += static_cast<double>(vs[o * inner + i]) * vs[o * inner + i];
            const double scale = gs[o] / std::sqrt(norm);
            for (int64_t i = 0; i < inner; ++i)
                w.data<float>()[o * inner + i] = static_cast<float>(vs[o * inner + i] * scale);
        }
        return w;
    }
    HostTensor copy(const std::string& name) const {
        const TensorView& v = get(name);
        HostTensor out(DType::F32, v.shape);
        std::copy_n(static_cast<const float*>(v.data), v.numel(), out.data<float>());
        return out;
    }

private:
    const std::map<std::string, TensorView>& t_;
    std::string where_;
};

HostTensor reshaped(HostTensor t, Dims shape) {
    XS_CHECK(numel(shape) == t.numel(), "fish_s2: reshape ", dims_to_string(t.shape()), " to ", dims_to_string(shape));
    HostTensor out(t.dtype(), std::move(shape));
    std::copy_n(t.data<float>(), t.numel(), out.data<float>());
    return out;
}

// [O, I, K] as Conv2d's [O, I, 1, K].
HostTensor conv2d(HostTensor w) {
    const Dims s = w.shape();
    return reshaped(std::move(w), {s[0], s[1], 1, s[2]});
}

void add_codec(ReleaseWeights& out, const Codec& c, const CodecConfig& k) {
    const std::string C = names::kCodec;
    const auto own = [&](const std::string& name, HostTensor t) { out.own(C + name, std::move(t)); };
    const auto show = [&](const std::string& name, const std::string& from) { out.show(C + name, c.get(from)); };
    const auto snake = [&](const std::string& name, const std::string& from) {
        std::vector<float> a = c.values(from);
        HostTensor alpha(DType::F32, {static_cast<int64_t>(a.size())}), beta(DType::F32, alpha.shape());
        for (size_t i = 0; i < a.size(); ++i) {
            alpha.data<float>()[i] = a[i];
            beta.data<float>()[i] = 1.0f / (a[i] + 1e-9f);  // DAC's snake: (alpha + 1e-9).reciprocal() in float32
        }
        own(name + ".alpha", std::move(alpha));
        own(name + ".beta", std::move(beta));
    };
    const auto conv = [&](const std::string& name, const std::string& from) {
        own(name + ".weight", conv2d(c.conv(from)));
        show(name + ".bias", from + ".conv.bias");
    };
    const auto residual = [&](const std::string& name, const std::string& from) {
        snake(name + ".act1", from + ".block.0.alpha");
        conv(name + ".conv1", from + ".block.1");
        snake(name + ".act2", from + ".block.2.alpha");
        conv(name + ".conv2", from + ".block.3");
    };
    const auto convnext = [&](const std::string& name, const std::string& from) {
        own(name + ".dwconv.weight", conv2d(c.copy(from + ".dwconv.conv.weight")));
        show(name + ".dwconv.bias", from + ".dwconv.conv.bias");
        for (const auto& [to, key] :
             {std::pair{"norm", "norm"}, std::pair{"pw1", "pwconv1"}, std::pair{"pw2", "pwconv2"}}) {
            show(name + "." + to + ".weight", from + "." + key + ".weight");
            show(name + "." + to + ".bias", from + "." + key + ".bias");
        }
        show(name + ".gamma", from + ".gamma");
    };
    const auto transformer = [&](const std::string& name, const std::string& from, int64_t layers) {
        const int64_t d = k.heads * k.head_dim;
        for (int64_t i = 0; i < layers; ++i) {
            const std::string L = name + ".layers." + std::to_string(i) + ".";
            const std::string F = from + ".layers." + std::to_string(i) + ".";
            const TensorView& qkv = c.get(F + "attention.wqkv.weight");
            out.show(C + L + "wq.weight", rows(qkv, 0, d, F + "attention.wqkv.weight"));
            out.show(C + L + "wk.weight", rows(qkv, d, 2 * d, F + "attention.wqkv.weight"));
            out.show(C + L + "wv.weight", rows(qkv, 2 * d, 3 * d, F + "attention.wqkv.weight"));
            show(L + "wo.weight", F + "attention.wo.weight");
            show(L + "attention_norm.weight", F + "attention_norm.weight");
            show(L + "attention_scale", F + "attention_layer_scale.gamma");
            show(L + "ffn_norm.weight", F + "ffn_norm.weight");
            show(L + "w1.weight", F + "feed_forward.w1.weight");
            show(L + "w3.weight", F + "feed_forward.w3.weight");
            show(L + "w2.weight", F + "feed_forward.w2.weight");
            show(L + "ffn_scale", F + "ffn_layer_scale.gamma");
        }
        show(name + ".norm.weight", from + ".norm.weight");
    };
    // A quantizer's codebook through its output projection: entry e's row = out_proj(codebook[e]) [entries, latent].
    const auto table = [&](const std::string& q) {
        const HostTensor w = c.conv(q + ".out_proj");  // [latent, dim, 1]
        const std::vector<float> book = c.values(q + ".codebook.weight"), bias = c.values(q + ".out_proj.bias");
        const int64_t latent = w.dim(0), dim = w.dim(1), n = static_cast<int64_t>(book.size()) / dim;
        HostTensor t(DType::F32, {n, latent});
        for (int64_t e = 0; e < n; ++e) {
            for (int64_t o = 0; o < latent; ++o) {
                double s = bias[static_cast<size_t>(o)];
                for (int64_t i = 0; i < dim; ++i)
                    s += static_cast<double>(book[e * dim + i]) * w.data<float>()[o * dim + i];
                t.data<float>()[e * latent + o] = static_cast<float>(s);
            }
        }
        return t;
    };
    // Its input projection [dim, latent] and bias, and the codebook's rows scaled to unit length (F.normalize).
    const auto in_proj = [&](const std::string& q) {
        return reshaped(c.conv(q + ".in_proj"), {k.codebook_dim, k.latent_dim});
    };
    const auto unit_book = [&](const std::string& q) {
        HostTensor b = c.copy(q + ".codebook.weight");
        const int64_t dim = b.dim(1);
        for (int64_t e = 0; e < b.dim(0); ++e) {
            float* row = b.data<float>() + e * dim;
            double n = 0;
            for (int64_t i = 0; i < dim; ++i)
                n += static_cast<double>(row[i]) * row[i];
            const double inv = 1.0 / std::max(std::sqrt(n), 1e-12);
            for (int64_t i = 0; i < dim; ++i)
                row[i] = static_cast<float>(row[i] * inv);
        }
        return b;
    };
    const auto stack = [](const std::vector<HostTensor>& parts) {
        Dims s = parts[0].shape();
        s[0] *= static_cast<int64_t>(parts.size());
        HostTensor out(DType::F32, s);
        int64_t at = 0;
        for (const HostTensor& p : parts) {
            std::copy_n(p.data<float>(), p.numel(), out.data<float>() + at);
            at += p.numel();
        }
        return out;
    };

    const std::string sem = "quantizer.semantic_quantizer.quantizers.0";
    std::vector<HostTensor> tables, ins, books;
    std::vector<float> in_bias;
    for (int64_t i = 0; i < k.residual_codebooks; ++i) {
        const std::string q = "quantizer.quantizer.quantizers." + std::to_string(i);
        tables.push_back(table(q));
        ins.push_back(in_proj(q));
        books.push_back(unit_book(q));
        const std::vector<float> b = c.values(q + ".in_proj.bias");
        in_bias.insert(in_bias.end(), b.begin(), b.end());
    }
    own("quant.semantic.weight", table(sem));
    own("quant.residual.weight", stack(tables));
    own("vq.semantic.in_proj.weight", in_proj(sem));
    show("vq.semantic.in_proj.bias", sem + ".in_proj.bias");
    own("vq.semantic.codebook", unit_book(sem));
    own("vq.residual.in_proj.weight", stack(ins));
    own("vq.residual.in_proj.bias",
        HostTensor::from_vector(DType::F32, {k.residual_codebooks, k.codebook_dim}, in_bias));
    own("vq.residual.codebook", stack(books));

    transformer("post", "quantizer.post_module", k.post_layers);
    transformer("pre", "quantizer.pre_module", k.pre_layers);
    for (size_t i = 0; i < k.quantizer_rates.size(); ++i) {
        const std::string up = "up." + std::to_string(i), from = "quantizer.upsample." + std::to_string(i);
        // ConvTranspose1d's [in, out, r] as rows p * out + o of [r * out, in].
        const HostTensor w = c.copy(from + ".0.conv.weight");
        const int64_t in = w.dim(0), o = w.dim(1), r = w.dim(2);
        HostTensor m(DType::F32, {r * o, in});
        for (int64_t ci = 0; ci < in; ++ci) {
            for (int64_t co = 0; co < o; ++co) {
                for (int64_t p = 0; p < r; ++p)
                    m.data<float>()[(p * o + co) * in + ci] = w.data<float>()[(ci * o + co) * r + p];
            }
        }
        own(up + ".conv.weight", std::move(m));
        show(up + ".conv.bias", from + ".0.conv.bias");
        convnext(up, from + ".1");
        const std::string down = "down." + std::to_string(i), dfrom = "quantizer.downsample." + std::to_string(i);
        own(down + ".conv.weight", conv2d(c.copy(dfrom + ".0.conv.weight")));
        show(down + ".conv.bias", dfrom + ".0.conv.bias");
        convnext(down, dfrom + ".1");
    }

    conv("dac.entry", "decoder.model.0");
    for (size_t b = 0; b < k.decoder_rates.size(); ++b) {
        const std::string blk = "dac.blocks." + std::to_string(b),
                          from = "decoder.model." + std::to_string(b + 1) + ".block";
        snake(blk + ".snake", from + ".0.alpha");
        // ConvTranspose1d's [in, out, 2s] (kernel 2s, stride s) as its phases: row o * s + p of [out * s, in, 1, 2],
        // tap 1 reading x[t] (kernel tap p), tap 0 x[t - 1] (kernel tap p + s).
        const HostTensor w = c.conv(from + ".1");
        const int64_t in = w.dim(0), o = w.dim(1), kk = w.dim(2), s = k.decoder_rates[b];
        XS_CHECK(kk == 2 * s, "fish_s2: ", from, ".1 has ", kk, " taps for stride ", s);
        HostTensor m(DType::F32, {o * s, in, 1, 2});
        for (int64_t ci = 0; ci < in; ++ci) {
            for (int64_t co = 0; co < o; ++co) {
                for (int64_t p = 0; p < s; ++p) {
                    float* dst = m.data<float>() + ((co * s + p) * in + ci) * 2;
                    const float* src = w.data<float>() + (ci * o + co) * kk;
                    dst[1] = src[p];
                    dst[0] = src[p + s];
                }
            }
        }
        own(blk + ".conv.weight", std::move(m));
        show(blk + ".conv.bias", from + ".1.conv.bias");
        for (int r = 0; r < 3; ++r)
            residual(blk + ".res." + std::to_string(r), from + "." + std::to_string(r + 2));
    }
    snake("dac.post_snake", "decoder.model.5.alpha");
    conv("dac.post_conv", "decoder.model.6");

    conv("enc.entry", "encoder.block.0");
    for (size_t b = 0; b < k.encoder_rates.size(); ++b) {
        const std::string blk = "enc.blocks." + std::to_string(b),
                          from = "encoder.block." + std::to_string(b + 1) + ".block";
        for (int r = 0; r < 3; ++r)
            residual(blk + ".res." + std::to_string(r), from + "." + std::to_string(r));
        snake(blk + ".snake", from + ".3.alpha");
        conv(blk + ".conv", from + ".4");
    }
    const std::string last = "encoder.block." + std::to_string(k.encoder_rates.size()) + ".block.5";
    transformer("enc.tfm", last, k.encoder_layers);
    snake("enc.post_snake", "encoder.block." + std::to_string(k.encoder_rates.size() + 1) + ".alpha");
    conv("enc.post_conv", "encoder.block." + std::to_string(k.encoder_rates.size() + 2));
}

}  // namespace

std::unique_ptr<WeightStore> open_release(const fs::path& dir, const Config& cfg) {
    auto st = SafetensorsWeights::open_dir(dir);
    if (!st->contains("text_model.model.embeddings.weight")) return st;  // a pack: the model's names already
    auto out = std::make_unique<ReleaseWeights>();
    const auto get = [&](const std::string& name) -> const TensorView& { return st->get(name); };
    const auto show = [&](const std::string& name, const std::string& from) { out->show(name, get(from)); };
    const auto layer = [&](const std::string& to, const std::string& from, int64_t heads, int64_t kv, int64_t hd,
                           bool qk_norm) {
        const TensorView& qkv = get(from + "attention.wqkv.weight");
        const std::string what = from + "attention.wqkv.weight";
        out->show(to + "self_attn.q_proj.weight", rows(qkv, 0, heads * hd, what));
        out->show(to + "self_attn.k_proj.weight", rows(qkv, heads * hd, (heads + kv) * hd, what));
        out->show(to + "self_attn.v_proj.weight", rows(qkv, (heads + kv) * hd, (heads + 2 * kv) * hd, what));
        show(to + "self_attn.o_proj.weight", from + "attention.wo.weight");
        if (qk_norm) {
            show(to + "self_attn.q_norm.weight", from + "attention.q_norm.weight");
            show(to + "self_attn.k_norm.weight", from + "attention.k_norm.weight");
        }
        show(to + "input_layernorm.weight", from + "attention_norm.weight");
        show(to + "post_attention_layernorm.weight", from + "ffn_norm.weight");
        show(to + "mlp.gate_proj.weight", from + "feed_forward.w1.weight");
        show(to + "mlp.up_proj.weight", from + "feed_forward.w3.weight");
        show(to + "mlp.down_proj.weight", from + "feed_forward.w2.weight");
    };
    const std::string B = names::kBackbone, P = names::kPredictor;
    const qwen3::Config& q = cfg.text;
    show(B + "embed_tokens.weight", "text_model.model.embeddings.weight");
    show(B + "norm.weight", "text_model.model.norm.weight");
    for (int64_t i = 0; i < q.num_layers; ++i) {
        layer(B + "layers." + std::to_string(i) + ".", "text_model.model.layers." + std::to_string(i) + ".",
              q.num_heads, q.num_kv_heads, q.head_dim, true);
    }
    out->show(names::kSemanticHead, rows(get("text_model.model.embeddings.weight"), cfg.semantic_begin,
                                         cfg.semantic_begin + cfg.semantic_codes, "the embedding table"));
    show(names::kCodebookEmbeddings, "audio_decoder.codebook_embeddings.weight");
    const PredictorConfig& p = cfg.predictor;
    show(P + "embed_tokens.weight", "audio_decoder.embeddings.weight");
    show(P + "norm.weight", "audio_decoder.norm.weight");
    out->show(P + "head.weight",
              rows(get("audio_decoder.output.weight"), 0, cfg.codec.residual_codes, "audio_decoder.output.weight"));
    for (int64_t i = 0; i < p.num_layers; ++i) {
        layer(P + "layers." + std::to_string(i) + ".", "audio_decoder.layers." + std::to_string(i) + ".", p.num_heads,
              p.num_kv_heads, p.head_dim, false);
    }
    const fs::path codec = dir / "codec.pth";
    XS_CHECK(fs::exists(codec), "fish_s2: ", dir.string(), " has no codec.pth (the release's codec)");
    out->codec = std::make_unique<TorchCheckpoint>(codec, "generator");
    add_codec(*out, Codec(*out->codec), cfg.codec);
    out->model = std::move(st);
    return out;
}

}  // namespace xs::fish_s2

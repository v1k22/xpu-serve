// The codec of Fish Audio S2 Pro (fish_speech/models/dac/modded_dac.py and rvq.py, causal throughout): its decoder as
// two programs (the tables and the transformer over a step's frames, through KV slots; the rest over a window of
// latent rows) and its encoder as one program over a zero-padded clip.

#include <cmath>
#include <numeric>

#include "models/common/blocks.h"
#include "models/fish_s2/fish_s2.h"
#include "util/error.h"

namespace xs::fish_s2 {

using graph::Graph;
using graph::kT;
using graph::Value;

namespace {

class Builder {
public:
    Builder(Graph& g, const WeightStore& weights, const Config& cfg) : g_(g), w_(weights), cfg_(cfg) {}

    Value w(const std::string& name) { return g_.weight(w_, std::string(names::kCodec) + name); }
    Value w(const std::string& name, const Dims& shape) {
        const Value v = w(name);
        XS_CHECK(g_.type(v).shape == shape, "fish_s2: ", names::kCodec, name, " has shape ",
                 dims_to_string(g_.type(v).shape), ", expected ", dims_to_string(shape));
        return v;
    }

    // A causal 1-D convolution over x [1, C, 1, T] (CausalConvNet): kernel `k`, w [O, C, 1, k] and its bias, padded on
    // the left by (k - 1) * dilation - (stride - 1) (stride > 1 only over a length that is a multiple of it).
    Value conv(Value x, const std::string& name, int64_t out, int64_t k, int64_t dilation = 1, int64_t stride = 1) {
        const int64_t in = g_.type(x).shape[1];
        graph::Conv2dAttrs a;
        a.dilation_w = dilation;
        a.stride_w = stride;
        a.pad_left = (k - 1) * dilation + 1 - stride;
        return g_.conv2d(x, w(name + ".weight", {out, in, 1, k}), w(name + ".bias", {out}), a);
    }

    // DAC's Snake over the channels of [1, C, 1, T].
    Value snake(Value x, const std::string& name) {
        const int64_t c = g_.type(x).shape[1];
        return g_.snake(x, w(name + ".alpha", {c}), w(name + ".beta", {c}), 1);
    }

    // DAC's ResidualUnit: Snake, a causal conv of 7 taps dilated, Snake, a 1 x 1 conv, plus the input.
    Value residual(Value x, const std::string& name, int64_t dilation) {
        const int64_t c = g_.type(x).shape[1];
        Value y = conv(snake(x, name + ".act1"), name + ".conv1", c, 7, dilation);
        y = conv(snake(y, name + ".act2"), name + ".conv2", c, 1);
        return g_.add(x, y);
    }

    // A causal transposed convolution of kernel 2s and stride s (CausalTransConvNet: the last s outputs dropped) over
    // x [1, C, 1, T], as its s phases: one causal conv of two taps (x[t - 1], x[t]) into O * s channels, the row
    // o * s + p making output t * s + p of channel o. w [O * s, C, 1, 2]; bias [O]. Out [1, O, 1, T * s].
    Value transposed(Value x, const std::string& name, int64_t out, int64_t s) {
        const Dims& xs = g_.type(x).shape;
        graph::Conv2dAttrs a;
        a.pad_left = 1;
        const Value y = g_.conv2d(x, w(name + ".weight", {out * s, xs[1], 1, 2}), Value{}, a);
        const Value shuffled = g_.transpose(g_.reshape(y, {out, s, xs[3]}), {0, 2, 1});
        return g_.add(g_.reshape(shuffled, {1, out, 1, xs[3] * s}),
                      g_.reshape(w(name + ".bias", {out}), {1, out, 1, 1}));
    }

    // fish-speech's ConvNeXtBlock over channels-last rows x [T, C]: a causal depthwise conv of 7 taps, LayerNorm, a
    // GELU MLP of 4C, a layer scale, plus the input.
    Value convnext(Value x, const std::string& name) {
        const Dims& xs = g_.type(x).shape;
        const int64_t t = xs[0], c = xs[1];
        graph::Conv2dAttrs a;
        a.groups = c;
        a.pad_left = 6;
        Value y = g_.reshape(g_.transpose(x, {1, 0}), {1, c, 1, t});
        y = g_.conv2d(y, w(name + ".dwconv.weight", {c, 1, 1, 7}), w(name + ".dwconv.bias", {c}), a);
        y = g_.transpose(g_.reshape(y, {c, t}), {1, 0});
        y = g_.layer_norm(y, w(name + ".norm.weight", {c}), w(name + ".norm.bias", {c}), 1e-6f);
        y = g_.add(g_.matmul(y, w(name + ".pw1.weight", {4 * c, c})), w(name + ".pw1.bias", {4 * c}));
        y = g_.gelu(y);
        y = g_.add(g_.matmul(y, w(name + ".pw2.weight", {c, 4 * c})), w(name + ".pw2.bias", {c}));
        return g_.add(x, g_.mul(y, w(name + ".gamma", {c})));
    }

    // WindowLimitedTransformer over rows x [T, C] at positions `pos` (pre-norm layers with layer scales, causal within
    // `window`, KV slots `<label>.layers.<i>`), then its final norm.
    Value transformer(Value x, Value pos, const std::string& name, const std::string& label, int64_t layers,
                      int64_t window) {
        const CodecConfig& k = cfg_.codec;
        const int64_t c = k.heads * k.head_dim;
        const auto eps = static_cast<float>(k.eps);
        const Value freq = g_.constant(blocks::rope_inv_freq(k.rope_theta, k.head_dim, k.head_dim / 2, k.head_dim / 2));
        for (int64_t i = 0; i < layers; ++i) {
            const std::string L = name + ".layers." + std::to_string(i) + ".";
            Graph::Scope s(g_, label + ".layers." + std::to_string(i));
            blocks::AttentionSpec spec;
            spec.heads = k.heads;
            spec.kv_heads = k.heads;
            spec.head_dim = k.head_dim;
            spec.attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(k.head_dim)));
            spec.attrs.sliding_window = window;
            spec.kv_window = window;
            spec.kv_label = label + ".layers." + std::to_string(i);
            spec.rope_interleaved = !cfg_.rope_rotate_half;
            blocks::AttentionParts parts;
            parts.q = blocks::matmul_by(g_, w(L + "wq.weight", {c, c}));
            parts.k = blocks::matmul_by(g_, w(L + "wk.weight", {c, c}));
            parts.v = blocks::matmul_by(g_, w(L + "wv.weight", {c, c}));
            parts.o = blocks::matmul_by(g_, w(L + "wo.weight", {c, c}));
            const Value a = g_.rms_norm(x, w(L + "attention_norm.weight", {c}), eps);
            x = g_.add(x, g_.mul(blocks::attention(g_, spec, parts, a, pos, freq).out, w(L + "attention_scale", {c})));
            const Value m = g_.rms_norm(x, w(L + "ffn_norm.weight", {c}), eps);
            const Value f = blocks::gated_mlp(g_, m, blocks::matmul_by(g_, w(L + "w1.weight", {k.mlp, c})),
                                              blocks::matmul_by(g_, w(L + "w3.weight", {k.mlp, c})),
                                              blocks::matmul_by(g_, w(L + "w2.weight", {c, k.mlp})), blocks::Act::Silu);
            x = g_.add(x, g_.mul(f, w(L + "ffn_scale", {c})));
        }
        return g_.rms_norm(x, w(name + ".norm.weight", {c}), eps);
    }

    Graph& g() { return g_; }

private:
    Graph& g_;
    const WeightStore& w_;
    const Config& cfg_;
};

Value channels_last(Graph& g, Value x) {  // [1, C, 1, T] -> [T, C]
    const Dims& s = g.type(x).shape;
    return g.transpose(g.reshape(x, {s[1], s[3]}), {1, 0});
}

Value channels_first(Graph& g, Value x) {  // [T, C] -> [1, C, 1, T]
    const Dims& s = g.type(x).shape;
    return g.reshape(g.transpose(x, {1, 0}), {1, s[1], 1, s[0]});
}

}  // namespace

int64_t codec_receptive_rows(const CodecConfig& c) {
    // Samples back each causal layer reads, at the rate of its output, summed in samples at the audio's rate (a
    // latent row is samples_per_frame of them), rounded up to whole rows.
    int64_t rate = 1;  // the layer's outputs a latent row
    int64_t back = 0;  // in samples
    const int64_t full = c.samples_per_frame();
    const auto add = [&](int64_t inputs_back, int64_t at_rate) { back += inputs_back * (full / at_rate); };
    for (const int64_t r : c.quantizer_rates) {
        rate *= r;
        add(6, rate);  // the ConvNeXt block's depthwise conv of 7 taps (the transposed conv reads no earlier row)
    }
    add(6, rate);  // the decoder's first conv of 7 taps
    for (const int64_t r : c.decoder_rates) {
        add(1, rate);  // the transposed conv reads its input one step back
        rate *= r;
        add(6 * (1 + 3 + 9), rate);  // three residual units of 7 taps, dilated 1, 3 and 9
    }
    add(6, rate);  // the last conv
    return (back + full - 1) / full;
}

Graph Model::codec_latent() const {
    const CodecConfig& k = cfg_.codec;
    Graph g;
    Builder b(g, *weights_, cfg_);
    const Value semantic = g.input("semantic", DType::I32, {kT});
    const Value residual = g.input("residual", DType::I32, {kT, k.residual_codebooks});  // code + i * residual_codes
    const Value pos = g.input("positions", DType::I32, {kT});
    Value z = g.gather(b.w("quant.semantic.weight", {k.semantic_codes, k.latent_dim}), semantic);
    const Value rest = b.w("quant.residual.weight", {k.residual_codebooks * k.residual_codes, k.latent_dim});
    z = g.add(z, g.reduce_sum(g.gather(rest, residual), 1));
    g.output("latent", b.transformer(z, pos, "post", "codec.post", k.post_layers, k.post_window));
    return g;
}

Graph Model::codec_audio(int64_t rows) const {
    XS_CHECK(rows > spec_.codec_halo, "fish_s2: a codec window of ", rows, " rows for a receptive field of ",
             spec_.codec_halo);
    const CodecConfig& k = cfg_.codec;
    const int64_t c = k.latent_dim;
    Graph g;
    Builder b(g, *weights_, cfg_);
    Value x = g.input("latent", DType::F32, {rows, c});
    for (size_t i = 0; i < k.quantizer_rates.size(); ++i) {
        const std::string up = "up." + std::to_string(i);
        Graph::Scope s(g, up);
        const int64_t r = k.quantizer_rates[k.quantizer_rates.size() - 1 - i];
        const int64_t t = g.type(x).shape[0];
        // A transposed conv of kernel and stride r reads one row: row p * C + o of its weight makes output t * r + p.
        x = g.reshape(g.matmul(x, b.w(up + ".conv.weight", {r * c, c})), {t * r, c});
        x = g.add(x, b.w(up + ".conv.bias", {c}));
        x = b.convnext(x, up);
    }
    x = channels_first(g, x);
    {
        Graph::Scope s(g, "dac");
        x = b.conv(x, "dac.entry", k.decoder_dim, 7);
        int64_t ch = k.decoder_dim;
        for (size_t i = 0; i < k.decoder_rates.size(); ++i) {
            const std::string blk = "dac.blocks." + std::to_string(i);
            Graph::Scope s2(g, blk);
            x = b.transposed(b.snake(x, blk + ".snake"), blk + ".conv", ch / 2, k.decoder_rates[i]);
            ch /= 2;
            for (int r = 0; r < 3; ++r)
                x = b.residual(x, blk + ".res." + std::to_string(r), r == 0 ? 1 : r == 1 ? 3 : 9);
        }
        x = g.tanh(b.conv(b.snake(x, "dac.post_snake"), "dac.post_conv", 1, 7));
    }
    g.output("audio", g.reshape(x, {rows * spec_.samples_per_frame}));
    return g;
}

// The encoder in four stages, as its attention runs through KV slots (over a step's rows, kT) and its convolutions
// over static lengths: (0) the clip's convolutions to the latent rate, (1) the last block's transformer, (2) the
// output conv and the quantizer's downsampling, (3) its transformer and the nearest codebook entries. The static
// stages run over the longest clip; every layer is causal, so the zeros past a shorter clip change none of its rows.
std::vector<Graph> Model::reference_encoder() const {
    const CodecConfig& k = cfg_.codec;
    const int64_t samples = spec_.reference_frames * spec_.samples_per_frame;
    const int64_t rows = samples / k.hop();
    std::vector<Graph> stages(4);
    {
        Graph& g = stages[0];
        Builder b(g, *weights_, cfg_);
        Value x = b.conv(g.input("audio", DType::F32, {1, 1, 1, samples}), "enc.entry", k.encoder_dim, 7);
        int64_t ch = k.encoder_dim;
        for (size_t i = 0; i < k.encoder_rates.size(); ++i) {
            const std::string blk = "enc.blocks." + std::to_string(i);
            Graph::Scope s(g, blk);
            for (int r = 0; r < 3; ++r)
                x = b.residual(x, blk + ".res." + std::to_string(r), r == 0 ? 1 : r == 1 ? 3 : 9);
            const int64_t stride = k.encoder_rates[i];
            x = b.conv(b.snake(x, blk + ".snake"), blk + ".conv", 2 * ch, 2 * stride, 1, stride);
            ch *= 2;
        }
        XS_CHECK(ch == k.latent_dim && g.type(x).shape[3] == rows, "fish_s2: the codec's encoder ends at ",
                 dims_to_string(g.type(x).shape));
        g.output("out", channels_last(g, x));
    }
    {
        Graph& g = stages[1];
        Builder b(g, *weights_, cfg_);
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value x = g.input("in", DType::F32, {kT, k.latent_dim});
        g.output("out", b.transformer(x, pos, "enc.tfm", "codec.enc", k.encoder_layers, k.encoder_window));
    }
    {
        Graph& g = stages[2];
        Builder b(g, *weights_, cfg_);
        Value x = channels_first(g, g.input("in", DType::F32, {rows, k.latent_dim}));
        x = b.conv(b.snake(x, "enc.post_snake"), "enc.post_conv", k.latent_dim, 3);
        for (size_t i = 0; i < k.quantizer_rates.size(); ++i) {
            const std::string down = "down." + std::to_string(i);
            Graph::Scope s(g, down);
            const int64_t r = k.quantizer_rates[i];
            x = b.conv(x, down + ".conv", k.latent_dim, r, 1, r);
            x = channels_first(g, b.convnext(channels_last(g, x), down));
        }
        XS_CHECK(g.type(x).shape[3] == spec_.reference_frames, "fish_s2: the quantizer's downsampling gives ",
                 dims_to_string(g.type(x).shape));
        g.output("out", channels_last(g, x));
    }
    Graph& g = stages[3];
    Builder b(g, *weights_, cfg_);
    const Value pos = g.input("positions", DType::I32, {kT});
    const Value z = b.transformer(g.input("in", DType::F32, {kT, k.latent_dim}), pos, "pre", "codec.pre", k.pre_layers,
                                  k.pre_window);
    // The nearest codebook entry by cosine similarity (DAC's VectorQuantize.decode_latents: the codebooks are stored
    // unit length, so the largest dot product with the projection), then what the decoder's table gives for it taken
    // off the residual: the semantic codebook, then the residual ones in turn.
    Graph::Scope s(g, "vq");
    const int64_t d = k.codebook_dim;
    std::vector<Value> codes;
    const auto pick = [&](Value e, Value book) { return blocks::argmax_rows(g, g.matmul(e, book)); };
    const Value sem = pick(
        g.add(g.matmul(z, b.w("vq.semantic.in_proj.weight", {d, k.latent_dim})), b.w("vq.semantic.in_proj.bias", {d})),
        b.w("vq.semantic.codebook", {k.semantic_codes, d}));
    codes.push_back(sem);
    Value residual = g.add(z, g.scale(g.gather(b.w("quant.semantic.weight"), sem), -1.0f));
    const int64_t n = k.residual_codebooks;
    const Value in_w = b.w("vq.residual.in_proj.weight", {n * d, k.latent_dim});
    const Value in_b = b.w("vq.residual.in_proj.bias", {n, d});
    const Value books = b.w("vq.residual.codebook", {n * k.residual_codes, d});
    const Value tables = b.w("quant.residual.weight", {n * k.residual_codes, k.latent_dim});
    for (int64_t i = 0; i < n; ++i) {
        const Value e =
            g.add(g.matmul(residual, g.slice(in_w, 0, i * d, (i + 1) * d)), g.reshape(g.slice(in_b, 0, i, i + 1), {d}));
        const Value code = pick(e, g.slice(books, 0, i * k.residual_codes, (i + 1) * k.residual_codes));
        codes.push_back(code);
        if (i + 1 < n) {
            const Value table = g.slice(tables, 0, i * k.residual_codes, (i + 1) * k.residual_codes);
            residual = g.add(residual, g.scale(g.gather(table, code), -1.0f));
        }
    }
    std::vector<Value> columns;
    for (const Value v : codes)
        columns.push_back(g.reshape(v, {kT, 1}));
    g.output("codes", g.concat(columns, 1));
    return stages;
}

void Model::codec_latent_inputs(std::span<const int32_t> codes, int64_t begin, int64_t end, TensorMap& inputs) const {
    const CodecConfig& k = cfg_.codec;
    const int64_t n_cb = spec_.codebooks;
    const int64_t n = end - begin;
    XS_CHECK(begin >= 0 && n > 0 && static_cast<int64_t>(codes.size()) >= end * n_cb, "fish_s2: frames ", begin, "..",
             end, " of ", codes.size() / static_cast<size_t>(n_cb));
    HostTensor sem(DType::I32, {n}), res(DType::I32, {n, k.residual_codebooks}), pos(DType::I32, {n});
    for (int64_t f = 0; f < n; ++f) {
        const int32_t* row = codes.data() + (begin + f) * n_cb;
        sem.data<int32_t>()[f] = row[0];
        for (int64_t i = 0; i < k.residual_codebooks; ++i) {
            res.data<int32_t>()[f * k.residual_codebooks + i] = row[1 + i] + static_cast<int32_t>(i * k.residual_codes);
        }
        pos.data<int32_t>()[f] = static_cast<int32_t>(begin + f);
    }
    inputs["semantic"] = std::move(sem);
    inputs["residual"] = std::move(res);
    inputs["positions"] = std::move(pos);
}

void Model::codec_audio_inputs(const HostTensor& latent, TensorMap& inputs) const {
    XS_CHECK(latent.rank() == 2 && latent.dim(0) > spec_.codec_halo && latent.dim(1) == spec_.latent_width,
             "fish_s2: a codec window of ", dims_to_string(latent.shape()));
    inputs["latent"] = latent;
}

void Model::reference_inputs(size_t stage, std::span<const float> samples, const HostTensor* previous, int64_t frames,
                             TensorMap& inputs) const {
    const int64_t n = spec_.reference_frames * spec_.samples_per_frame;
    const int64_t per_frame = spec_.samples_per_frame / cfg_.codec.hop();  // encoder rows a frame
    XS_CHECK(frames > 0 && frames <= spec_.reference_frames && static_cast<int64_t>(samples.size()) <= n,
             "fish_s2: a reference of ", samples.size(), " samples, ", frames, " frames");
    XS_CHECK(stage < 4 && (stage == 0 || previous != nullptr), "fish_s2: reference stage ", stage);
    const auto rows_of = [&](int64_t want, int64_t of) {  // the first `want` rows of `previous`, zero-padded to `of`
        const int64_t width = previous->dim(1);
        XS_CHECK(previous->rank() == 2 && previous->dim(0) >= std::min(want, of), "fish_s2: reference stage ", stage,
                 " fed ", dims_to_string(previous->shape()));
        HostTensor t(DType::F32, {of, width});
        std::copy_n(previous->data<float>(), std::min(want, previous->dim(0)) * width, t.data<float>());
        return t;
    };
    const auto positions = [&](int64_t count) {
        std::vector<int32_t> p(static_cast<size_t>(count));
        std::iota(p.begin(), p.end(), 0);
        inputs["positions"] = HostTensor::from_vector(DType::I32, {count}, p);
    };
    const int64_t rows = n / cfg_.codec.hop();
    switch (stage) {
        case 0: {
            HostTensor audio(DType::F32, {1, 1, 1, n});
            std::copy(samples.begin(), samples.end(), audio.data<float>());
            inputs["audio"] = std::move(audio);
            break;
        }
        case 1:
        case 3: {
            const int64_t count = stage == 1 ? frames * per_frame : frames;
            inputs["in"] = rows_of(count, count);
            positions(count);
            break;
        }
        default:
            inputs["in"] = rows_of(frames * per_frame, rows);
    }
}

}  // namespace xs::fish_s2

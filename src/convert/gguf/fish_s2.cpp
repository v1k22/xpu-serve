// GGUF architecture "qwen3" as llama.cpp's converter writes Fish Audio S2 Pro (conversion/fish_s2.py and drama3.py:
// FishS2TextModel, FishS2MmprojModel), imported for models/fish_s2/: the backbone from the model file (a Qwen3
// decoder; its vocabulary has the speech tokens <|semantic:0|> ... <|semantic:4095|> and <|voice|>), the code
// predictor and the codec from the mmproj file (clip, projector types fish_s2_gen and fish_s2_spkenc), under the names
// models/fish_s2/fish_s2.h gives them. A Qwen3 file without the speech tokens (a language model) is refused by name.
//
// What the converter changed, and what the import does about it:
// - names: mapped back.
// - q and k of every head (the backbone's, the predictor's and the codec's transformers), and the backbone's q and k
//   norms, reordered from pairs of adjacent channels to rotate-half order (llama.cpp rotates the NeoX way): kept as
//   stored, and config.json says so (xs_rope_rotate_half), so the model rotates the same way.
// - the semantic tokens' rows of the embedding table stored again in the mmproj (a.gen.code.out_embd: the head the
//   backbone's logits are read from), the predictor's head cut to the residual codebooks' 1024 entries, the codebook
//   embeddings as one [codebooks, 4096, hidden] tensor: the model's own tensors, as stored.
// - the codec (codec.pth): weight norms folded, Snake's 1 / (alpha + 1e-9) stored beside alpha, the quantizer's
//   output projections folded into tables and its codebooks scaled to unit length (the model's layout); the encoder's
//   convolutions stored taps-major ([K / stride, out, stride * in]) and its depthwise ones [K, channels], put back to
//   [out, in, 1, K]; the transposed convolutions stored as ConvTranspose1d's [in, out, K], laid out as their phases
//   (the model's layout).
// - config.json is fish_qwen3_omni's, from both files' metadata; the codec has none (fixed in the model code, every
//   shape checked).

#include <set>

#include "convert/gguf/architecture.h"
#include "convert/gguf/layout.h"
#include "util/error.h"

namespace xs::gguf_import {
namespace {

constexpr std::string_view kArch = "qwen3";
constexpr std::string_view kClip = "clip";

const std::set<std::string_view> kKnownKeys = {
    "block_count",          "context_length",          "embedding_length", "feed_forward_length",
    "attention.head_count", "attention.head_count_kv", "rope.freq_base",   "attention.layer_norm_rms_epsilon",
    "attention.key_length", "attention.value_length",
};
const std::set<std::string_view> kClipKeys = {
    "has_gen_audio_encoder",
    "gen.audio.projector_type",
    "gen.audio.projection_dim",
    "gen.audio.embedding_length",
    "gen.audio.feed_forward_length",
    "gen.audio.block_count",
    "gen.audio.attention.head_count",
    "gen.audio.attention.head_count_kv",
    "gen.audio.attention.layer_norm_epsilon",
    "has_audio_encoder",
    "audio.projector_type",
    "audio.projection_dim",
    "audio.num_mel_bins",
    "audio.block_count",
    "audio.embedding_length",
    "audio.feed_forward_length",
    "audio.attention.head_count",
    "audio.attention.layer_norm_epsilon",
};

std::string key(std::string_view rest) {
    return str_cat(kArch, ".", rest);
}

// The codec's fixed shapes (models/fish_s2 CodecConfig).
constexpr int64_t kLatent = 1024, kDecoder = 1536, kEncoder = 64, kMlp = 3072, kSemantic = 4096, kResidual = 1024;
constexpr int64_t kResidualBooks = 9, kBookDim = 8, kPostLayers = 8, kPreLayers = 8, kEncLayers = 4;
constexpr int64_t kDecoderRates[] = {8, 8, 4, 2};
constexpr int64_t kEncoderRates[] = {2, 4, 8, 8};

// ConvTranspose1d's [in, out, r] with kernel r and stride r, as rows p * out + o of [r * out, in].
std::vector<float> one_step_phases(const std::vector<float>& w, const Dims& stored) {
    const int64_t in = stored[0], out = stored[1], r = stored[2];
    std::vector<float> m(w.size());
    for (int64_t ci = 0; ci < in; ++ci)
        for (int64_t co = 0; co < out; ++co)
            for (int64_t p = 0; p < r; ++p)
                m[static_cast<size_t>((p * out + co) * in + ci)] = w[static_cast<size_t>((ci * out + co) * r + p)];
    return m;
}

// ConvTranspose1d's [in, out, 2s] (kernel 2s, stride s) as its phases, [out * s, in, 1, 2]: row o * s + p, tap 1
// reading x[t] (kernel tap p), tap 0 x[t - 1] (kernel tap p + s).
std::vector<float> two_step_phases(const std::vector<float>& w, const Dims& stored) {
    const int64_t in = stored[0], out = stored[1], k = stored[2], s = k / 2;
    std::vector<float> m(w.size());
    for (int64_t ci = 0; ci < in; ++ci)
        for (int64_t co = 0; co < out; ++co)
            for (int64_t p = 0; p < s; ++p) {
                const size_t dst = static_cast<size_t>(((co * s + p) * in + ci) * 2);
                const size_t src = static_cast<size_t>((ci * out + co) * k);
                m[dst + 1] = w[src + static_cast<size_t>(p)];
                m[dst] = w[src + static_cast<size_t>(p + s)];
            }
    return m;
}

// A convolution stored taps-major [K / S, out, S * in] (conv_wb in drama3.py) put back to [out, in, 1, K].
template <int64_t S>
std::vector<float> taps_back(const std::vector<float>& w, const Dims& stored) {
    const int64_t steps = stored[0], out = stored[1], in = stored[2] / S, k = steps * S;
    std::vector<float> m(w.size());
    for (int64_t j = 0; j < steps; ++j)
        for (int64_t o = 0; o < out; ++o)
            for (int64_t p = 0; p < S; ++p)
                for (int64_t i = 0; i < in; ++i)
                    m[static_cast<size_t>((o * in + i) * k + j * S + p)] =
                        w[static_cast<size_t>((j * out + o) * S * in + p * in + i)];
    return m;
}

// A depthwise convolution stored [K, channels] put back to [channels, 1, 1, K].
std::vector<float> depthwise_back(const std::vector<float>& w, const Dims& stored) {
    const int64_t k = stored[0], c = stored[1];
    std::vector<float> m(w.size());
    for (int64_t j = 0; j < k; ++j)
        for (int64_t ch = 0; ch < c; ++ch)
            m[static_cast<size_t>(ch * k + j)] = w[static_cast<size_t>(j * c + ch)];
    return m;
}

const FloatReorder kOneStep{"a transposed convolution of one step as its phases", one_step_phases};
const FloatReorder kTwoStep{"a transposed convolution of two steps as its phases", two_step_phases};
const FloatReorder kTaps1{"a convolution back from taps-major", taps_back<1>};
const FloatReorder kTaps2{"a convolution back from taps-major (stride 2)", taps_back<2>};
const FloatReorder kTaps4{"a convolution back from taps-major (stride 4)", taps_back<4>};
const FloatReorder kTaps8{"a convolution back from taps-major (stride 8)", taps_back<8>};
const FloatReorder kDepthwise{"a depthwise convolution back from [taps, channels]", depthwise_back};

const FloatReorder* taps(int64_t stride) {
    switch (stride) {
        case 1:
            return &kTaps1;
        case 2:
            return &kTaps2;
        case 4:
            return &kTaps4;
        case 8:
            return &kTaps8;
        default:
            fail("fish_s2: a convolution of stride ", stride);
    }
}

// A tensor stored [out, in, K] that the pack holds as Conv2d's [out, in, 1, K].
Entry conv(Dims stored, const std::string& name) {
    Dims shape{stored[0], stored[1], 1, stored[2]};
    return Entry{std::move(stored), {Piece{name, std::move(shape)}}};
}

// The backbone's layer.
Entries backbone_layer(int64_t i, int64_t h, int64_t heads, int64_t kv, int64_t hd, int64_t ffn) {
    const std::string L = "model.layers." + std::to_string(i) + ".", A = L + "self_attn.";
    Entries e;
    e["attn_norm.weight"] = one({h}, L + "input_layernorm.weight");
    e["attn_q.weight"] = one({heads * hd, h}, A + "q_proj.weight");
    e["attn_k.weight"] = one({kv * hd, h}, A + "k_proj.weight");
    e["attn_v.weight"] = one({kv * hd, h}, A + "v_proj.weight");
    e["attn_output.weight"] = one({h, heads * hd}, A + "o_proj.weight");
    e["attn_q_norm.weight"] = one({hd}, A + "q_norm.weight");
    e["attn_k_norm.weight"] = one({hd}, A + "k_norm.weight");
    e["ffn_norm.weight"] = one({h}, L + "post_attention_layernorm.weight");
    e["ffn_gate.weight"] = one({ffn, h}, L + "mlp.gate_proj.weight");
    e["ffn_up.weight"] = one({ffn, h}, L + "mlp.up_proj.weight");
    e["ffn_down.weight"] = one({h, ffn}, L + "mlp.down_proj.weight");
    return e;
}

// A codec transformer's layer: `from` its tensors' prefix in the file, `to` the pack's.
void codec_layer(Entries& e, const std::string& from, const std::string& to) {
    const int64_t c = kLatent;
    e[from + "attn_q.weight"] = one({c, c}, to + "wq.weight");
    e[from + "attn_k.weight"] = one({c, c}, to + "wk.weight");
    e[from + "attn_v.weight"] = one({c, c}, to + "wv.weight");
    e[from + "attn_out.weight"] = one({c, c}, to + "wo.weight");
    e[from + "ln1.weight"] = one({c}, to + "attention_norm.weight");
    e[from + "ls1.weight"] = one({c}, to + "attention_scale");
    e[from + "ln2.weight"] = one({c}, to + "ffn_norm.weight");
    e[from + "ffn_gate.weight"] = one({kMlp, c}, to + "w1.weight");
    e[from + "ffn_up.weight"] = one({kMlp, c}, to + "w3.weight");
    e[from + "ffn_down.weight"] = one({c, kMlp}, to + "w2.weight");
    e[from + "ls2.weight"] = one({c}, to + "ffn_scale");
}

// A ConvNeXt block (the quantizer's upsampling and downsampling).
void convnext(Entries& e, const std::string& from, const std::string& to, Entry dwconv) {
    const int64_t c = kLatent;
    e[from + "dwconv.weight"] = std::move(dwconv);
    e[from + "dwconv.bias"] = one({c}, to + "dwconv.bias");
    e[from + "norm.weight"] = one({c}, to + "norm.weight");
    e[from + "norm.bias"] = one({c}, to + "norm.bias");
    e[from + "pw1.weight"] = one({4 * c, c}, to + "pw1.weight");
    e[from + "pw1.bias"] = one({4 * c}, to + "pw1.bias");
    e[from + "pw2.weight"] = one({c, 4 * c}, to + "pw2.weight");
    e[from + "pw2.bias"] = one({c}, to + "pw2.bias");
    e[from + "gamma"] = one({c}, to + "gamma");
}

void snake(Entries& e, const std::string& from, const std::string& to, int64_t c) {
    e[from + ".alpha"] = one({c}, to + ".alpha");
    e[from + ".beta"] = one({c}, to + ".beta");
}

// A residual unit of DAC's: `encoder` convolutions stored taps-major, else as [out, in, K].
void residual(Entries& e, const std::string& from, const std::string& to, int64_t c, bool encoder) {
    snake(e, from + "act1", to + "act1", c);
    snake(e, from + "act2", to + "act2", c);
    if (encoder) {
        e[from + "conv1.weight"] = reordered({7, c, c}, to + "conv1.weight", {c, c, 1, 7}, &kTaps1);
        e[from + "conv2.weight"] = reordered({1, c, c}, to + "conv2.weight", {c, c, 1, 1}, &kTaps1);
    } else {
        e[from + "conv1.weight"] = conv({c, c, 7}, to + "conv1.weight");
        e[from + "conv2.weight"] = conv({c, c, 1}, to + "conv2.weight");
    }
    e[from + "conv1.bias"] = one({c}, to + "conv1.bias");
    e[from + "conv2.bias"] = one({c}, to + "conv2.bias");
}

struct Predictor {
    int64_t hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, codebooks = 0, codes = 0;
};

Layout projector_layout(const Predictor& p) {
    Layout l;
    Entries& e = l.top;
    const int64_t h = p.hidden;
    e["a.gen.code.out_embd.weight"] = one({kSemantic, h}, "semantic_head.weight");
    e["a.gen.code.embd.weight"] =
        Entry{{p.codebooks, p.codes, h}, {Piece{"codebook_embeddings.weight", {p.codebooks * p.codes, h}}}};
    e["a.gen.code.tok_embd.weight"] = one({p.codes, h}, "predictor.embed_tokens.weight");
    e["a.gen.code.output_norm.weight"] = one({h}, "predictor.norm.weight");
    e["a.gen.code.head.weight"] = one({kResidual, h}, "predictor.head.weight");
    for (int64_t i = 0; i < p.layers; ++i) {
        const std::string F = str_cat("a.gen.code.blk.", i, "."), L = str_cat("predictor.layers.", i, ".");
        const std::string A = L + "self_attn.";
        e[F + "ln1.weight"] = one({h}, L + "input_layernorm.weight");
        e[F + "attn_q.weight"] = one({p.heads * p.head_dim, h}, A + "q_proj.weight");
        e[F + "attn_k.weight"] = one({p.kv_heads * p.head_dim, h}, A + "k_proj.weight");
        e[F + "attn_v.weight"] = one({p.kv_heads * p.head_dim, h}, A + "v_proj.weight");
        e[F + "attn_out.weight"] = one({h, p.heads * p.head_dim}, A + "o_proj.weight");
        e[F + "ln2.weight"] = one({h}, L + "post_attention_layernorm.weight");
        e[F + "ffn_gate.weight"] = one({p.ffn, h}, L + "mlp.gate_proj.weight");
        e[F + "ffn_up.weight"] = one({p.ffn, h}, L + "mlp.up_proj.weight");
        e[F + "ffn_down.weight"] = one({h, p.ffn}, L + "mlp.down_proj.weight");
    }

    // The codec's decoder.
    const std::string C = "codec.";
    e["a.gen.wav.quant.first.codebook.weight"] = one({kSemantic, kLatent}, C + "quant.semantic.weight");
    e["a.gen.wav.quant.rest.codebook.weight"] =
        Entry{{kResidualBooks, kResidual, kLatent},
              {Piece{C + "quant.residual.weight", {kResidualBooks * kResidual, kLatent}}}};
    for (int64_t i = 0; i < kPostLayers; ++i)
        codec_layer(e, str_cat("a.gen.wav.tfm.blk.", i, "."), str_cat(C, "post.layers.", i, "."));
    e["a.gen.wav.tfm.output_norm.weight"] = one({kLatent}, C + "post.norm.weight");
    for (int64_t i = 0; i < 2; ++i) {
        const std::string F = str_cat("a.gen.wav.up.blk.", i, "."), T = str_cat(C, "up.", i, ".");
        e[F + "conv.weight"] = reordered({kLatent, kLatent, 2}, T + "conv.weight", {2 * kLatent, kLatent}, &kOneStep);
        e[F + "conv.bias"] = one({kLatent}, T + "conv.bias");
        convnext(e, F, T, Entry{{kLatent, 1, 7}, {Piece{T + "dwconv.weight", {kLatent, 1, 1, 7}}}});
    }
    e["a.gen.wav.dac.entry.weight"] = conv({kDecoder, kLatent, 7}, C + "dac.entry.weight");
    e["a.gen.wav.dac.entry.bias"] = one({kDecoder}, C + "dac.entry.bias");
    int64_t ch = kDecoder;
    for (int64_t b = 0; b < 4; ++b) {
        const std::string F = str_cat("a.gen.wav.dac.blk.", b, "."), T = str_cat(C, "dac.blocks.", b, ".");
        const int64_t s = kDecoderRates[b], out = ch / 2;
        snake(e, F + "snake", T + "snake", ch);
        e[F + "conv.weight"] = reordered({ch, out, 2 * s}, T + "conv.weight", {out * s, ch, 1, 2}, &kTwoStep);
        e[F + "conv.bias"] = one({out}, T + "conv.bias");
        for (int64_t r = 0; r < 3; ++r)
            residual(e, str_cat(F, "res.", r, "."), str_cat(T, "res.", r, "."), out, false);
        ch = out;
    }
    snake(e, "a.gen.wav.dac.post_snake", C + "dac.post_snake", ch);
    e["a.gen.wav.dac.post_conv.weight"] = conv({1, ch, 7}, C + "dac.post_conv.weight");
    e["a.gen.wav.dac.post_conv.bias"] = one({1}, C + "dac.post_conv.bias");

    // The codec's encoder, for voice cloning.
    e["a.codec.enc.entry.weight"] = reordered({7, kEncoder, 1}, C + "enc.entry.weight", {kEncoder, 1, 1, 7}, &kTaps1);
    e["a.codec.enc.entry.bias"] = one({kEncoder}, C + "enc.entry.bias");
    ch = kEncoder;
    for (int64_t b = 0; b < 4; ++b) {
        const std::string F = str_cat("a.codec.enc.blk.", b, "."), T = str_cat(C, "enc.blocks.", b, ".");
        const int64_t s = kEncoderRates[b];
        for (int64_t r = 0; r < 3; ++r)
            residual(e, str_cat(F, "res.", r, "."), str_cat(T, "res.", r, "."), ch, true);
        snake(e, F + "snake", T + "snake", ch);
        e[F + "conv.weight"] = reordered({2, 2 * ch, s * ch}, T + "conv.weight", {2 * ch, ch, 1, 2 * s}, taps(s));
        e[F + "conv.bias"] = one({2 * ch}, T + "conv.bias");
        ch *= 2;
    }
    for (int64_t i = 0; i < kEncLayers; ++i)
        codec_layer(e, str_cat("a.blk.", i, "."), str_cat(C, "enc.tfm.layers.", i, "."));
    e["a.post_ln.weight"] = one({kLatent}, C + "enc.tfm.norm.weight");
    snake(e, "a.codec.enc.post_snake", C + "enc.post_snake", kLatent);
    e["a.codec.enc.post_conv.weight"] =
        reordered({3, kLatent, kLatent}, C + "enc.post_conv.weight", {kLatent, kLatent, 1, 3}, &kTaps1);
    e["a.codec.enc.post_conv.bias"] = one({kLatent}, C + "enc.post_conv.bias");
    for (int64_t i = 0; i < 2; ++i) {
        const std::string F = str_cat("a.codec.down.blk.", i, "."), T = str_cat(C, "down.", i, ".");
        e[F + "conv.weight"] =
            reordered({1, kLatent, 2 * kLatent}, T + "conv.weight", {kLatent, kLatent, 1, 2}, &kTaps2);
        e[F + "conv.bias"] = one({kLatent}, T + "conv.bias");
        convnext(e, F, T, reordered({7, kLatent}, T + "dwconv.weight", {kLatent, 1, 1, 7}, &kDepthwise));
    }
    for (int64_t i = 0; i < kPreLayers; ++i) {
        codec_layer(e, str_cat("a.blk.", kEncLayers + i, "."), str_cat(C, "pre.layers.", i, "."));
    }
    e["a.codec.pre_norm.weight"] = one({kLatent}, C + "pre.norm.weight");
    e["a.codec.vq.first.in_proj.weight"] = one({kBookDim, kLatent}, C + "vq.semantic.in_proj.weight");
    e["a.codec.vq.first.in_proj.bias"] = one({kBookDim}, C + "vq.semantic.in_proj.bias");
    e["a.codec.vq.first.codebook.weight"] = one({kSemantic, kBookDim}, C + "vq.semantic.codebook");
    e["a.codec.vq.rest.in_proj.weight"] =
        Entry{{kResidualBooks, kBookDim, kLatent},
              {Piece{C + "vq.residual.in_proj.weight", {kResidualBooks * kBookDim, kLatent}}}};
    e["a.codec.vq.rest.in_proj.bias"] = one({kResidualBooks, kBookDim}, C + "vq.residual.in_proj.bias");
    e["a.codec.vq.rest.codebook.weight"] =
        Entry{{kResidualBooks, kResidual, kBookDim},
              {Piece{C + "vq.residual.codebook", {kResidualBooks * kResidual, kBookDim}}}};
    return l;
}

class FishS2 final : public Architecture {
public:
    std::string_view name() const override { return kArch; }

    ImportPlan plan(const gguf::File& f) const override {
        refuse_unknown_keys(f, kArch, kKnownKeys);
        const bool speech = has_token(f, "<|semantic:0|>") && has_token(f, "<|voice|>");
        if (!speech) {
            fail("GGUF architecture 'qwen3' is read as Fish Audio S2 Pro's backbone (a vocabulary with <|semantic:0|> ",
                 "and <|voice|>); a Qwen3 language model from a GGUF file is not supported yet");
        }
        if (f.find_tensor("output.weight") != nullptr)
            fail(kArch, ": an output layer of its own (untied) is not S2 Pro's");
        const int64_t h = positive(f, kArch, key("embedding_length")), layers = positive(f, kArch, key("block_count"));
        const int64_t heads = positive(f, kArch, key("attention.head_count"));
        const int64_t kv = positive(f, kArch, key("attention.head_count_kv"));
        const int64_t hd = positive(f, kArch, key("attention.key_length"));
        const int64_t ffn = positive(f, kArch, key("feed_forward_length"));
        XS_CHECK(positive(f, kArch, key("attention.value_length")) == hd, kArch, ": keys and values of other widths");
        const int64_t vocab = static_cast<int64_t>(f.get("tokenizer.ggml.tokens").strings().size());
        Layout l;
        l.top["token_embd.weight"] = one({vocab, h}, "model.embed_tokens.weight");
        l.top["output_norm.weight"] = one({h}, "model.norm.weight");
        for (int64_t i = 0; i < layers; ++i)
            l.blocks.push_back(backbone_layer(i, h, heads, kv, hd, ffn));
        l.block_kind = [](int64_t) { return std::string("decoder layer"); };

        ImportPlan p;
        p.kind = ImportPlan::Kind::Speech;
        nlohmann::ordered_json text;
        text["model_type"] = "fish_qwen3";
        text["dim"] = h;
        text["n_layer"] = layers;
        text["n_head"] = heads;
        text["n_local_heads"] = kv;
        text["head_dim"] = hd;
        text["intermediate_size"] = ffn;
        text["norm_eps"] = config_number(f.get(key("attention.layer_norm_rms_epsilon")));
        text["rope_base"] = config_number(f.get(key("rope.freq_base")));
        text["max_seq_len"] = positive(f, kArch, key("context_length"));
        text["vocab_size"] = vocab;
        text["tie_word_embeddings"] = true;
        text["attention_qk_norm"] = true;
        p.config["architectures"] = {"FishQwen3OmniForCausalLM"};
        p.config["model_type"] = "fish_qwen3_omni";
        p.config["text_config"] = std::move(text);
        p.config["semantic_start_token_id"] = token_id(f, kArch, "<|semantic:0|>");
        p.config["semantic_end_token_id"] = token_id(f, kArch, "<|semantic:4095|>");
        p.config["eos_token_id"] = token_id(f, kArch, "<|im_end|>");
        p.config["audio_pad_token_id"] = token_id(f, kArch, "<|audio_pad|>");
        p.config["xs_rope_rotate_half"] = true;
        map_tensors(f, kArch, l, p);
        return p;
    }

    bool reads_projector() const override { return true; }
    bool needs_projector() const override { return true; }

    // The code predictor and the codec, and config.json's audio_decoder_config.
    void add_projector(ImportPlan& p, const gguf::File& f, const gguf::File& projector) const override {
        refuse_unknown_keys(projector, kClip, kClipKeys);
        const gguf::Value* gen = projector.find("clip.gen.audio.projector_type");
        const gguf::Value* enc = projector.find("clip.audio.projector_type");
        if (gen == nullptr || gen->as_string() != "fish_s2_gen") {
            fail(kArch, ": the mmproj file is not S2 Pro's code predictor and codec (clip.gen.audio.projector_type ",
                 gen == nullptr ? std::string("none") : std::string(gen->as_string()), ", fish_s2_gen expected)");
        }
        if (enc == nullptr || enc->as_string() != "fish_s2_spkenc") {
            fail(kArch, ": the mmproj file has no codec encoder (clip.audio.projector_type fish_s2_spkenc)");
        }
        Predictor pr;
        pr.hidden = positive(projector, kClip, "clip.gen.audio.embedding_length");
        pr.layers = positive(projector, kClip, "clip.gen.audio.block_count");
        pr.heads = positive(projector, kClip, "clip.gen.audio.attention.head_count");
        pr.kv_heads = positive(projector, kClip, "clip.gen.audio.attention.head_count_kv");
        pr.ffn = positive(projector, kClip, "clip.gen.audio.feed_forward_length");
        const gguf::TensorInfo* q = projector.find_tensor("a.gen.code.blk.0.attn_q.weight");
        const gguf::TensorInfo* embd = projector.find_tensor("a.gen.code.embd.weight");
        XS_CHECK(q != nullptr && embd != nullptr && embd->shape().size() == 3, kArch,
                 ": the mmproj file has no code predictor (a.gen.code.*)");
        pr.head_dim = q->shape()[0] / pr.heads;
        pr.codebooks = embd->shape()[0];
        pr.codes = embd->shape()[1];
        XS_CHECK(pr.hidden == positive(f, kArch, key("embedding_length")) && pr.codes == kSemantic, kArch,
                 ": a code predictor ", pr.hidden, " wide over ", pr.codes, " codes for a backbone ",
                 positive(f, kArch, key("embedding_length")), " wide");
        nlohmann::ordered_json a;
        a["model_type"] = "fish_qwen3_audio_decoder";
        a["dim"] = pr.hidden;
        a["text_dim"] = pr.hidden;
        a["n_layer"] = pr.layers;
        a["n_head"] = pr.heads;
        a["n_local_heads"] = pr.kv_heads;
        a["head_dim"] = pr.head_dim;
        a["intermediate_size"] = pr.ffn;
        a["norm_eps"] = config_number(projector.get("clip.gen.audio.attention.layer_norm_epsilon"));
        // The predictor's RoPE base is not in the file: the backbone's (fish-speech builds both from one config).
        a["rope_base"] = p.config["text_config"]["rope_base"];
        a["vocab_size"] = pr.codes;
        a["num_codebooks"] = pr.codebooks;
        a["max_seq_len"] = pr.codebooks + 1;
        a["attention_qk_norm"] = false;
        p.config["audio_decoder_config"] = std::move(a);
        std::vector<const gguf::TensorInfo*> all;
        for (const gguf::TensorInfo& t : projector.tensors())
            all.push_back(&t);
        map_tensors(all, kClip, projector_layout(pr), p);
    }

private:
    static bool has_token(const gguf::File& f, std::string_view text) {
        const gguf::Value* v = f.find("tokenizer.ggml.tokens");
        if (v == nullptr) return false;
        for (const std::string_view t : v->strings()) {
            if (t == text) return true;
        }
        return false;
    }
};

}  // namespace

const Architecture& fish_s2() {
    static const FishS2 a;
    return a;
}

}  // namespace xs::gguf_import

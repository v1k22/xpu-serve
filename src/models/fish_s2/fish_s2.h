#pragma once

// Fish Audio S2 Pro (fishaudio/s2-pro: config.json model_type "fish_qwen3_omni"; fish-speech's DualARTransformer,
// fish_speech/models/text2semantic/llama.py, and its codec, fish_speech/models/dac/ with modded_dac_vq.yaml and
// codec.pth). Text to speech at 44.1 kHz, as vLLM-Omni serves it:
//
// - Backbone (the slow AR): Qwen3 (36 layers, RMS-normed q and k, RoPE over pairs of adjacent channels) over the
//   prompt, then one row a frame: the token <|semantic:c|> of the frame's codebook-0 code c plus the sum of the
//   frame's ten codebook embeddings, divided by sqrt(11). Its tied head is read on the semantic tokens and <|im_end|>
//   alone (the rest are masked out by the reference), the end of the speech.
// - Code predictor (the fast AR): a 4-layer decoder over [the backbone's normed state, codebook 0's code, ...] that
//   picks codebooks 1 to 9 one after another, from the first 1024 entries of its head (the residual codebooks' size).
// - Codec: the frames' codes through the residual quantizer's tables (summed), an 8-layer causal transformer over a
//   window of 128 frames, two causal transposed convolutions with ConvNeXt blocks (4x up) and DAC's causal decoder
//   (8 x 8 x 4 x 2 up, Snake activations, residual units of dilated convolutions): 2048 samples a frame. For voice
//   cloning, its encoder: DAC's causal encoder, a windowed transformer, two downsampling ConvNeXt blocks, another
//   transformer and the quantizer's nearest codebook entries (by cosine similarity), the semantic codebook and nine
//   residual ones.
//
// Weights: the release (model*.safetensors, the backbone and the predictor in bfloat16; codec.pth, the codec in
// float32 with weight norms) read in place where it can be (checkpoint.cpp), or a pack of llama.cpp's GGUF files
// (convert/gguf/fish_s2.cpp), both under the names below. A GGUF file's q and k rows of every head come in rotate-half
// order (llama.cpp's converter reorders them), which config.json then says ("xs_rope_rotate_half").

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/qwen3/qwen3.h"
#include "models/speech_model.h"

namespace xs::fish_s2 {

struct PredictorConfig {
    int64_t hidden_size = 0;
    int64_t num_layers = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t intermediate_size = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 0;
    int64_t codebook_size = 0;  // its embedding table's rows (codebook 0's codes)
    int64_t num_codebooks = 0;
};

// The codec (codec.pth has no config of its own: modded_dac_vq.yaml's values). Every weight's shape is checked
// against these when the model loads.
struct CodecConfig {
    int sample_rate = 44100;
    int64_t encoder_dim = 64;
    std::vector<int64_t> encoder_rates{2, 4, 8, 8};
    int64_t latent_dim = 1024;  // encoder_dim * 2^4
    int64_t decoder_dim = 1536;
    std::vector<int64_t> decoder_rates{8, 8, 4, 2};
    std::vector<int64_t> quantizer_rates{2, 2};  // the quantizer's downsampling (and upsampling) around its tables
    int64_t semantic_codes = 4096;
    int64_t residual_codes = 1024;
    int64_t residual_codebooks = 9;
    int64_t codebook_dim = 8;
    // The transformers: 1024 wide, 16 heads of 64, a SwiGLU of 3072, layer scales, RoPE base 10000, causal windows.
    int64_t heads = 16;
    int64_t head_dim = 64;
    int64_t mlp = 3072;
    double rope_theta = 10000;
    double eps = 1e-5;
    int64_t post_layers = 8, post_window = 128;        // after the tables (decoding)
    int64_t pre_layers = 8, pre_window = 128;          // before them (encoding)
    int64_t encoder_layers = 4, encoder_window = 512;  // the encoder's last block
    int64_t hop() const;                               // encoder samples per latent row: 512
    int64_t samples_per_frame() const;                 // hop times the quantizer's rates: 2048
};

struct Config {
    qwen3::Config text;
    PredictorConfig predictor;
    CodecConfig codec;
    int32_t semantic_begin = 0;     // <|semantic:0|>
    int64_t semantic_codes = 0;     // tokens <|semantic:0|> ...
    int32_t im_end = 0;             // the end of the speech (config.json's eos_token_id)
    bool rope_rotate_half = false;  // q and k rows of every head reordered for rotate-half RoPE (a GGUF import)
};

// config.json of fish_qwen3_omni. Refuses by name what the model code does not implement (attention biases, a mixture
// of experts, q / k norms in the predictor, untied embeddings, ...).
Config parse_config(const nlohmann::json& config, const std::string& where);

// The weights' names (the pack's, and what the release is shown as).
namespace names {
inline constexpr const char* kBackbone = "model.";                                // qwen3::Decoder's prefix
inline constexpr const char* kSemanticHead = "semantic_head.weight";              // [semantic codes, hidden]
inline constexpr const char* kCodebookEmbeddings = "codebook_embeddings.weight";  // [codebooks * 4096, hidden]
inline constexpr const char* kPredictor = "predictor.";  // embed_tokens, layers.<i> (Qwen3's names), norm, head
inline constexpr const char* kCodec = "codec.";
}  // namespace names

class Model final : public SpeechModel {
public:
    Model(Config config, std::unique_ptr<WeightStore> weights, std::string id, std::string tokenizer_dir);

    const SpeechModelSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *weights_; }
    const Config& config() const { return cfg_; }

    std::vector<graph::Graph> programs() const override;
    graph::Graph codec_audio(int64_t rows) const override;
    std::vector<graph::Graph> reference_encoder() const override;

    SpeechRows prompt(const tok::Tokenizer& tokenizer, std::string_view text,
                      std::span<const SpeechVoice> voices) const override;
    void append_frame(SpeechRows& rows, std::span<const int32_t> codes) const override;
    void backbone_inputs(const SpeechRows& rows, int64_t begin, int64_t end, TensorMap& inputs) const override;
    void predictor_first_inputs(const HostTensor& hidden, int32_t code0, TensorMap& inputs) const override;
    void predictor_next_inputs(int64_t index, int32_t code, TensorMap& inputs) const override;
    void predictor_frame_inputs(const HostTensor& hidden, int32_t code0, HostTensor draws,
                                TensorMap& inputs) const override;
    void codec_latent_inputs(std::span<const int32_t> codes, int64_t begin, int64_t end,
                             TensorMap& inputs) const override;
    void codec_audio_inputs(const HostTensor& latent, TensorMap& inputs) const override;
    void reference_inputs(size_t stage, std::span<const float> samples, const HostTensor* previous, int64_t frames,
                          TensorMap& inputs) const override;

private:
    graph::Graph backbone() const;
    graph::Graph predictor(bool first) const;
    graph::Graph predictor_frame() const;
    graph::Graph codec_latent() const;

    Config cfg_;
    std::unique_ptr<WeightStore> weights_;
    SpeechModelSpec spec_;
};

// The codec's audio layers' receptive field: latent rows before a row that its samples read (codec_halo).
int64_t codec_receptive_rows(const CodecConfig& c);

// The release's weights (a snapshot of fishaudio/s2-pro: model*.safetensors and codec.pth) under the names above.
std::unique_ptr<WeightStore> open_release(const std::filesystem::path& dir, const Config& config);

// <dir> holds fish_qwen3_omni: the release, or a pack of it.
std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config);

}  // namespace xs::fish_s2

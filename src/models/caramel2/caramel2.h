#pragma once

// Caramel-2 (naklecha/caramel-2, Apache-2.0): 1.1B autoregressive flow-matching TTS at 48 kHz.
//   - base_lm: 14-layer GQA transformer (hidden=2048, inter=3072, heads=16, kv_heads=2, LongRoPE)
//   - residual_lm: 4-layer GQA transformer (hidden=2048, inter=3072, no RoPE) + FSQ bottleneck (512, scale=9)
//   - feat_encoder: 12-layer non-causal PatchEncoder (hidden=1024, inter=4096, 4 frames/patch + CLS)
//   - estimator: 12-layer non-causal FlowEstimator (hidden=1024, inter=4096, APG projected CFG ODE)
//   - vocoder: causal 48 kHz DAC-like vocoder (rates [8,6,5,2,2,2] = 1920 samples/frame, 7680 samples/patch = 160 ms)
//   - voices.safetensors: precomputed KV prefixes for caramel-2-female and caramel-2-male.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/speech_model.h"

namespace xs::caramel2 {

inline constexpr int32_t kBosId = 1;
inline constexpr int32_t kAudioStartId = 101;
inline constexpr int32_t kPause200Id = 73442;
inline constexpr int32_t kPause500Id = 73443;
inline constexpr int32_t kPause900Id = 73444;

struct BackboneConfig {
    int64_t vocab_size = 73448;
    int64_t hidden_size = 2048;
    int64_t intermediate_size = 3072;
    int64_t num_layers = 14;
    int64_t num_heads = 16;
    int64_t num_kv_heads = 2;
    int64_t head_dim = 128;
    float rms_eps = 1e-5f;
    double rope_theta = 10000.0;
    int64_t max_pos = 32768;
    int64_t rope_orig_max_pos = 32768;
    std::vector<double> rope_short_factor;
    std::vector<double> rope_long_factor;
    int64_t residual_layers = 4;
    bool residual_no_rope = true;
};

struct SmallTransformerConfig {
    int64_t hidden_size = 1024;
    int64_t intermediate_size = 4096;
    int64_t num_layers = 12;
    int64_t num_heads = 16;
    int64_t head_dim = 128;
};

struct Config {
    int sample_rate = 48000;
    int64_t patch_size = 4;
    int64_t feat_dim = 64;
    int64_t max_length = 8192;
    int64_t fsq_dim = 512;
    int64_t fsq_scale = 9;
    BackboneConfig backbone;
    SmallTransformerConfig encoder;
    SmallTransformerConfig flow;
    std::vector<int64_t> vocoder_rates = {8, 6, 5, 2, 2, 2};

    int64_t samples_per_frame() const {
        int64_t p = 1;
        for (int64_t r : vocoder_rates) p *= r;
        return p;
    }
};

// Precomputed reference KV prefix for one built-in voice, transposed to [ref_len, layers * kv_heads, head_dim] F32.
struct VoicePrefix {
    std::string name;
    int64_t ref_len = 0;
    HostTensor bk;  // [ref_len, base_layers * kv_heads, head_dim] F32
    HostTensor bv;
    HostTensor rk;  // [ref_len, residual_layers * kv_heads, head_dim] F32
    HostTensor rv;
    std::vector<float> vec;  // [feat_dim]
};

struct CheckpointData {
    std::unique_ptr<WeightStore> weights;
    std::map<std::string, VoicePrefix> voices;
    std::vector<std::string> voice_names;  // "default" first, then sorted voice names
    std::string default_voice;             // "caramel-2-female"
};

bool is_checkpoint(const std::filesystem::path& dir);
Config parse_config(const nlohmann::json& j);

// Resolves OpenAI `instructions` (tone name like "happy" or custom description) into Caramel-2's "(desc)text" prompt.
std::string resolve_tone_prompt(std::string_view text, std::string_view instructions);

// Normalizes whitespace, wraps with BOS / pause tags / AUDIO_START.
std::vector<int32_t> tokenize_text(const tok::Tokenizer& tokenizer, std::string_view text,
                                   std::string_view instructions);

// Computes Caramel-2's cosine125_180 guidance schedule: t_span [n_steps + 1], w [n_steps], zero_steps.
void guidance_schedule(int n_steps, std::vector<float>& t_span, std::vector<float>& weights, int& zero_steps);

// Sinusoidal timestep embedding [dim] matching FlowEstimator._sin_emb.
std::vector<float> sinusoidal_embedding(float val, int64_t dim);

// LongRoPE inverse frequencies [head_dim / 2] matching RotaryTable.
HostTensor long_rope_inv_freq(const BackboneConfig& b, int64_t head_dim);

// Receptive field of CaramelVocoder in latent frames (for exact causal windowing).
int64_t vocoder_receptive_frames(const std::vector<int64_t>& rates);

CheckpointData load_checkpoint(const std::filesystem::path& dir, const Config& cfg);
std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json);

}  // namespace xs::caramel2

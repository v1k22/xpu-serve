#pragma once

// TelegramMessenger/TinyASR (Zipformer v9a + TDT/LSTM and Zapformer v10 + TDT):
//   Supports all 38 language packs from checkpoints/float32/<pack>/ (both model.safetensors and
//   model.dequantized.safetensors):
//     - Zipformer v9a (12 packs, incl. en-ru-uk, en-es-it-pt, fr-de, hi-mr-ur, zh, ar):
//       Conv2dSubsampling + ConvNeXt + 6 downsampled U-Net Zipformer stacks + TDT/LSTM transducer
//     - Zapformer v10 (26 packs, incl. ja, ko, vi, nl-sv-no-da-is-af, ta-te-kn-ml, am):
//       ZapEmbed + ConvNeXt + 4 downsampled Zapformer stacks (causal seq norm + weighted mean) + TDT conv2 transducer

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio/audio.h"
#include "engine/types.h"
#include "models/transcriber_model.h"

namespace xs::tiny_asr {

enum class Arch : uint8_t {
    Zipformer = 0,
    Zapformer = 1,
};

enum class Units : uint8_t {
    Word = 0,
    Char = 1,
    Khmer = 2,
};

struct StackConfig {
    int64_t num_layers = 0;
    int64_t downsampling_factor = 1;
    int64_t encoder_dim = 0;
    int64_t feedforward_dim = 0;
    int64_t num_heads = 4;
    int64_t query_head_dim = 32;
    int64_t value_head_dim = 12;
    int64_t pos_head_dim = 4;
    int64_t cnn_module_kernel = 31;
};

struct LangInfo {
    std::string code;
    std::string full_stop = ".";
    std::string own;
    Units units = Units::Word;
    std::string ends;
    std::string trim;
    std::vector<int32_t> allowed_ids;  // vocabulary IDs this language may emit (ids[0] == blank_id)
};

struct Config {
    Arch arch = Arch::Zipformer;
    std::string format;  // TZF3, TZF5, TZF6, TZF7
    int64_t n_stacks = 0;
    int64_t pos_dim = 48;
    int64_t decoder_dim = 512;
    int64_t joiner_dim = 512;
    int64_t context_size = 2;
    int64_t dec_conv2_k = 0;
    int64_t output_downsampling_factor = 2;
    int32_t blank_id = 0;
    int64_t shared = 32;
    int64_t lang_size = 1024;
    bool first_block_all = true;
    int64_t vocab_size = 0;

    std::vector<StackConfig> stacks;
    std::vector<LangInfo> langs;
    std::vector<std::string> pieces;

    int64_t d0() const { return stacks.empty() ? 0 : stacks[0].encoder_dim; }
    int64_t max_ds() const;
    int64_t enc_dim() const;
};

// Returns true if `dir` is a TinyASR float32 checkpoint folder (config.json + tokens.json + weights).
bool is_checkpoint(const std::filesystem::path& dir);

// Parses TinyASR config.json and tokens.json into Config (including per-language allowed token tables).
Config parse_config(const nlohmann::json& config_json, const nlohmann::json& tokens_json);

// Resolves a requested language code/name (empty -> lang 0) to its index in cfg.langs.
size_t resolve_language(const Config& cfg, std::string_view language);

// --- Audio frontend (Kaldi 80-bin log-mel filterbank, matching tinyasr fbank.rs) ---

constexpr int kSampleRate = 16000;
constexpr int kMelBins = 80;
constexpr int kTailSilenceSamples = 12800;  // 0.8 s tail silence so transducer flushes final word
constexpr double kMaxSegmentSeconds = 15.0;  // split_at_quiet searches +/- 5 s, keeping chunks <= 20 s

// Computes Kaldi 80-bin log-mel filterbank frames [num_frames, 80] row-major for 16 kHz mono f32 audio.
// Matches kaldi-native-fbank / tinyasr fbank.rs (25 ms Povey window, 10 ms hop, 512-pt FFT, 20..7600 Hz,
// DC removal, 0.97 pre-emphasis, snip_edges=false with mirrored edge reflection).
std::vector<float> extract_fbank(std::span<const float> audio_16k, int64_t* num_frames_out);

// --- TDT / RNN-T token + detokenization ---

struct EmittedToken {
    int32_t id = 0;
    int32_t frame = 0;  // 25 Hz encoder output frame index (40 ms per frame)
    float logp = 0.0f;
};

// Converts emitted tokens for one segment into words (with 0.32 s transducer lag compensation) and text.
struct DecodedSegment {
    std::string text;
    std::vector<TimedWord> words;
};

DecodedSegment detokenize_segment(const Config& cfg, size_t lang_idx, std::span<const EmittedToken> tokens,
                                  double segment_offset_s, double segment_audio_s);

// Groups timed words into sentence/pause segments (for verbose_json, srt, vtt).
std::vector<TimedSegment> build_segments(std::span<const TimedWord> words, bool no_space,
                                         std::string_view fallback_text, double total_seconds);

// --- TDT / RNN-T Decoder + Joiner ---

class TransducerDecoder {
public:
    TransducerDecoder(const Config& cfg, const WeightStore& weights);
    ~TransducerDecoder();
    TransducerDecoder(TransducerDecoder&&) noexcept;
    TransducerDecoder& operator=(TransducerDecoder&&) noexcept;

    // Decodes projected encoder output `enc_proj` [num_frames, joiner_dim] into emitted tokens.
    // `beam` <= 1 runs TDT/RNN-T greedy; `beam` > 1 runs TDT/RNN-T beam search (default 4).
    std::vector<EmittedToken> decode(const float* enc_proj, int64_t num_frames, size_t lang_idx, int beam = 4) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Loads a TinyASR model (Zipformer v9a or Zapformer v10) from `dir`.
std::unique_ptr<TranscriberModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json);

}  // namespace xs::tiny_asr

#pragma once

// OpenAI's speech API for a text-to-speech model, as vLLM-Omni serves it (docs/serving/speech_api.md, its Fish Speech
// S2 Pro adapter):
//   POST /v1/audio/speech {"input", "model"?, "voice"? ("default" or an uploaded voice; also as {"id"} or "speaker"),
//     "response_format"? ("wav" default | "pcm" | "flac" | "mp3" | "opus"), "speed"? (0.25 to 4), "sample_rate"?,
//     "stream"?, "stream_format"? ("sse" | "audio"), "ref_audio"? (a data: URL of a WAV, MP3 or FLAC clip) with
//     "ref_text", "max_new_tokens"? (frames), "seed"? (the model's default when absent: the same text gives the same
//     audio), "temperature"?, "repetition_penalty"?, "extra_params"? ({"temperature", "top_p", "top_k",
//     "repetition_penalty"}), "cache_salt"?, "watermarking"?}
//   A voice per speaker (beyond vLLM-Omni, whose S2 Pro takes one reference; fish-speech's own API takes several):
//     "voice", "ref_audio" and "ref_text" as arrays, entry i speaker i's (<|speaker:i|>): "default" or an uploaded
//     voice; a clip; its transcript (null or "" for none). A speaker takes a clip or an uploaded voice, not both;
//     errors name the entry ("voice[1]"); entries that name nothing may run past the model's speakers.
//   -> the audio (Content-Type audio/wav, audio/pcm, audio/flac, audio/mpeg or audio/ogg) with x-audio-sample-rate,
//      x-audio-channels, x-audio-duration-seconds, x-audio-truncated, the x-vllm-omni-*-tokens usage and a
//      Server-Timing header; streamed raw (stream_format "audio": a WAV header with unknown sizes, then 16-bit PCM)
//      or as speech.audio.delta / speech.audio.done / speech.audio.error Server-Sent Events.
//   GET /v1/audio/voices, POST /v1/audio/voices (multipart: audio_sample, consent, name, ref_text?,
//     speaker_description?), DELETE /v1/audio/voices/{name}: uploaded voices, kept across restarts.
// A speed change runs on the finished audio (a phase vocoder, vLLM-Omni's), then a resampling to sample_rate. Opus
// takes no 44.1 kHz audio: without a sample_rate it is resampled to 48 kHz. What the model cannot do is refused by
// name (Qwen3-TTS's fields, instructions, remote or local reference files, timestamps), and so is a field the API
// does not have. Errors are 400s with OpenAI's error body naming the field.

#include <cstdint>
#include <optional>
#include <string>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "server/openai_request.h"
#include "speech/service.h"

namespace xs::server {

struct SpeechApiRequest {
    SpeechRequest speech;                     // its references are set from `references` when a call runs
    std::vector<SpeechReference> references;  // a speaker's clip or uploaded voice each, speakers in increasing order
    std::string format = "wav";
    int sample_rate = 0;  // 0: the model's (opus: 48000)
    double speed = 1.0;
    enum class Stream { None, Sse, Audio };
    Stream stream = Stream::None;
};

// Throws InvalidRequest naming the field.
SpeechApiRequest parse_speech_request(const RequestJson& body, const SpeechModelSpec& spec, const VoiceStore& voices);

// The audio of a finished request in its format and rate (the speed change, the resampling, the encoding). Throws
// InvalidRequest for what the audio cannot be written as.
struct EncodedSpeech {
    std::vector<uint8_t> bytes;
    int sample_rate = 0;
    int64_t samples = 0;  // after the speed change and the resampling
};
EncodedSpeech encode_speech(std::span<const float> samples, int model_rate, const SpeechApiRequest& request);

class SpeechHandlers {
public:
    explicit SpeechHandlers(SpeechService& service) : service_(service) {}
    void speech(const httplib::Request& req, httplib::Response& res) const;
    void voices(const httplib::Request& req, httplib::Response& res) const;
    void upload_voice(const httplib::Request& req, httplib::Response& res) const;
    void delete_voice(const httplib::Request& req, httplib::Response& res) const;
    void models(const httplib::Request& req, httplib::Response& res, int64_t created) const;

private:
    SpeechService& service_;
};

}  // namespace xs::server

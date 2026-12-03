#pragma once

// FLAC, MP3 and Opus files for OpenAI's /v1/audio/speech, written as vLLM-Omni writes them: soundfile.write into an
// io.BytesIO, which is libsndfile. libsndfile is opened at run time ("libsndfile.so.1"), so it is neither a build
// dependency nor needed by a server that never encodes these formats.

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace xs::audio {

// vLLM-Omni's response formats "flac" (FLAC, 16-bit PCM), "mp3" (MPEG layer III) and "opus" (Opus in Ogg).
enum class Encoding { Flac, Mp3, Opus };

// Whether libsndfile could be loaded and can write `e` (nullopt), or why not (a message naming the library or the
// format). The first call opens an empty file of each format; the answers are kept.
std::optional<std::string> encoder_unavailable(Encoding e);

// Mono samples in [-1, 1] as a file of that format, the bytes soundfile.write gives for the same float32 input with
// the same libsndfile and codec libraries: soundfile's calls (clipping on, all frames written as float, the file
// closed), libsndfile's default settings.
// Opus files differ from soundfile's only in the Ogg stream serial number (and so the page checksums), which
// libsndfile draws at random per file. Opus takes 8, 12, 16, 24 or 48 kHz and MP3 the MPEG rates (8, 11.025, 12,
// 16, 22.05, 24, 32, 44.1 or 48 kHz); other rates are refused naming the rate, so the caller resamples first. Throws
// naming the library, the format and libsndfile's message when it cannot write. Safe to call from several threads at
// once (MP3 encodes then run one at a time, see sndfile_encode.cpp).
std::vector<uint8_t> encode(std::span<const float> samples, int sample_rate, Encoding e);

}  // namespace xs::audio

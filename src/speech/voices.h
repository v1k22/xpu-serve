#pragma once

// Uploaded voices (vLLM-Omni's /v1/audio/voices): a clip of a voice with its transcript, kept by name in a directory so
// that they outlive the server (a voice a file of mono float32 samples, <name>.f32, beside <name>.json with its
// sample rate and what the upload said), and a request names one as its "voice" to clone it. Names are stored
// lower-case, as vLLM-Omni looks them up. Thread-safe.

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "audio/audio.h"

namespace xs {

struct Voice {
    std::string name;
    std::string consent;
    int64_t created_at = 0;  // seconds since the epoch
    std::string mime_type;
    int64_t file_size = 0;  // of the uploaded file
    std::string ref_text;   // empty: none given
    std::string speaker_description;
    audio::Audio clip;
};

class VoiceStore {
public:
    // Reads the voices `dir` holds (created when missing). `reserved`: names a voice may not take (the model's own).
    VoiceStore(std::filesystem::path dir, std::vector<std::string> reserved, size_t max_voices = 1000);

    // vLLM-Omni's entry of a voice: name, consent, created_at, mime_type, file_size, and ref_text and
    // speaker_description when given.
    static nlohmann::ordered_json entry(const Voice& v);
    std::vector<Voice> list() const;  // by name, without their clips
    std::optional<Voice> get(const std::string& name) const;
    // Stores `v` (its name lower-cased), replacing a voice of that name. Throws xs::Error naming what is wrong: an
    // empty or reserved name, a name that is not a file name, too many voices.
    Voice add(Voice v);
    bool remove(const std::string& name);

private:
    std::filesystem::path dir_;
    std::vector<std::string> reserved_;
    size_t max_voices_;
    mutable std::mutex mutex_;
    std::map<std::string, Voice> voices_;  // clips held in memory: a few seconds each
};

}  // namespace xs

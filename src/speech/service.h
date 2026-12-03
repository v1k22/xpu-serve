#pragma once

// A text-to-speech model behind a server: one device thread that generates requests in arrival order, after a
// warm-up (until then ready() is false and calls wait), and the uploaded voices. A voice's clip is encoded once and
// its frames kept (by name and upload time) for the requests that name it, and so is a request's own clip (by its
// samples' hash), for the requests that send it again. The server is written against this class
// with any functions that generate and encode, so it is tested without a model.

#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>

#include "speech/runner.h"
#include "speech/voices.h"

namespace xs {

struct SpeechCall {
    SpeechResult result;
    double queue_ms = 0;  // from submission until the device thread took it
};

class SpeechService {
public:
    using GenerateFn = std::function<SpeechResult(const SpeechRequest&, const AudioSink&)>;
    using EncodeFn = std::function<std::vector<int32_t>(std::span<const float>, int)>;

    // `generate` and `encode` run on the service's thread, after `warm_up` (may be empty).
    SpeechService(SpeechModelSpec spec, GenerateFn generate, EncodeFn encode, std::function<void()> warm_up,
                  std::unique_ptr<VoiceStore> voices);
    static std::unique_ptr<SpeechService> create(std::unique_ptr<SpeechRunner> runner,
                                                 std::unique_ptr<VoiceStore> voices, bool warm_up = true);
    ~SpeechService();
    SpeechService(const SpeechService&) = delete;
    SpeechService& operator=(const SpeechService&) = delete;

    const SpeechModelSpec& spec() const { return spec_; }
    bool ready() const;
    VoiceStore& voices() { return *voices_; }

    // Blocks until the audio is made; `sink` takes it in pieces on the service's thread as it comes. A reference's
    // clip is encoded once: its frames are kept by its cache_key (an uploaded voice's) or by its content. Throws what
    // generation threw.
    SpeechCall generate(const SpeechRequest& request, const AudioSink& sink = {});

private:
    struct Job;
    void loop();
    std::vector<int32_t> frames_of(const std::string& key, std::span<const float> samples, int rate);

    SpeechModelSpec spec_;
    GenerateFn generate_;
    EncodeFn encode_;
    std::function<void()> warm_up_;
    std::unique_ptr<VoiceStore> voices_;
    std::unique_ptr<SpeechRunner> runner_;  // when created from one
    // Encoded clips, most recent first: (an uploaded voice's name and upload time, or a clip's hash) -> frames.
    std::list<std::pair<std::string, std::vector<int32_t>>> frames_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Job*> queue_;
    bool ready_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace xs

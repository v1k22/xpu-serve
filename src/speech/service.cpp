#include "speech/service.h"

#include <chrono>
#include <future>

#include "audio/audio.h"
#include "util/error.h"
#include "util/log.h"

namespace xs {

namespace {

constexpr size_t kEncodedVoices = 64;  // voices whose frames stay in memory

}  // namespace

struct SpeechService::Job {
    const SpeechRequest& request;
    const AudioSink& sink;
    const Voice* voice;
    std::chrono::steady_clock::time_point submitted;
    std::promise<SpeechCall> done;
};

SpeechService::SpeechService(SpeechModelSpec spec, GenerateFn generate, EncodeFn encode, std::function<void()> warm_up,
                             std::unique_ptr<VoiceStore> voices)
    : spec_(std::move(spec)),
      generate_(std::move(generate)),
      encode_(std::move(encode)),
      warm_up_(std::move(warm_up)),
      voices_(std::move(voices)),
      thread_([this] { loop(); }) {}

std::unique_ptr<SpeechService> SpeechService::create(std::unique_ptr<SpeechRunner> runner,
                                                     std::unique_ptr<VoiceStore> voices, bool warm_up) {
    SpeechRunner* r = runner.get();
    std::function<void()> warm;
    if (warm_up) {
        warm = [r] {
            const double ms = r->warm_up();
            log::info("speech model ", r->spec().id, ": warmed up in ", static_cast<int64_t>(ms), " ms");
        };
    }
    auto service = std::make_unique<SpeechService>(
        r->spec(), [r](const SpeechRequest& q, const AudioSink& sink) { return r->generate(q, sink); },
        [r](std::span<const float> samples, int rate) { return r->encode_reference(samples, rate); }, std::move(warm),
        std::move(voices));
    service->runner_ = std::move(runner);
    return service;
}

SpeechService::~SpeechService() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    thread_.join();
}

bool SpeechService::ready() const {
    std::lock_guard lock(mutex_);
    return ready_;
}

SpeechCall SpeechService::generate(const SpeechRequest& request, const AudioSink& sink, const Voice* voice) {
    Job job{request, sink, voice, std::chrono::steady_clock::now(), {}};
    std::future<SpeechCall> done = job.done.get_future();
    {
        std::lock_guard lock(mutex_);
        if (stopping_) fail("the speech service is stopping");
        queue_.push_back(&job);
    }
    wake_.notify_one();
    return done.get();
}

// On the service's thread.
std::vector<int32_t> SpeechService::frames_of(const std::string& key, std::span<const float> samples, int rate) {
    for (auto it = frames_.begin(); it != frames_.end(); ++it) {
        if (it->first != key) continue;
        frames_.splice(frames_.begin(), frames_, it);
        return frames_.front().second;
    }
    std::vector<int32_t> frames = encode_(samples, rate);
    frames_.emplace_front(key, frames);
    if (frames_.size() > kEncodedVoices) frames_.pop_back();
    return frames;
}

void SpeechService::loop() {
    try {
        if (warm_up_) warm_up_();
    } catch (const std::exception& e) {
        log::error("speech model warm-up failed: ", e.what());
    }
    {
        std::lock_guard lock(mutex_);
        ready_ = true;
    }
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) return;  // stopping and drained
            job = queue_.front();
            queue_.pop_front();
        }
        SpeechCall call;
        call.queue_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->submitted).count();
        try {
            const SpeechReference* given = job->request.reference;
            if (job->voice != nullptr || (given != nullptr && given->codes.empty() && !given->samples.empty())) {
                // The clip's frames from the cache, else encoded now (and timed as the request's).
                const auto start = std::chrono::steady_clock::now();
                SpeechReference ref;
                if (job->voice != nullptr) {
                    const Voice& v = *job->voice;
                    ref.text = given != nullptr ? given->text : v.ref_text;
                    ref.codes = frames_of(str_cat("voice:", v.name, "@", v.created_at), v.clip.samples,
                                          v.clip.sample_rate);
                } else {
                    ref.text = given->text;
                    const audio::Audio clip{given->sample_rate, given->samples};
                    ref.codes = frames_of(str_cat("clip:", audio::content_hash(clip)), given->samples,
                                          given->sample_rate);
                }
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                SpeechRequest r = job->request;
                r.reference = &ref;
                call.result = generate_(r, job->sink);
                call.result.timing.reference_ms = ms;
                call.result.timing.total_ms += ms;
                if (call.result.timing.first_audio_ms > 0) call.result.timing.first_audio_ms += ms;
            } else {
                call.result = generate_(job->request, job->sink);
            }
            job->done.set_value(std::move(call));
        } catch (...) {
            job->done.set_exception(std::current_exception());
        }
    }
}

}  // namespace xs

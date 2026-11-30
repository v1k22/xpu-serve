#include "imagegen/service.h"

#include <chrono>
#include <future>

#include "util/error.h"
#include "util/log.h"

namespace xs {

struct ImageService::Job {
    const ImageRequest& request;
    std::chrono::steady_clock::time_point submitted;
    std::promise<ImageCall> done;
};

ImageService::ImageService(ImageModelSpec spec, GenerateFn generate, std::function<void()> warm_up)
    : spec_(std::move(spec)),
      generate_(std::move(generate)),
      warm_up_(std::move(warm_up)),
      thread_([this] { loop(); }) {}

std::unique_ptr<ImageService> ImageService::create(std::unique_ptr<ImageRunner> runner, bool warm_up) {
    ImageRunner* r = runner.get();
    std::function<void()> warm;
    if (warm_up) {
        warm = [r] {
            const ImageModelSpec& s = r->spec();
            const double ms = r->warm_up(s.default_width, s.default_height, s.default_steps);
            log::info("image model ", s.id, ": warmed up (", s.default_width, "x", s.default_height, ", ",
                      s.default_steps, " steps) in ", static_cast<int64_t>(ms), " ms");
        };
    }
    auto service = std::make_unique<ImageService>(
        r->spec(), [r](const ImageRequest& request) { return r->generate(request); }, std::move(warm));
    service->runner_ = std::move(runner);
    return service;
}

ImageService::~ImageService() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    thread_.join();
}

bool ImageService::ready() const {
    std::lock_guard lock(mutex_);
    return ready_;
}

ImageCall ImageService::generate(const ImageRequest& request) {
    Job job{request, std::chrono::steady_clock::now(), {}};
    std::future<ImageCall> done = job.done.get_future();
    {
        std::lock_guard lock(mutex_);
        if (stopping_) fail("the image service is stopping");
        queue_.push_back(&job);
    }
    wake_.notify_one();
    return done.get();
}

void ImageService::loop() {
    try {
        if (warm_up_) warm_up_();
    } catch (const std::exception& e) {
        log::error("image model warm-up failed: ", e.what());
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
        ImageCall call;
        call.queue_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->submitted).count();
        try {
            call.result = generate_(job->request);
            job->done.set_value(std::move(call));
        } catch (...) {
            job->done.set_exception(std::current_exception());
        }
    }
}

}  // namespace xs

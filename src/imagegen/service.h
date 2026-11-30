#pragma once

// A text-to-image model behind a server: one device thread that generates requests in arrival order, after a
// warm-up at the model's default size and steps (until then ready() is false and calls wait). The server is written
// against this class with any function that generates, so it is tested without a model.

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "imagegen/runner.h"

namespace xs {

struct ImageCall {
    ImageResult result;
    double queue_ms = 0;  // from submission until the device thread took it
};

class ImageService {
public:
    using GenerateFn = std::function<ImageResult(const ImageRequest&)>;

    // `generate` runs on the service's thread, after `warm_up` (may be empty).
    ImageService(ImageModelSpec spec, GenerateFn generate, std::function<void()> warm_up);
    static std::unique_ptr<ImageService> create(std::unique_ptr<ImageRunner> runner, bool warm_up = true);
    ~ImageService();
    ImageService(const ImageService&) = delete;
    ImageService& operator=(const ImageService&) = delete;

    const ImageModelSpec& spec() const { return spec_; }
    bool ready() const;
    // Blocks until the image is made. Throws what `generate` threw. Thread-safe.
    ImageCall generate(const ImageRequest& request);

private:
    struct Job;
    void loop();

    ImageModelSpec spec_;
    GenerateFn generate_;
    std::function<void()> warm_up_;
    std::unique_ptr<ImageRunner> runner_;  // when created from one
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Job*> queue_;
    bool ready_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace xs

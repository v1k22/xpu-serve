#include "util/parallel.h"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace xs::detail {

namespace {

thread_local bool t_inside = false;  // a pool worker, or a caller taking its share of a run

class Pool {
public:
    Pool() {
        const auto hw = static_cast<int64_t>(std::thread::hardware_concurrency());
        for (int64_t w = 1; w < std::max<int64_t>(hw, 1); ++w)
            workers_.emplace_back([this, w] { work(w); });
    }
    ~Pool() {
        {
            std::lock_guard lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& t : workers_)
            t.join();
    }
    int64_t threads() const { return static_cast<int64_t>(workers_.size()) + 1; }

    // body(t) for t in [0, tasks): participant i of min(tasks, threads()) takes t = i, i + participants, ...
    void run(int64_t tasks, const std::function<void(int64_t)>& body) {
        std::lock_guard one(run_);  // one run at a time; others wait their turn
        const int64_t participants = std::min(tasks, threads());
        {
            std::lock_guard lock(m_);
            body_ = &body;
            tasks_ = tasks;
            participants_ = participants;
            pending_ = participants - 1;
            error_ = nullptr;
            ++generation_;
        }
        wake_.notify_all();
        t_inside = true;
        call(body, 0);
        t_inside = false;
        std::unique_lock lock(m_);
        done_.wait(lock, [&] { return pending_ == 0; });
        body_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void call(const std::function<void(int64_t)>& body, int64_t index) {
        try {
            for (int64_t t = index; t < tasks_; t += participants_)
                body(t);
        } catch (...) {
            std::lock_guard lock(m_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void work(int64_t index) {
        t_inside = true;
        int64_t seen = 0;
        for (;;) {
            const std::function<void(int64_t)>* body = nullptr;
            {
                std::unique_lock lock(m_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                if (index >= participants_) continue;
                body = body_;
            }
            call(*body, index);
            std::lock_guard lock(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex run_, m_;
    std::condition_variable wake_, done_;
    const std::function<void(int64_t)>* body_ = nullptr;
    int64_t tasks_ = 0, participants_ = 0, pending_ = 0, generation_ = 0;
    std::exception_ptr error_;
    bool stop_ = false;
};

Pool& pool() {
    static Pool p;
    return p;
}

}  // namespace

void pool_run(int64_t threads, const std::function<void(int64_t)>& body) {
    if (threads <= 1 || t_inside) {  // one thread, or nested inside a run: here, in order
        for (int64_t t = 0; t < std::max<int64_t>(threads, 1); ++t)
            body(t);
        return;
    }
    pool().run(threads, body);
}

int64_t pool_threads() {
    return t_inside ? 1 : pool().threads();
}

}  // namespace xs::detail

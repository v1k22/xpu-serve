#include "util/parallel.h"

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <semaphore>
#include <thread>
#include <vector>

namespace xs::detail {

namespace {

thread_local bool t_inside = false;  // a pool worker, or a caller taking its share of a run

// Workers sleep on a semaphore of their own: a run wakes the ones it uses and no other, so a call on a few threads
// costs a few wake-ups however many workers the process has (all of them woke at every call before).
class Pool {
public:
    Pool() {
        const auto hw = static_cast<int64_t>(std::thread::hardware_concurrency());
        const int64_t workers = std::max<int64_t>(hw, 1) - 1;
        wake_ = std::make_unique<Wake[]>(static_cast<size_t>(workers));
        for (int64_t w = 1; w <= workers; ++w)
            workers_.emplace_back([this, w] { work(w); });
    }
    ~Pool() {
        stop_ = true;
        for (size_t w = 0; w < workers_.size(); ++w)
            wake_[w].s.release();
        for (std::thread& t : workers_)
            t.join();
    }
    int64_t threads() const { return static_cast<int64_t>(workers_.size()) + 1; }

    // body(t) for t in [0, tasks): participant i of min(tasks, threads()) takes t = i, i + participants, ...;
    // participant 0 is the caller, participant i > 0 worker i.
    void run(int64_t tasks, const std::function<void(int64_t)>& body) {
        std::lock_guard one(run_);  // one run at a time; others wait their turn
        const int64_t participants = std::min(tasks, threads());
        body_ = &body;
        tasks_ = tasks;
        participants_ = participants;
        error_ = nullptr;
        pending_.store(participants - 1, std::memory_order_relaxed);
        // The releases order what the run's fields hold before the woken workers read them.
        for (int64_t w = 1; w < participants; ++w)
            wake_[static_cast<size_t>(w - 1)].s.release();
        t_inside = true;
        call(0);
        t_inside = false;
        if (participants > 1) done_.acquire();
        body_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void call(int64_t index) {
        try {
            for (int64_t t = index; t < tasks_; t += participants_)
                (*body_)(t);
        } catch (...) {
            std::lock_guard lock(error_mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void work(int64_t index) {
        t_inside = true;
        for (;;) {
            wake_[static_cast<size_t>(index - 1)].s.acquire();
            if (stop_) return;
            call(index);
            // The last worker of the run hands it back to the caller (acq_rel: its writes, and the others', first).
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) done_.release();
        }
    }

    struct Wake {
        std::binary_semaphore s{0};
    };
    std::vector<std::thread> workers_;
    std::unique_ptr<Wake[]> wake_;   // worker w's at w - 1
    std::binary_semaphore done_{0};  // the run's workers are done
    std::mutex run_, error_mutex_;
    std::atomic<int64_t> pending_{0};  // the run's workers still working
    std::atomic<bool> stop_{false};
    const std::function<void(int64_t)>* body_ = nullptr;
    int64_t tasks_ = 0, participants_ = 0;
    std::exception_ptr error_;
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

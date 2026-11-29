#pragma once

// Host-side work split across the hardware threads: one pool of workers for the process, started on first use. A
// parallel call made from inside another (a worker, or the caller while it takes its share) runs on its own thread,
// so work that is parallel at two levels (the experts of a bank, each a factorization) is split at the outer one.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>

namespace xs {

namespace detail {
// Runs body(t) for t in [0, threads): t = 0 on the calling thread, the others on pool workers; returns when all have,
// rethrowing the first exception one threw. Inline (one thread) inside another run.
void pool_run(int64_t threads, const std::function<void(int64_t)>& body);
int64_t pool_threads();  // the workers and the caller
}  // namespace detail

// Runs fn(first, end) over [0, n) in contiguous ranges, one a thread, on up to `max_threads` threads (0: all).
template <typename Fn>
void parallel_ranges(int64_t n, Fn fn, int64_t max_threads = 0) {
    if (n <= 0) return;
    const int64_t cap = max_threads > 0 ? std::min(max_threads, detail::pool_threads()) : detail::pool_threads();
    const int64_t threads = std::clamp<int64_t>(cap, 1, n);
    const int64_t per = (n + threads - 1) / threads;
    detail::pool_run((n + per - 1) / per, [&](int64_t t) { fn(t * per, std::min(n, (t + 1) * per)); });
}

// Runs fn(i) for every i in [0, n), each thread taking the next item when it finishes one, so items of uneven cost
// balance; on up to `max_threads` threads (0: all).
template <typename Fn>
void parallel_items(int64_t n, Fn fn, int64_t max_threads = 0) {
    if (n <= 0) return;
    const int64_t cap = max_threads > 0 ? std::min(max_threads, detail::pool_threads()) : detail::pool_threads();
    std::atomic<int64_t> next{0};
    detail::pool_run(std::clamp<int64_t>(cap, 1, n), [&](int64_t) {
        for (int64_t i = next.fetch_add(1); i < n; i = next.fetch_add(1))
            fn(i);
    });
}

}  // namespace xs

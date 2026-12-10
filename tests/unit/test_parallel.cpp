#include <doctest/doctest.h>

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include "util/parallel.h"

namespace {

// Every index of [0, n) visited once by parallel_ranges on up to `threads` threads.
bool ranges_cover(int64_t n, int64_t threads) {
    std::vector<std::atomic<int>> seen(static_cast<size_t>(n));
    xs::parallel_ranges(
        n,
        [&](int64_t first, int64_t end) {
            for (int64_t i = first; i < end; ++i)
                ++seen[static_cast<size_t>(i)];
        },
        threads);
    for (const auto& s : seen) {
        if (s.load() != 1) return false;
    }
    return true;
}

}  // namespace

TEST_CASE("the pool runs every range and item once, on any count of threads, call after call") {
    const int64_t all = xs::detail::pool_threads();
    REQUIRE(all >= 1);
    // Calls on few and on many threads one after another: each wakes only the workers it uses, and a worker woken by
    // one call is done before the next starts.
    for (int round = 0; round < 50; ++round) {
        for (const int64_t threads : {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{7}, all, int64_t{0}}) {
            CHECK(ranges_cover(1 + round * 13, threads));
        }
    }
    std::vector<std::atomic<int>> items(1000);
    xs::parallel_items(1000, [&](int64_t i) { ++items[static_cast<size_t>(i)]; });
    for (const auto& s : items)
        CHECK(s.load() == 1);
}

TEST_CASE("the pool rethrows a task's exception, runs nested calls inline, and serves two callers") {
    CHECK_THROWS_AS(xs::parallel_ranges(
                        64,
                        [](int64_t first, int64_t) {
                            if (first > 0) throw std::runtime_error("task");
                        },
                        4),
                    std::runtime_error);
    CHECK(ranges_cover(100, 4));  // the pool goes on after a failed call

    std::atomic<int64_t> inner{0};
    std::atomic<int> outside{0};  // nested calls that saw more than their own thread
    xs::parallel_ranges(8, [&](int64_t, int64_t) {
        if (xs::detail::pool_threads() != 1) ++outside;
        xs::parallel_ranges(10, [&](int64_t first, int64_t end) { inner += end - first; });
    });
    CHECK(inner.load() == 80);
    CHECK(outside.load() == 0);

    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 2; ++c) {
        callers.emplace_back([&] {
            for (int r = 0; r < 100; ++r) {
                if (!ranges_cover(257, 1 + r % 5)) ++failures;
            }
        });
    }
    for (std::thread& t : callers)
        t.join();
    CHECK(failures.load() == 0);
}

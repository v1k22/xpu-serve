#pragma once

// Shared benchmark harness utilities for sycl-bench.
// Provides GPU clock warmup, optional L2 eviction, median-of-N timing with jitter,
// FP64 numerical verification, and standardized SYCL_BENCH_JSON output.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sycl_bench {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

// Ramp GPU boost clock for ~ms milliseconds before timing so the first timed shape has zero cold-clock jitter.
inline void warmup_gpu_clocks(sycl::queue& q, double ms = 200.0) {
    const size_t n = 16 * 1024 * 1024;
    float* a = sycl::malloc_device<float>(n, q);
    float* b = sycl::malloc_device<float>(n, q);
    q.memset(a, 0, n * sizeof(float));
    q.memset(b, 0, n * sizeof(float));
    q.wait();
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < ms) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            b[i] = a[i] * 1.0001f + 0.5f;
        });
        q.wait();
    }
    sycl::free(a, q);
    sycl::free(b, q);
}

// Optional L2 cache flusher (> B60 18 MB L2) for kernels with smaller per-call footprints.
class L2Flusher {
public:
    explicit L2Flusher(sycl::queue& q, size_t bytes = 48ULL * 1024 * 1024)
        : q_(q), n_(bytes / sizeof(float)) {
        buf_ = sycl::malloc_device<float>(n_, q_);
        q_.memset(buf_, 0, n_ * sizeof(float)).wait();
    }
    ~L2Flusher() {
        if (buf_) sycl::free(buf_, q_);
    }
    L2Flusher(const L2Flusher&) = delete;
    L2Flusher& operator=(const L2Flusher&) = delete;

    void flush() {
        float* p = buf_;
        const size_t n = n_;
        q_.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            p[i] = p[i] + 1.0f;
        });
    }

private:
    sycl::queue& q_;
    size_t n_ = 0;
    float* buf_ = nullptr;
};

struct TimingStats {
    double median_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;
    double jitter_pct = 0.0;
};

template <typename Fn>
inline TimingStats time_median_us(
    sycl::queue& q,
    int warmup_iters,
    int timed_iters,
    Fn&& fn,
    int num_trials = 5) {
    for (int i = 0; i < warmup_iters; ++i) {
        fn();
    }
    q.wait();

    std::vector<double> trials(num_trials, 0.0);
    for (int t = 0; t < num_trials; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < timed_iters; ++i) {
            fn();
        }
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        trials[t] = total_us / static_cast<double>(timed_iters);
    }
    std::sort(trials.begin(), trials.end());
    TimingStats ts;
    ts.min_us = trials.front();
    ts.max_us = trials.back();
    ts.median_us = trials[num_trials / 2];
    ts.jitter_pct = (ts.median_us > 0.0) ? (100.0 * (ts.max_us - ts.min_us) / ts.median_us) : 0.0;
    return ts;
}

struct VerifyResult {
    bool ok = true;
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad_count = 0;
    std::string fail_msg;
};

template <typename T>
inline void verify_array_into(
    const T* got,
    const double* ref,
    size_t n,
    double atol,
    double rtol,
    const char* label,
    VerifyResult& vr,
    double* out_max_abs = nullptr,
    double* out_max_rel = nullptr) {
    double local_abs = 0.0;
    double local_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = static_cast<float>(got[i]);
        if (!std::isfinite(g)) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) {
                std::ostringstream oss;
                oss << "Non-finite " << label << " at idx=" << i << " val=" << g;
                vr.fail_msg = oss.str();
            }
            continue;
        }
        const double a = std::abs(static_cast<double>(g) - ref[i]);
        const double r = a / std::max(std::abs(ref[i]), 1e-6);
        local_abs = std::max(local_abs, a);
        local_rel = std::max(local_rel, r);
        vr.max_abs = std::max(vr.max_abs, a);
        vr.max_rel = std::max(vr.max_rel, r);
        if (a > atol + rtol * std::abs(ref[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) {
                std::ostringstream oss;
                oss << "Mismatch in " << label << " at idx=" << i
                    << " (got=" << g << ", ref=" << ref[i] << ")";
                vr.fail_msg = oss.str();
            }
        }
    }
    if (out_max_abs) *out_max_abs = local_abs;
    if (out_max_rel) *out_max_rel = local_rel;
}

struct ShapeRecord {
    std::string tag;
    std::string desc;
    bool timed = false;
    bool ok = true;
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad_count = 0;
    std::string fail_msg;
    double us = 0.0;
    double jitter_pct = 0.0;
    double throughput = 0.0;  // GB/s (metric_kind="gbs"), TFLOPS ("tflops"), or 0
    std::vector<std::pair<std::string, double>> extra_metrics;
};

inline void emit_bench_json(
    const std::string& device_name,
    const std::string& metric_kind,
    const std::string& metric_unit,
    bool all_correct,
    const std::vector<ShapeRecord>& shapes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "SYCL_BENCH_JSON:{"
        << "\"device\":\"" << json_escape(device_name) << "\","
        << "\"metric_kind\":\"" << json_escape(metric_kind) << "\","
        << "\"metric_unit\":\"" << json_escape(metric_unit) << "\","
        << "\"all_correct\":" << (all_correct ? "true" : "false") << ","
        << "\"shapes\":[";
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& s = shapes[i];
        if (i > 0) oss << ",";
        oss << "{"
            << "\"tag\":\"" << json_escape(s.tag) << "\","
            << "\"desc\":\"" << json_escape(s.desc) << "\","
            << "\"timed\":" << (s.timed ? "true" : "false") << ","
            << "\"ok\":" << (s.ok ? "true" : "false") << ","
            << "\"max_abs\":" << s.max_abs << ","
            << "\"max_rel\":" << s.max_rel << ","
            << "\"bad_count\":" << s.bad_count << ","
            << "\"fail_msg\":\"" << json_escape(s.fail_msg) << "\","
            << "\"us\":" << s.us << ","
            << "\"jitter_pct\":" << s.jitter_pct << ","
            << "\"throughput\":" << s.throughput;
        if (metric_kind == "gbs") {
            oss << ",\"effective_gbs\":" << s.throughput;
        }
        for (const auto& kv : s.extra_metrics) {
            oss << ",\"" << json_escape(kv.first) << "\":" << kv.second;
        }
        oss << "}";
    }
    oss << "]}";
    std::cout << oss.str() << std::endl;
}

inline void emit_error_json(const std::string& msg) {
    std::cout << "SYCL_BENCH_JSON:{\"all_correct\":false,\"error\":\""
              << json_escape(msg) << "\"}" << std::endl;
}

}  // namespace sycl_bench

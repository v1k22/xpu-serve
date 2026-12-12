#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int rows;
    int width;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {7,    137,   0,   false, "edge_odd_width"},
    {13,   515,   0,   false, "edge_odd_515"},
    {5,    10240, 0,   false, "edge_wide_10k"},
    {50,   1024,  200, true,  "pi05_expert_m50_d1024"},
    {512,  1024,  100, true,  "pi05_batch_m512_d1024"},
    {2048, 1024,  60,  true,  "pi05_batch_m2048_d1024"},
    {1024, 2048,  60,  true,  "dit_m1024_d2048"},
    {2048, 4096,  40,  true,  "dit_m2048_d4096"},
};

constexpr float kEps = 1e-6f;
constexpr double kAtolH = 1e-4;
constexpr double kRtolH = 1e-4;
constexpr double kAtolY = 5e-3;
constexpr double kRtolY = 5e-3;

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
        sycl_bench::warmup_gpu_clocks(q, 200.0);

        bool all_correct = true;
        std::vector<sycl_bench::ShapeRecord> records;
        records.reserve(std::size(kShapes));

        uint32_t seed_base = 20261218u;
        for (const auto& sh : kShapes) {
            const size_t n = static_cast<size_t>(sh.rows) * sh.width;
            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
            std::uniform_real_distribution<float> dmod(-0.5f, 0.5f);

            std::vector<float> hh(n), ho(n), hgate(sh.width), hscale(sh.width), hshift(sh.width);
            for (auto& v : hh) v = dist(rng);
            for (auto& v : ho) v = dist(rng);
            for (auto& v : hgate) v = dmod(rng);
            for (auto& v : hscale) v = dmod(rng);
            for (auto& v : hshift) v = dmod(rng);

            auto* dh = static_cast<float*>(sycl::aligned_alloc_device(64, n * sizeof(float), q));
            auto* do_ = static_cast<float*>(sycl::aligned_alloc_device(64, n * sizeof(float), q));
            auto* dgate = static_cast<float*>(sycl::aligned_alloc_device(64, sh.width * sizeof(float), q));
            auto* dscale = static_cast<float*>(sycl::aligned_alloc_device(64, sh.width * sizeof(float), q));
            auto* dshift = static_cast<float*>(sycl::aligned_alloc_device(64, sh.width * sizeof(float), q));
            auto* dh_out = static_cast<float*>(sycl::aligned_alloc_device(64, n * sizeof(float), q));
            auto* dy = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, n * sizeof(sycl::half), q));

            q.memcpy(dh, hh.data(), n * sizeof(float));
            q.memcpy(do_, ho.data(), n * sizeof(float));
            q.memcpy(dgate, hgate.data(), sh.width * sizeof(float));
            q.memcpy(dscale, hscale.data(), sh.width * sizeof(float));
            q.memcpy(dshift, hshift.data(), sh.width * sizeof(float));
            q.memset(dh_out, 0, n * sizeof(float));
            q.memset(dy, 0, n * sizeof(sycl::half));
            q.wait();

            launch_adarmsnorm_gated_residual(q, dh, do_, dgate, dscale, dshift, dh_out, dy, sh.rows, sh.width, kEps);
            q.wait();

            std::vector<float> got_h(n);
            std::vector<sycl::half> got_y(n);
            q.memcpy(got_h.data(), dh_out, n * sizeof(float));
            q.memcpy(got_y.data(), dy, n * sizeof(sycl::half));
            q.wait();

            std::vector<double> ref_h(n), ref_y(n);
            for (int r = 0; r < sh.rows; ++r) {
                double sq = 0.0;
                const size_t base = static_cast<size_t>(r) * sh.width;
                for (int c = 0; c < sh.width; ++c) {
                    const double v = static_cast<double>(hh[base + c]) +
                                     static_cast<double>(ho[base + c]) * static_cast<double>(hgate[c]);
                    ref_h[base + c] = v;
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(sh.width) + static_cast<double>(kEps));
                for (int c = 0; c < sh.width; ++c) {
                    ref_y[base + c] = ref_h[base + c] * inv * (1.0 + static_cast<double>(hscale[c])) +
                                      static_cast<double>(hshift[c]);
                }
            }

            sycl_bench::VerifyResult vr;
            sycl_bench::verify_array_into(got_h.data(), ref_h.data(), n, kAtolH, kRtolH, "h_out", vr);
            sycl_bench::verify_array_into(got_y.data(), ref_y.data(), n, kAtolY, kRtolY, "y", vr);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "rows=" + std::to_string(sh.rows) + ",width=" + std::to_string(sh.width);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_adarmsnorm_gated_residual(
                        q, dh, do_, dgate, dscale, dshift, dh_out, dy, sh.rows, sh.width, kEps);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Read: h (4B) + o (4B) + gate/scale/shift (12B/col); Write: h_out (4B) + y (2B) => 14 bytes/elem
                const double bytes = static_cast<double>(n) * 14.0 + static_cast<double>(sh.width) * 12.0;
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dh, q);
            sycl::free(do_, q);
            sycl::free(dgate, q);
            sycl::free(dscale, q);
            sycl::free(dshift, q);
            sycl::free(dh_out, q);
            sycl::free(dy, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

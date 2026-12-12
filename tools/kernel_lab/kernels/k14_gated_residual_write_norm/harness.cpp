#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int rows;
    int s;
    int d;
    int w_rows;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden edge shapes + 5 GDDR6-bound (>18 MB L2) Qwen4 multi-stream shapes.
constexpr Shape kShapes[] = {
    {7,    4, 137,   4, 0,  false, "edge_odd_d"},
    {11,   2, 515,   1, 0,  false, "edge_s2_w1"},
    {3,    4, 10240, 4, 0,  false, "edge_large_d"},
    {512,  4, 2048,  4, 60, true,  "prefill_r512_s4_d2048"},
    {1024, 4, 4096,  4, 40, true,  "prefill_r1024_s4_d4096"},
    {512,  4, 5120,  4, 45, true,  "prefill_r512_s4_d5120"},
    {512,  4, 8192,  1, 40, true,  "prefill_r512_s4_d8192"},
    {2048, 4, 2560,  4, 35, true,  "prefill_r2048_s4_d2560"},
};

constexpr float kScale = 1.25f;
constexpr float kGain = 0.85f;
constexpr float kEps = 1e-6f;

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
        sycl_bench::warmup_gpu_clocks(q, 200.0);

        bool all_correct = true;
        std::vector<sycl_bench::ShapeRecord> records;
        records.reserve(std::size(kShapes));

        uint32_t seed_base = 20261214u;
        for (const auto& sh : kShapes) {
            const size_t szR = static_cast<size_t>(sh.rows) * sh.s * sh.d;
            const size_t szV = static_cast<size_t>(sh.rows) * sh.s;
            const size_t szY = static_cast<size_t>(sh.rows) * sh.d;
            const size_t szW = static_cast<size_t>(sh.w_rows) * sh.d;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> d_act(-1.5f, 1.5f);
            std::uniform_real_distribution<float> d_v(-2.0f, 2.0f);
            std::uniform_real_distribution<float> d_w(0.5f, 1.5f);

            std::vector<float> hr(szR), hv(szV), hy(szY), hw(szW);
            for (auto& x : hr) x = d_act(rng);
            for (auto& x : hv) x = d_v(rng);
            for (auto& x : hy) x = d_act(rng);
            for (auto& x : hw) x = d_w(rng);

            float* dr = sycl::malloc_device<float>(szR, q);
            float* dv = sycl::malloc_device<float>(szV, q);
            float* dy = sycl::malloc_device<float>(szY, q);
            float* dw = sycl::malloc_device<float>(szW, q);
            float* drout = sycl::malloc_device<float>(szR, q);
            sycl::half* dnorm = sycl::malloc_device<sycl::half>(szR, q);

            q.memcpy(dr, hr.data(), szR * sizeof(float));
            q.memcpy(dv, hv.data(), szV * sizeof(float));
            q.memcpy(dy, hy.data(), szY * sizeof(float));
            q.memcpy(dw, hw.data(), szW * sizeof(float));
            q.memset(drout, 0, szR * sizeof(float));
            q.memset(dnorm, 0, szR * sizeof(sycl::half));
            q.wait();

            launch_gated_write_norm(q, dr, dv, dy, dw, drout, dnorm,
                                    sh.rows, sh.s, sh.d, sh.w_rows, kScale, kGain, kEps);
            q.wait();

            std::vector<float> got_rout(szR);
            std::vector<sycl::half> got_norm(szR);
            q.memcpy(got_rout.data(), drout, szR * sizeof(float));
            q.memcpy(got_norm.data(), dnorm, szR * sizeof(sycl::half));
            q.wait();

            sycl_bench::VerifyResult vr;
            std::vector<int> check_rows;
            if (!sh.timed || sh.rows <= 16) {
                for (int t = 0; t < sh.rows; ++t) check_rows.push_back(t);
            } else {
                check_rows = {0, 1, sh.rows / 3, sh.rows / 2, sh.rows - 2, sh.rows - 1};
                std::uniform_int_distribution<int> drng(0, sh.rows - 1);
                for (int i = 0; i < 16; ++i) check_rows.push_back(drng(rng));
            }

            std::vector<double> ref_rout(sh.d), ref_norm(sh.d);
            for (int t : check_rows) {
                const float* yt = hy.data() + static_cast<size_t>(t) * sh.d;
                for (int j = 0; j < sh.s; ++j) {
                    const size_t row_id = static_cast<size_t>(t) * sh.s + j;
                    const size_t off = row_id * sh.d;
                    const double gate = static_cast<double>(kGain) /
                                        (1.0 + std::exp(-static_cast<double>(kScale) * static_cast<double>(hv[row_id])));
                    double sq = 0.0;
                    for (int c = 0; c < sh.d; ++c) {
                        const double val = static_cast<double>(hr[off + c]) + gate * static_cast<double>(yt[c]);
                        ref_rout[c] = val;
                        sq += val * val;
                    }
                    const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(sh.d) + static_cast<double>(kEps));
                    const float* wj = hw.data() + static_cast<size_t>(j % sh.w_rows) * sh.d;
                    for (int c = 0; c < sh.d; ++c) {
                        ref_norm[c] = ref_rout[c] * inv_rms * static_cast<double>(wj[c]);
                    }
                    sycl_bench::verify_array_into(got_rout.data() + off, ref_rout.data(), sh.d, 1e-5, 1e-4, "r_out", vr);
                    sycl_bench::verify_array_into(got_norm.data() + off, ref_norm.data(), sh.d, 5e-3, 5e-3, "normed", vr);
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.rows) + "x" + std::to_string(sh.s) + "x" + std::to_string(sh.d);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 10, sh.iters, [&]() {
                    launch_gated_write_norm(q, dr, dv, dy, dw, drout, dnorm,
                                            sh.rows, sh.s, sh.d, sh.w_rows, kScale, kGain, kEps);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Minimum effective bytes: read r (4B), read v (4B), read y (4B), write r_out (4B), write normed (2B)
                const double bytes =
                    static_cast<double>(szR) * (4.0 + 4.0 + 2.0) +
                    static_cast<double>(szV) * 4.0 +
                    static_cast<double>(szY) * 4.0;
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dr, q);
            sycl::free(dv, q);
            sycl::free(dy, q);
            sycl::free(dw, q);
            sycl::free(drout, q);
            sycl::free(dnorm, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

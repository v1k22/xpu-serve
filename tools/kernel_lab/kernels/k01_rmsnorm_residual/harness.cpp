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
    int hidden;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned correctness-only shapes + 5 diverse GDDR6-bound timed perf shapes (42-84 MB each, > B60 18MB L2).
constexpr Shape kShapes[] = {
    {1,    255,  0,   false, "edge_tiny_odd"},
    {13,   1537, 0,   false, "edge_odd_prime"},
    {37,   4093, 0,   false, "edge_wide_odd"},
    {2048, 2560, 80,  true,  "narrow2048_h2560"},
    {2048, 3072, 70,  true,  "nonpow2_2048_h3072"},
    {2048, 4096, 60,  true,  "mid2048_h4096"},
    {2048, 5120, 50,  true,  "tall2048_h5120"},
    {1024, 8192, 60,  true,  "wide1024_h8192"},
};

constexpr float kEps = 1e-6f;
constexpr double kAtol = 2e-2;
constexpr double kRtol = 2e-2;

void cpu_ref(
    const std::vector<sycl::half>& x,
    const std::vector<sycl::half>& residual,
    const std::vector<sycl::half>& weight,
    std::vector<double>& ref_norm,
    std::vector<double>& ref_resid,
    int rows,
    int hidden,
    float eps) {
    ref_norm.resize(static_cast<size_t>(rows) * hidden);
    ref_resid.resize(static_cast<size_t>(rows) * hidden);
    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * hidden;
        double sum_sq = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const double h = static_cast<double>(static_cast<float>(x[base + c])) +
                             static_cast<double>(static_cast<float>(residual[base + c]));
            ref_resid[base + c] = h;
            sum_sq += h * h;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + static_cast<double>(eps));
        for (int c = 0; c < hidden; ++c) {
            const double w = static_cast<double>(static_cast<float>(weight[c]));
            ref_norm[base + c] = ref_resid[base + c] * inv_rms * w;
        }
    }
}

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
        sycl_bench::warmup_gpu_clocks(q, 200.0);

        bool all_correct = true;
        std::vector<sycl_bench::ShapeRecord> records;
        records.reserve(std::size(kShapes));

        uint32_t seed_base = 20261211u;
        for (const auto& sh : kShapes) {
            const size_t n = static_cast<size_t>(sh.rows) * sh.hidden;
            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
            std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

            std::vector<sycl::half> hx(n), hres(n), hw(sh.hidden);
            for (size_t i = 0; i < n; ++i) {
                hx[i] = sycl::half(dist_x(rng));
                hres[i] = sycl::half(dist_x(rng));
            }
            for (int c = 0; c < sh.hidden; ++c) {
                hw[c] = sycl::half(dist_w(rng));
            }

            std::vector<double> ref_norm, ref_resid;
            cpu_ref(hx, hres, hw, ref_norm, ref_resid, sh.rows, sh.hidden, kEps);

            sycl::half* dx = sycl::malloc_device<sycl::half>(n, q);
            sycl::half* dres = sycl::malloc_device<sycl::half>(n, q);
            sycl::half* dw = sycl::malloc_device<sycl::half>(sh.hidden, q);
            sycl::half* dout_norm = sycl::malloc_device<sycl::half>(n, q);
            sycl::half* dout_resid = sycl::malloc_device<sycl::half>(n, q);

            q.memcpy(dx, hx.data(), n * sizeof(sycl::half));
            q.memcpy(dres, hres.data(), n * sizeof(sycl::half));
            q.memcpy(dw, hw.data(), sh.hidden * sizeof(sycl::half));
            q.memset(dout_norm, 0, n * sizeof(sycl::half));
            q.memset(dout_resid, 0, n * sizeof(sycl::half));
            q.wait();

            launch_rmsnorm_residual(q, dx, dres, dw, dout_norm, dout_resid, sh.rows, sh.hidden, kEps);
            q.wait();

            std::vector<sycl::half> got_norm(n), got_resid(n);
            q.memcpy(got_norm.data(), dout_norm, n * sizeof(sycl::half));
            q.memcpy(got_resid.data(), dout_resid, n * sizeof(sycl::half));
            q.wait();

            sycl_bench::VerifyResult vr;
            double max_abs_norm = 0.0, max_rel_norm = 0.0;
            double max_abs_resid = 0.0, max_rel_resid = 0.0;
            sycl_bench::verify_array_into(
                got_norm.data(), ref_norm.data(), n, kAtol, kRtol, "out_norm", vr, &max_abs_norm, &max_rel_norm);
            sycl_bench::verify_array_into(
                got_resid.data(), ref_resid.data(), n, kAtol, kRtol, "out_resid", vr, &max_abs_resid, &max_rel_resid);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.rows) + " x " + std::to_string(sh.hidden);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;
            rec.extra_metrics = {
                {"max_abs_norm", max_abs_norm},
                {"max_abs_resid", max_abs_resid},
            };

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 15, sh.iters, [&]() {
                    launch_rmsnorm_residual(q, dx, dres, dw, dout_norm, dout_resid, sh.rows, sh.hidden, kEps);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: read x (2B) + read residual (2B) + write out_resid (2B) + write out_norm (2B) + read weight (2B*hidden)
                const double bytes = 8.0 * static_cast<double>(sh.rows) * static_cast<double>(sh.hidden) +
                                     2.0 * static_cast<double>(sh.hidden);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dres, q);
            sycl::free(dw, q);
            sycl::free(dout_norm, q);
            sycl::free(dout_resid, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

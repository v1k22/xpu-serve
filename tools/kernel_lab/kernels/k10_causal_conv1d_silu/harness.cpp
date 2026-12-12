#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int tokens;
    int channels;
    int kernel;
    bool silu;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned edge shapes + 5 diverse GDDR6-bound prefill shapes (50-134 MB traffic > 18 MB L2).
constexpr Shape kShapes[] = {
    {1,    257,   4, true,  0,  false, "edge_t1_odd_k4"},
    {2,    515,   5, false, 0,  false, "edge_t2_k5_nosilu"},
    {19,   1029,  7, true,  0,  false, "edge_odd_t19_k7"},
    {1024, 6144,  4, true,  60, true,  "gdn_t1024_c6144_k4"},
    {2048, 8192,  4, true,  35, true,  "gdn_t2048_c8192_k4"},
    {1024, 12288, 4, true,  40, true,  "gdn_t1024_c12288_k4"},
    {1024, 8192,  8, true,  45, true,  "conv_t1024_c8192_k8"},
    {2048, 6144,  4, false, 45, true,  "conv_t2048_c6144_nosilu"},
};

constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;

void cpu_ref(
    const std::vector<float>& x,
    const std::vector<float>& w,
    const std::vector<float>& sin,
    std::vector<double>& ref_y,
    std::vector<double>& ref_sout,
    const Shape& sh) {
    const int past = sh.kernel - 1;
    ref_y.resize(static_cast<size_t>(sh.tokens) * sh.channels);
    ref_sout.resize(static_cast<size_t>(past) * sh.channels);
    auto ext = [&](int r, int c) -> double {
        return (r < past) ? static_cast<double>(sin[static_cast<size_t>(r) * sh.channels + c])
                          : static_cast<double>(x[static_cast<size_t>(r - past) * sh.channels + c]);
    };
    for (int t = 0; t < sh.tokens; ++t) {
        for (int c = 0; c < sh.channels; ++c) {
            double acc = 0.0;
            for (int j = 0; j < sh.kernel; ++j) {
                acc += static_cast<double>(w[static_cast<size_t>(c) * sh.kernel + j]) * ext(t + j, c);
            }
            ref_y[static_cast<size_t>(t) * sh.channels + c] =
                sh.silu ? (acc / (1.0 + std::exp(-acc))) : acc;
        }
    }
    for (int r = 0; r < past; ++r) {
        for (int c = 0; c < sh.channels; ++c) {
            ref_sout[static_cast<size_t>(r) * sh.channels + c] = ext(sh.tokens + r, c);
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

        uint32_t seed_base = 20261220u;
        for (const auto& sh : kShapes) {
            const size_t szX = static_cast<size_t>(sh.tokens) * sh.channels;
            const size_t szW = static_cast<size_t>(sh.channels) * sh.kernel;
            const size_t szS = static_cast<size_t>(sh.kernel - 1) * sh.channels;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            std::vector<float> hx(szX), hw(szW), hsin(szS);
            for (size_t i = 0; i < szX; ++i) hx[i] = dist(rng);
            for (size_t i = 0; i < szW; ++i) hw[i] = dist(rng) * 0.5f;
            for (size_t i = 0; i < szS; ++i) hsin[i] = dist(rng);

            std::vector<double> ref_y, ref_sout;
            cpu_ref(hx, hw, hsin, ref_y, ref_sout, sh);

            float* dx = sycl::malloc_device<float>(szX, q);
            float* dw = sycl::malloc_device<float>(szW, q);
            float* dsin = sycl::malloc_device<float>(szS, q);
            float* dsout = sycl::malloc_device<float>(szS, q);
            float* dy = sycl::malloc_device<float>(szX, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memcpy(dw, hw.data(), szW * sizeof(float));
            q.memcpy(dsin, hsin.data(), szS * sizeof(float));
            q.memset(dsout, 0, szS * sizeof(float));
            q.memset(dy, 0, szX * sizeof(float));
            q.wait();

            launch_causal_conv1d(q, dx, dw, dsin, dsout, dy, sh.tokens, sh.channels, sh.kernel, sh.silu);
            q.wait();

            std::vector<float> got_y(szX), got_sout(szS);
            q.memcpy(got_y.data(), dy, szX * sizeof(float));
            q.memcpy(got_sout.data(), dsout, szS * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            sycl_bench::verify_array_into(got_y.data(), ref_y.data(), szX, kAtol, kRtol, "y", vr);
            sycl_bench::verify_array_into(got_sout.data(), ref_sout.data(), szS, kAtol, kRtol, "state_out", vr);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.tokens) + ",C=" + std::to_string(sh.channels) +
                       ",K=" + std::to_string(sh.kernel) + (sh.silu ? ",silu" : ",raw");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 10, sh.iters, [&]() {
                    launch_causal_conv1d(q, dx, dw, dsin, dsout, dy, sh.tokens, sh.channels, sh.kernel, sh.silu);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: read x + write y + read w + read state_in + write state_out
                const double bytes = 4.0 * (2.0 * static_cast<double>(szX) +
                                            static_cast<double>(szW) +
                                            2.0 * static_cast<double>(szS));
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dw, q);
            sycl::free(dsin, q);
            sycl::free(dsout, q);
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

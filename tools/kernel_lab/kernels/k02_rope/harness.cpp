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
    int heads;
    int dim;
    int rotary;
    int sections;
    bool use_pair_axes;
    bool interleaved;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned correctness shapes + 5 diverse GDDR6-bound perf shapes (67-134 MB traffic, > B60 18 MB L2).
constexpr Shape kShapes[] = {
    {7,    13, 99,  54,  3, false, false, 0,  false, "edge_partial_odd"},
    {11,   19, 134, 96,  3, true,  true,  0,  false, "edge_interleaved_axes"},
    {1,    3,  70,  70,  1, false, true,  0,  false, "edge_tiny_interleaved"},
    {2048, 32, 128, 128, 1, false, false, 50, true,  "prefill_h32_d128"},
    {1024, 32, 256, 64,  1, false, false, 50, true,  "partial_h32_d256_r64"},
    {2048, 32, 128, 128, 3, true,  false, 50, true,  "mrope3_axes_h32_d128"},
    {2048, 32, 128, 128, 1, false, true,  50, true,  "interleaved_h32_d128"},
    {2048, 64, 128, 128, 1, false, false, 30, true,  "wide_h64_d128"},
};

constexpr double kAtol = 1e-4;
constexpr double kRtol = 1e-4;

void cpu_ref(
    const std::vector<float>& x,
    const std::vector<int32_t>& positions,
    const std::vector<float>& inv_freq,
    const std::vector<int32_t>* pair_axes,
    std::vector<double>& ref_y,
    const Shape& sh) {
    const size_t total = static_cast<size_t>(sh.tokens) * sh.heads * sh.dim;
    ref_y.resize(total);
    const int pairs = sh.rotary / 2;
    const int width = pair_axes ? sh.rotary : (sh.rotary / sh.sections);
    const int half_w = width / 2;

    for (int t = 0; t < sh.tokens; ++t) {
        for (int h = 0; h < sh.heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * sh.heads + h) * sh.dim;
            for (int j = 0; j < pairs; ++j) {
                const int sec = pair_axes ? 0 : (j / half_w);
                const int c0 = pair_axes ? j : (j % half_w);
                const int axis = pair_axes ? (*pair_axes)[j] : sec;
                // Angle computed in FP32 to match standard HF/xpu-serve RoPE semantics, trig in FP64
                const float angle_f = static_cast<float>(positions[static_cast<size_t>(t) * sh.sections + axis]) *
                                      inv_freq[c0];
                const double cs = std::cos(static_cast<double>(angle_f));
                const double sn = std::sin(static_cast<double>(angle_f));
                const int lo = sec * width + (sh.interleaved ? 2 * c0 : c0);
                const int hi = sh.interleaved ? (lo + 1) : (lo + half_w);
                const double a = static_cast<double>(x[base + lo]);
                const double b = static_cast<double>(x[base + hi]);
                ref_y[base + lo] = a * cs - b * sn;
                ref_y[base + hi] = b * cs + a * sn;
            }
            for (int d = sh.rotary; d < sh.dim; ++d) {
                ref_y[base + d] = static_cast<double>(x[base + d]);
            }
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

        uint32_t seed_base = 20261212u;
        for (const auto& sh : kShapes) {
            const size_t n = static_cast<size_t>(sh.tokens) * sh.heads * sh.dim;
            const int pairs = sh.rotary / 2;
            const int freq_len = sh.use_pair_axes ? pairs : (sh.rotary / (2 * sh.sections));

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
            std::uniform_int_distribution<int32_t> dist_pos(0, 32768);

            std::vector<float> hx(n);
            for (size_t i = 0; i < n; ++i) hx[i] = dist_x(rng);

            std::vector<int32_t> hpos(static_cast<size_t>(sh.tokens) * sh.sections);
            for (size_t i = 0; i < hpos.size(); ++i) hpos[i] = dist_pos(rng);

            std::vector<float> hfreq(freq_len);
            for (int i = 0; i < freq_len; ++i) {
                const double exponent = (2.0 * static_cast<double>(i)) / static_cast<double>(std::max(1, freq_len * 2));
                hfreq[i] = static_cast<float>(std::pow(1000000.0, -exponent));
            }

            std::vector<int32_t> haxes;
            if (sh.use_pair_axes) {
                haxes.resize(pairs);
                // Interleaved 3-axis M-RoPE pattern (like Qwen3-VL / Qwen4): [0, 1, 2, 0, 1, 2, ...]
                for (int j = 0; j < pairs; ++j) haxes[j] = j % sh.sections;
            }

            std::vector<double> ref_y;
            cpu_ref(hx, hpos, hfreq, sh.use_pair_axes ? &haxes : nullptr, ref_y, sh);

            float* dx = sycl::malloc_device<float>(n, q);
            int32_t* dpos = sycl::malloc_device<int32_t>(hpos.size(), q);
            float* dfreq = sycl::malloc_device<float>(freq_len, q);
            float* dy = sycl::malloc_device<float>(n, q);
            int32_t* daxes = sh.use_pair_axes ? sycl::malloc_device<int32_t>(pairs, q) : nullptr;

            q.memcpy(dx, hx.data(), n * sizeof(float));
            q.memcpy(dpos, hpos.data(), hpos.size() * sizeof(int32_t));
            q.memcpy(dfreq, hfreq.data(), freq_len * sizeof(float));
            if (daxes) q.memcpy(daxes, haxes.data(), pairs * sizeof(int32_t));
            q.memset(dy, 0, n * sizeof(float));
            q.wait();

            launch_rope(q, dx, dpos, dfreq, dy, sh.tokens, sh.heads, sh.dim,
                        sh.rotary, sh.sections, daxes, sh.interleaved);
            q.wait();

            std::vector<float> got_y(n);
            q.memcpy(got_y.data(), dy, n * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            sycl_bench::verify_array_into(got_y.data(), ref_y.data(), n, kAtol, kRtol, "y", vr);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.tokens) + ",H=" + std::to_string(sh.heads) +
                       ",D=" + std::to_string(sh.dim) + ",R=" + std::to_string(sh.rotary) +
                       (sh.interleaved ? ",intlv" : "") + (sh.use_pair_axes ? ",axes" : "");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 10, sh.iters, [&]() {
                    launch_rope(q, dx, dpos, dfreq, dy, sh.tokens, sh.heads, sh.dim,
                                sh.rotary, sh.sections, daxes, sh.interleaved);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: read x (4B) + write y (4B) + read positions + inv_freq + pair_axes
                const double bytes = 8.0 * static_cast<double>(n) +
                                     4.0 * static_cast<double>(hpos.size()) +
                                     4.0 * static_cast<double>(freq_len) +
                                     (sh.use_pair_axes ? 4.0 * static_cast<double>(pairs) : 0.0);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dpos, q);
            sycl::free(dfreq, q);
            sycl::free(dy, q);
            if (daxes) sycl::free(daxes, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

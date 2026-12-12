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
    int M;
    int N;
    int K;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {17,   37,    96,   0,  false, "edge_odd_small"},
    {50,   133,   192,  0,  false, "edge_m50_odd_n"},
    {73,   257,   128,  0,  false, "edge_m73_odd_n"},
    {50,   4096,  1024, 30, true,  "pi05_expert_m50"},
    {64,   4096,  1024, 30, true,  "pi05_expert_m64"},
    {256,  8192,  2048, 8,  true,  "gemma_m256_n8k"},
    {928,  16384, 2048, 4,  true,  "pi05_vlm_3cam_m928"},
    {1184, 16384, 2048, 3,  true,  "pi05_vlm_4cam_m1184"},
};

constexpr double kAtol = 3e-2;
constexpr double kRtol = 2e-2;

double cpu_gelu_tanh(double z) {
    constexpr double c = 0.7978845608028654;  // sqrt(2 / pi)
    return 0.5 * z * (1.0 + std::tanh(c * (z + 0.044715 * z * z * z)));
}

double cpu_ref_elem(
    const std::vector<sycl::half>& X,
    const std::vector<sycl::half>& Wg,
    const std::vector<sycl::half>& Wu,
    int m,
    int n,
    int K) {
    const sycl::half* xr = X.data() + static_cast<size_t>(m) * K;
    const sycl::half* gr = Wg.data() + static_cast<size_t>(n) * K;
    const sycl::half* ur = Wu.data() + static_cast<size_t>(n) * K;
    double g = 0.0, u = 0.0;
    for (int k = 0; k < K; ++k) {
        const double xv = static_cast<double>(static_cast<float>(xr[k]));
        g += xv * static_cast<double>(static_cast<float>(gr[k]));
        u += xv * static_cast<double>(static_cast<float>(ur[k]));
    }
    return cpu_gelu_tanh(g) * u;
}

sycl_bench::VerifyResult verify_geglu(
    const std::vector<sycl::half>& X,
    const std::vector<sycl::half>& Wg,
    const std::vector<sycl::half>& Wu,
    const std::vector<sycl::half>& gotY,
    const Shape& sh,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    for (size_t i = 0; i < gotY.size(); ++i) {
        const float v = static_cast<float>(gotY[i]);
        if (!std::isfinite(v)) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Y at idx=" + std::to_string(i);
        }
    }
    if (!vr.ok) return vr;

    if (!sh.timed) {
        std::vector<double> ref(static_cast<size_t>(sh.M) * sh.N);
        for (int m = 0; m < sh.M; ++m) {
            for (int n = 0; n < sh.N; ++n) {
                ref[static_cast<size_t>(m) * sh.N + n] = cpu_ref_elem(X, Wg, Wu, m, n, sh.K);
            }
        }
        sycl_bench::verify_array_into(gotY.data(), ref.data(), ref.size(), kAtol, kRtol, "Y", vr);
        return vr;
    }

    // For large timed GEMMs, check corners + 512 deterministic random (m, n) elements across tiles
    std::vector<std::pair<int, int>> pts = {
        {0, 0}, {0, sh.N - 1}, {sh.M - 1, 0}, {sh.M - 1, sh.N - 1},
        {sh.M / 2, sh.N / 2}, {sh.M - 1, sh.N / 2}, {sh.M / 2, sh.N - 1},
    };
    std::mt19937 rng(seed + 999u);
    std::uniform_int_distribution<int> dm(0, sh.M - 1), dn(0, sh.N - 1);
    for (int i = 0; i < 512; ++i) pts.emplace_back(dm(rng), dn(rng));

    for (auto [m, n] : pts) {
        const double ref_v = cpu_ref_elem(X, Wg, Wu, m, n, sh.K);
        const float got_v = static_cast<float>(gotY[static_cast<size_t>(m) * sh.N + n]);
        const double a = std::abs(static_cast<double>(got_v) - ref_v);
        const double r = a / std::max(std::abs(ref_v), 1e-6);
        vr.max_abs = std::max(vr.max_abs, a);
        vr.max_rel = std::max(vr.max_rel, r);
        if (a > kAtol + kRtol * std::abs(ref_v)) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) {
                vr.fail_msg = "Mismatch at (" + std::to_string(m) + "," + std::to_string(n) +
                              ") got=" + std::to_string(got_v) + " ref=" + std::to_string(ref_v);
            }
            if (vr.bad_count >= 16) break;
        }
    }
    return vr;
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

        uint32_t seed_base = 20261216u;
        for (const auto& sh : kShapes) {
            const size_t szX = static_cast<size_t>(sh.M) * sh.K;
            const size_t szW = static_cast<size_t>(sh.N) * sh.K;
            const size_t szY = static_cast<size_t>(sh.M) * sh.N;

            // Keep dot products O(1) so FP16 output stays well inside dynamic range
            const float inv_sqk = 1.0f / std::sqrt(static_cast<float>(sh.K));
            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dx(-1.0f, 1.0f);
            std::uniform_real_distribution<float> dw(-1.2f * inv_sqk, 1.2f * inv_sqk);

            std::vector<sycl::half> hX(szX), hWg(szW), hWu(szW);
            for (auto& v : hX) v = sycl::half(dx(rng));
            for (auto& v : hWg) v = sycl::half(dw(rng));
            for (auto& v : hWu) v = sycl::half(dw(rng));

            auto* dX = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szX * sizeof(sycl::half), q));
            auto* dWg = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szW * sizeof(sycl::half), q));
            auto* dWu = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szW * sizeof(sycl::half), q));
            auto* dY = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szY * sizeof(sycl::half), q));

            q.memcpy(dX, hX.data(), szX * sizeof(sycl::half));
            q.memcpy(dWg, hWg.data(), szW * sizeof(sycl::half));
            q.memcpy(dWu, hWu.data(), szW * sizeof(sycl::half));
            q.memset(dY, 0, szY * sizeof(sycl::half));
            q.wait();

            launch_fp16_geglu_gemm(q, dX, dWg, dWu, dY, sh.M, sh.N, sh.K);
            q.wait();

            std::vector<sycl::half> gotY(szY);
            q.memcpy(gotY.data(), dY, szY * sizeof(sycl::half)).wait();

            const auto vr = verify_geglu(hX, hWg, hWu, gotY, sh, seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "M=" + std::to_string(sh.M) + ",N=" + std::to_string(sh.N) + ",K=" + std::to_string(sh.K);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_fp16_geglu_gemm(q, dX, dWg, dWu, dY, sh.M, sh.N, sh.K);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Two GEMMs: 2 * (2 * M * N * K) = 4 * M * N * K FLOPs
                const double flops = 4.0 * static_cast<double>(sh.M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dX, q);
            sycl::free(dWg, q);
            sycl::free(dWu, q);
            sycl::free(dY, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

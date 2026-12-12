#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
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

// 3 hidden odd/unaligned correctness shapes + 5 diverse compute-bound LLM prefill/MLP shapes.
constexpr Shape kShapes[] = {
    {17,   19,    33,   0,  false, "edge_tiny_odd"},
    {63,   129,   97,   0,  false, "edge_nonpow2"},
    {131,  77,    257,  0,  false, "edge_tall_odd"},
    {1024, 1024,  1024, 25, true,  "sq_1024"},
    {512,  4096,  4096, 15, true,  "prefill_m512_k4096"},
    {1024, 4096,  4096, 12, true,  "prefill_m1024_k4096"},
    {2048, 4096,  4096, 8,  true,  "prefill_m2048_k4096"},
    {512,  11008, 4096, 10, true,  "mlp_m512_n11008"},
};

constexpr double kAtol = 5e-2;
constexpr double kRtol = 1e-2;

double cpu_dot_fp64(
    const std::vector<sycl::half>& A,
    const std::vector<sycl::half>& B,
    int m,
    int n,
    int K) {
    const size_t a_off = static_cast<size_t>(m) * K;
    const size_t b_off = static_cast<size_t>(n) * K;
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(static_cast<float>(A[a_off + k])) *
               static_cast<double>(static_cast<float>(B[b_off + k]));
    }
    return acc;
}

sycl_bench::VerifyResult verify_gemm(
    const std::vector<sycl::half>& hA,
    const std::vector<sycl::half>& hB,
    const std::vector<float>& gotC,
    int M,
    int N,
    int K,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    const size_t total = static_cast<size_t>(M) * N;
    // Check finiteness across EVERY output element first
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(gotC[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) {
                vr.fail_msg = "Non-finite output at idx=" + std::to_string(i);
            }
        }
    }
    if (!vr.ok) return vr;

    const double work = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    if (work <= 2.0e8) {
        // Exhaustive FP64 verification on all edge shapes
        std::vector<double> ref(total);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                ref[static_cast<size_t>(m) * N + n] = cpu_dot_fp64(hA, hB, m, n, K);
            }
        }
        sycl_bench::verify_array_into(gotC.data(), ref.data(), total, kAtol, kRtol, "C", vr);
        return vr;
    }

    // For large perf shapes: verify corners, edges, diagonal, and 512 deterministic pseudo-random coordinates in FP64
    std::vector<std::pair<int, int>> coords;
    coords.reserve(600);
    coords.push_back({0, 0});
    coords.push_back({0, N - 1});
    coords.push_back({M - 1, 0});
    coords.push_back({M - 1, N - 1});
    for (int i = 0; i < 32; ++i) {
        coords.push_back({(i * 37) % M, (i * 53) % N});
        coords.push_back({M - 1 - ((i * 17) % M), N - 1 - ((i * 29) % N)});
    }
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::uniform_int_distribution<int> dm(0, M - 1);
    std::uniform_int_distribution<int> dn(0, N - 1);
    for (int i = 0; i < 512; ++i) {
        coords.push_back({dm(rng), dn(rng)});
    }

    std::vector<float> sub_got(coords.size());
    std::vector<double> sub_ref(coords.size());
    for (size_t i = 0; i < coords.size(); ++i) {
        const int m = coords[i].first;
        const int n = coords[i].second;
        sub_got[i] = gotC[static_cast<size_t>(m) * N + n];
        sub_ref[i] = cpu_dot_fp64(hA, hB, m, n, K);
    }
    sycl_bench::verify_array_into(sub_got.data(), sub_ref.data(), coords.size(), kAtol, kRtol, "C", vr);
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

        uint32_t seed_base = 20261214u;
        for (const auto& sh : kShapes) {
            const size_t szA = static_cast<size_t>(sh.M) * sh.K;
            const size_t szB = static_cast<size_t>(sh.N) * sh.K;
            const size_t szC = static_cast<size_t>(sh.M) * sh.N;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            std::vector<sycl::half> hA(szA), hB(szB);
            for (size_t i = 0; i < szA; ++i) hA[i] = sycl::half(dist(rng));
            for (size_t i = 0; i < szB; ++i) hB[i] = sycl::half(dist(rng));

            sycl::half* dA = sycl::malloc_device<sycl::half>(szA, q);
            sycl::half* dB = sycl::malloc_device<sycl::half>(szB, q);
            float* dC = sycl::malloc_device<float>(szC, q);

            q.memcpy(dA, hA.data(), szA * sizeof(sycl::half));
            q.memcpy(dB, hB.data(), szB * sizeof(sycl::half));
            q.memset(dC, 0, szC * sizeof(float));
            q.wait();

            launch_fp16_gemm(q, dA, dB, dC, sh.M, sh.N, sh.K);
            q.wait();

            std::vector<float> gotC(szC);
            q.memcpy(gotC.data(), dC, szC * sizeof(float));
            q.wait();

            const auto vr = verify_gemm(hA, hB, gotC, sh.M, sh.N, sh.K, seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_fp16_gemm(q, dA, dB, dC, sh.M, sh.N, sh.K);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double flops = 2.0 * static_cast<double>(sh.M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dA, q);
            sycl::free(dB, q);
            sycl::free(dC, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

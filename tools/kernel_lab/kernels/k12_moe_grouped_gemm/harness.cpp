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
    int tokens;
    int top_k;
    int E;
    int N;
    int K;
    int group_size;
    bool affine;
    bool skewed;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden edge shapes (skewed/empty experts, non-multiple-of-16 N) + 5 realistic MoE prefill shapes (>33-134 MB bank >> 18 MB L2).
constexpr Shape kShapes[] = {
    {13,   2, 8,   72,   128,  32,  true,  true,  0,  false, "edge_small_affine_skew"},
    {19,   3, 12,  96,   256,  64,  false, true,  0,  false, "edge_sym_g64_skew"},
    {37,   2, 4,   128,  128,  128, true,  true,  0,  false, "edge_hot_experts"},
    {256,  4, 32,  1024, 2048, 128, true,  false, 35, true,  "moe_t256_e32_k4_g128"},
    {512,  4, 64,  1024, 2048, 128, false, false, 30, true,  "moe_t512_e64_k4_sym"},
    {256,  8, 64,  1536, 2048, 64,  true,  true,  25, true,  "moe_t256_e64_k8_g64"},
    {512,  8, 128, 1024, 2048, 128, false, false, 20, true,  "moe_t512_e128_k8_sym"},
    {1024, 2, 32,  2048, 2048, 128, true,  true,  20, true,  "moe_t1024_e32_k2_g128"},
};

constexpr double kAtol = 5e-2;
constexpr double kRtol = 2e-2;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

void cpu_ref_pair(
    const float* x_row,
    int expert,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    int N,
    int K,
    int group_size,
    bool affine,
    std::vector<double>& out_row) {
    const int groups = K / group_size;
    const size_t row_bytes = static_cast<size_t>(K) / 2;
    out_row.resize(N);
    for (int n = 0; n < N; ++n) {
        const size_t wrow = static_cast<size_t>(expert) * N + n;
        const uint8_t* cptr = codes + wrow * row_bytes;
        const sycl::half* sptr = scales + wrow * groups;
        const sycl::half* bptr = affine ? (biases + wrow * groups) : nullptr;
        double acc = 0.0;
        for (int g = 0; g < groups; ++g) {
            const double sc = static_cast<double>(static_cast<float>(sptr[g]));
            const double bi = affine ? static_cast<double>(static_cast<float>(bptr[g])) : (-8.0 * sc);
            const int k0 = g * group_size;
            for (int j = 0; j < group_size; j += 2) {
                const uint8_t byte = cptr[(k0 + j) >> 1];
                const double w0 = sc * static_cast<double>(byte & 0x0Fu) + bi;
                const double w1 = sc * static_cast<double>((byte >> 4) & 0x0Fu) + bi;
                acc += static_cast<double>(x_row[k0 + j]) * w0 + static_cast<double>(x_row[k0 + j + 1]) * w1;
            }
        }
        out_row[n] = acc;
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
            const int pairs = sh.tokens * sh.top_k;
            const int groups = sh.K / sh.group_size;
            const size_t szX = static_cast<size_t>(sh.tokens) * sh.K;
            const size_t szIdx = static_cast<size_t>(pairs);
            const size_t szCodes = static_cast<size_t>(sh.E) * sh.N * (sh.K / 2);
            const size_t szScales = static_cast<size_t>(sh.E) * sh.N * groups;
            const size_t szOut = static_cast<size_t>(pairs) * sh.N;

            // Generous 64B-aligned scratch for grouping + pass table + gathered FP16 X + extras
            const size_t scratch_bytes =
                align64(static_cast<size_t>(pairs) * 8) +
                align64(static_cast<size_t>(sh.E + 1) * 16) +
                align64(static_cast<size_t>(1 + (pairs + sh.E) * 4) * 4) +
                align64(static_cast<size_t>(pairs) * sh.K * 4) +
                (4u << 20);

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> d_x(-0.6f, 0.6f);
            std::uniform_real_distribution<float> d_s(0.01f, 0.04f);
            std::uniform_real_distribution<float> d_b(-0.2f, 0.2f);
            std::uniform_int_distribution<uint32_t> d_byte(0, 255);

            std::vector<float> hx(szX);
            for (auto& v : hx) v = d_x(rng);

            // Generate routing indices (distinct per token when top_k <= E; optionally skewed with empty experts)
            std::vector<int32_t> hidx(szIdx);
            for (int t = 0; t < sh.tokens; ++t) {
                std::vector<int> chosen;
                chosen.reserve(sh.top_k);
                for (int s = 0; s < sh.top_k; ++s) {
                    int e = 0;
                    if (sh.skewed) {
                        // Concentrate 75% of routing into first half of experts, leaving some empty on edge shapes
                        const int hot = std::max(sh.top_k, sh.E / 2);
                        const bool pick_hot = (rng() % 4) != 0;
                        e = static_cast<int>(pick_hot ? (rng() % hot) : (rng() % std::max(1, sh.E - 1)));
                    } else {
                        e = static_cast<int>(rng() % sh.E);
                    }
                    while (std::find(chosen.begin(), chosen.end(), e) != chosen.end()) {
                        e = (e + 1) % sh.E;
                    }
                    chosen.push_back(e);
                    hidx[static_cast<size_t>(t) * sh.top_k + s] = e;
                }
            }

            std::vector<uint8_t> hcodes(szCodes);
            for (auto& b : hcodes) b = static_cast<uint8_t>(d_byte(rng));
            std::vector<sycl::half> hscales(szScales), hbiases;
            for (auto& sc : hscales) sc = static_cast<sycl::half>(d_s(rng));
            if (sh.affine) {
                hbiases.resize(szScales);
                for (auto& bi : hbiases) bi = static_cast<sycl::half>(d_b(rng));
            }

            float* dx = sycl::aligned_alloc_device<float>(64, szX, q);
            int32_t* didx = sycl::aligned_alloc_device<int32_t>(64, szIdx, q);
            uint8_t* dcodes = sycl::aligned_alloc_device<uint8_t>(64, szCodes, q);
            sycl::half* dscales = sycl::aligned_alloc_device<sycl::half>(64, szScales, q);
            sycl::half* dbiases = sh.affine ? sycl::aligned_alloc_device<sycl::half>(64, szScales, q) : nullptr;
            float* dout = sycl::aligned_alloc_device<float>(64, szOut, q);
            void* dscratch = sycl::aligned_alloc_device(64, scratch_bytes, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memcpy(didx, hidx.data(), szIdx * sizeof(int32_t));
            q.memcpy(dcodes, hcodes.data(), szCodes);
            q.memcpy(dscales, hscales.data(), szScales * sizeof(sycl::half));
            if (sh.affine) q.memcpy(dbiases, hbiases.data(), szScales * sizeof(sycl::half));
            q.memset(dout, 0, szOut * sizeof(float));
            q.wait();

            launch_moe_grouped_gemm(q, dx, didx, dcodes, dscales, dbiases, dout,
                                    dscratch, scratch_bytes,
                                    sh.tokens, sh.top_k, sh.E, sh.N, sh.K, sh.group_size);
            q.wait();

            std::vector<float> got(szOut);
            q.memcpy(got.data(), dout, szOut * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            std::vector<int> check_pairs;
            if (!sh.timed) {
                for (int p = 0; p < pairs; ++p) check_pairs.push_back(p);
            } else {
                check_pairs = {0, 1, 2, pairs / 3, pairs / 2, pairs - 2, pairs - 1};
                std::uniform_int_distribution<int> dp(0, pairs - 1);
                for (int i = 0; i < 24; ++i) check_pairs.push_back(dp(rng));
            }

            std::vector<double> ref_row;
            for (int p : check_pairs) {
                const int t = p / sh.top_k;
                const int e = hidx[p];
                cpu_ref_pair(hx.data() + static_cast<size_t>(t) * sh.K, e,
                             hcodes.data(), hscales.data(), sh.affine ? hbiases.data() : nullptr,
                             sh.N, sh.K, sh.group_size, sh.affine, ref_row);
                sycl_bench::verify_array_into(got.data() + static_cast<size_t>(p) * sh.N,
                                              ref_row.data(), sh.N, kAtol, kRtol, "out", vr);
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.tokens) + ",k=" + std::to_string(sh.top_k) +
                       ",E=" + std::to_string(sh.E) + ",N=" + std::to_string(sh.N) +
                       ",K=" + std::to_string(sh.K) + ",g=" + std::to_string(sh.group_size);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 6, sh.iters, [&]() {
                    launch_moe_grouped_gemm(q, dx, didx, dcodes, dscales, dbiases, dout,
                                            dscratch, scratch_bytes,
                                            sh.tokens, sh.top_k, sh.E, sh.N, sh.K, sh.group_size);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double flops = 2.0 * static_cast<double>(pairs) * sh.N * sh.K;
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dx, q);
            sycl::free(didx, q);
            sycl::free(dcodes, q);
            sycl::free(dscales, q);
            if (dbiases) sycl::free(dbiases, q);
            sycl::free(dout, q);
            sycl::free(dscratch, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

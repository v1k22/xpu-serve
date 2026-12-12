#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kD = 256;

struct Shape {
    int T;
    int N;
    int Hq;
    int Hkv;
    bool kv_i8;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {19,   37,   8,  2, false, 0,  false, "edge_odd_fp16_g4"},
    {23,   53,   12, 2, true,  0,  false, "edge_odd_i8_g6"},
    {7,    31,   16, 2, false, 0,  false, "edge_tiny_fp16_g8"},
    {512,  512,  16, 4, false, 20, true,  "qwen35_4b_t512_fp16"},
    {2048, 2048, 16, 4, false, 8,  true,  "qwen35_4b_t2048_fp16"},
    {2048, 2048, 16, 2, false, 8,  true,  "qwen4_35b_t2048_fp16"},
    {2048, 8192, 16, 2, true,  5,  true,  "qwen4_35b_chunk_n8k_i8"},
    {1024, 4096, 24, 4, false, 6,  true,  "qwen38_27b_chunk_n4k"},
};

constexpr double kAtol = 3e-2;
constexpr double kRtol = 2e-2;

void cpu_ref_row(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& Kf,
    const std::vector<sycl::half>& Vf,
    const std::vector<int8_t>& Ki,
    const std::vector<int8_t>& Vi,
    const std::vector<float>& Ks,
    const std::vector<float>& Vs,
    int t,
    int h,
    const Shape& sh,
    double scale,
    std::vector<double>& scores,
    double* out_row) {
    const int group = sh.Hq / sh.Hkv;
    const int kh = h / group;
    const int k_end = (sh.N - sh.T) + t + 1;
    const sycl::half* qrow = Q.data() + (static_cast<size_t>(t) * sh.Hq + h) * kD;

    double max_s = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < k_end; ++j) {
        const size_t row = static_cast<size_t>(j) * sh.Hkv + kh;
        double dot = 0.0;
        if (!sh.kv_i8) {
            const sycl::half* kr = Kf.data() + row * kD;
            for (int d = 0; d < kD; ++d)
                dot += static_cast<double>(static_cast<float>(qrow[d])) * static_cast<double>(static_cast<float>(kr[d]));
        } else {
            const int8_t* kr = Ki.data() + row * kD;
            const double ks = static_cast<double>(Ks[row]);
            for (int d = 0; d < kD; ++d)
                dot += static_cast<double>(static_cast<float>(qrow[d])) * (static_cast<double>(kr[d]) * ks);
        }
        const double s = dot * scale;
        scores[j] = s;
        if (s > max_s) max_s = s;
    }
    double sum = 0.0;
    for (int j = 0; j < k_end; ++j) {
        const double p = std::exp(scores[j] - max_s);
        scores[j] = p;
        sum += p;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int d = 0; d < kD; ++d) out_row[d] = 0.0;
    for (int j = 0; j < k_end; ++j) {
        const double w = scores[j] * inv;
        const size_t row = static_cast<size_t>(j) * sh.Hkv + kh;
        if (!sh.kv_i8) {
            const sycl::half* vr = Vf.data() + row * kD;
            for (int d = 0; d < kD; ++d) out_row[d] += w * static_cast<double>(static_cast<float>(vr[d]));
        } else {
            const int8_t* vr = Vi.data() + row * kD;
            const double vs = static_cast<double>(Vs[row]);
            for (int d = 0; d < kD; ++d) out_row[d] += w * (static_cast<double>(vr[d]) * vs);
        }
    }
}

sycl_bench::VerifyResult verify_flash256(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& Kf,
    const std::vector<sycl::half>& Vf,
    const std::vector<int8_t>& Ki,
    const std::vector<int8_t>& Vi,
    const std::vector<float>& Ks,
    const std::vector<float>& Vs,
    const std::vector<float>& gotO,
    const Shape& sh,
    double scale,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    for (size_t i = 0; i < gotO.size(); ++i) {
        if (!std::isfinite(gotO[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Out at idx=" + std::to_string(i);
        }
    }
    if (!vr.ok) return vr;

    std::vector<double> scores(sh.N);
    std::vector<double> ref(kD);
    std::vector<std::pair<int, int>> pairs;
    if (!sh.timed) {
        for (int t = 0; t < sh.T; ++t)
            for (int h = 0; h < sh.Hq; ++h) pairs.emplace_back(t, h);
    } else {
        pairs.emplace_back(0, 0);
        pairs.emplace_back(0, sh.Hq - 1);
        pairs.emplace_back(sh.T - 1, 0);
        pairs.emplace_back(sh.T - 1, sh.Hq - 1);
        std::mt19937 rng(seed + 1919u);
        std::uniform_int_distribution<int> dt(0, sh.T - 1), dh(0, sh.Hq - 1);
        for (int i = 0; i < 48; ++i) pairs.emplace_back(dt(rng), dh(rng));
    }
    for (auto [t, h] : pairs) {
        cpu_ref_row(Q, Kf, Vf, Ki, Vi, Ks, Vs, t, h, sh, scale, scores, ref.data());
        const float* got = gotO.data() + (static_cast<size_t>(t) * sh.Hq + h) * kD;
        sycl_bench::verify_array_into(got, ref.data(), kD, kAtol, kRtol, "Out", vr);
        if (vr.bad_count >= 16) break;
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

        constexpr size_t kScratchFloats = 16u * 1024u * 1024u;
        auto* dScratch = static_cast<float*>(sycl::aligned_alloc_device(64, kScratchFloats * sizeof(float), q));

        uint32_t seed_base = 20261219u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

        for (const auto& sh : kShapes) {
            const size_t szQ = static_cast<size_t>(sh.T) * sh.Hq * kD;
            const size_t kv_rows = static_cast<size_t>(sh.N) * sh.Hkv;
            const size_t szKV = kv_rows * kD;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
            std::uniform_int_distribution<int> di8(-120, 120);
            std::uniform_real_distribution<float> dsc(0.004f, 0.008f);

            std::vector<sycl::half> hQ(szQ), hKf, hVf;
            std::vector<int8_t> hKi, hVi;
            std::vector<float> hKs, hVs;
            for (auto& v : hQ) v = sycl::half(dist(rng));

            auto* dQ = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szQ * sizeof(sycl::half), q));
            sycl::half* dKf = nullptr;
            sycl::half* dVf = nullptr;
            int8_t* dKi = nullptr;
            int8_t* dVi = nullptr;
            float* dKs = nullptr;
            float* dVs = nullptr;
            auto* dO = static_cast<float*>(sycl::aligned_alloc_device(64, szQ * sizeof(float), q));

            q.memcpy(dQ, hQ.data(), szQ * sizeof(sycl::half));
            if (!sh.kv_i8) {
                hKf.resize(szKV);
                hVf.resize(szKV);
                for (auto& v : hKf) v = sycl::half(dist(rng));
                for (auto& v : hVf) v = sycl::half(dist(rng));
                dKf = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV * sizeof(sycl::half), q));
                dVf = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV * sizeof(sycl::half), q));
                q.memcpy(dKf, hKf.data(), szKV * sizeof(sycl::half));
                q.memcpy(dVf, hVf.data(), szKV * sizeof(sycl::half));
            } else {
                hKi.resize(szKV);
                hVi.resize(szKV);
                hKs.resize(kv_rows);
                hVs.resize(kv_rows);
                for (auto& v : hKi) v = static_cast<int8_t>(di8(rng));
                for (auto& v : hVi) v = static_cast<int8_t>(di8(rng));
                for (auto& v : hKs) v = dsc(rng);
                for (auto& v : hVs) v = dsc(rng);
                dKi = static_cast<int8_t*>(sycl::aligned_alloc_device(64, szKV, q));
                dVi = static_cast<int8_t*>(sycl::aligned_alloc_device(64, szKV, q));
                dKs = static_cast<float*>(sycl::aligned_alloc_device(64, kv_rows * sizeof(float), q));
                dVs = static_cast<float*>(sycl::aligned_alloc_device(64, kv_rows * sizeof(float), q));
                q.memcpy(dKi, hKi.data(), szKV);
                q.memcpy(dVi, hVi.data(), szKV);
                q.memcpy(dKs, hKs.data(), kv_rows * sizeof(float));
                q.memcpy(dVs, hVs.data(), kv_rows * sizeof(float));
            }
            q.memset(dO, 0, szQ * sizeof(float));
            q.wait();

            launch_flash256_attention(
                q, dQ, dKf, dVf, dKi, dVi, dKs, dVs, dO, dScratch, kScratchFloats,
                sh.T, sh.N, sh.Hq, sh.Hkv, scale, sh.kv_i8);
            q.wait();

            std::vector<float> gotO(szQ);
            q.memcpy(gotO.data(), dO, szQ * sizeof(float)).wait();

            const auto vr = verify_flash256(
                hQ, hKf, hVf, hKi, hVi, hKs, hVs, gotO, sh, static_cast<double>(scale), seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",N=" + std::to_string(sh.N) +
                       ",Hq=" + std::to_string(sh.Hq) + ",Hkv=" + std::to_string(sh.Hkv) +
                       ",D=256," + (sh.kv_i8 ? "I8" : "FP16");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 2, sh.iters, [&]() {
                    launch_flash256_attention(
                        q, dQ, dKf, dVf, dKi, dVi, dKs, dVs, dO, dScratch, kScratchFloats,
                        sh.T, sh.N, sh.Hq, sh.Hkv, scale, sh.kv_i8);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double active_pairs = static_cast<double>(sh.T) * (sh.N - sh.T) +
                                            static_cast<double>(sh.T) * (sh.T + 1) * 0.5;
                const double flops = 4.0 * static_cast<double>(sh.Hq) * active_pairs * static_cast<double>(kD);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dQ, q);
            if (dKf) sycl::free(dKf, q);
            if (dVf) sycl::free(dVf, q);
            if (dKi) sycl::free(dKi, q);
            if (dVi) sycl::free(dVi, q);
            if (dKs) sycl::free(dKs, q);
            if (dVs) sycl::free(dVs, q);
            sycl::free(dO, q);

            records.push_back(std::move(rec));
        }

        sycl::free(dScratch, q);
        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

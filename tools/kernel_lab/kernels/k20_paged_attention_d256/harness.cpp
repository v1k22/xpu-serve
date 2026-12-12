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
    int Hq;
    int Hkv;
    int N;
    bool kv_i8;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {1, 8,  2, 137,   false, 0,  false, "edge_t1_fp16_oddn"},
    {3, 16, 2, 259,   true,  0,  false, "edge_t3_i8_g8_oddn"},
    {5, 12, 2, 193,   false, 0,  false, "edge_t5_fp16_g6_oddn"},
    {1, 16, 4, 16384, false, 30, true,  "qwen35_4b_t1_n16k_fp16"},
    {1, 16, 4, 32768, false, 20, true,  "qwen35_4b_t1_n32k_fp16"},
    {1, 16, 4, 32768, true,  20, true,  "qwen35_4b_t1_n32k_i8"},
    {1, 16, 2, 32768, false, 20, true,  "qwen4_35b_t1_n32k_fp16"},
    {4, 16, 2, 16384, true,  20, true,  "qwen4_35b_t4_n16k_i8"},
};

constexpr double kAtol = 3e-3;
constexpr double kRtol = 3e-3;

void cpu_ref_row(
    const float* q_row,
    const sycl::half* kf,
    const sycl::half* vf,
    const int8_t* ki,
    const int8_t* vi,
    const float* ks,
    const float* vs,
    int Hkv,
    int kh,
    int k_end,
    double scale,
    bool kv_i8,
    std::vector<double>& scores,
    double* out_row) {
    double max_s = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < k_end; ++j) {
        const size_t row = static_cast<size_t>(j) * Hkv + kh;
        double dot = 0.0;
        if (!kv_i8) {
            const sycl::half* kr = kf + row * kD;
            for (int d = 0; d < kD; ++d) dot += static_cast<double>(q_row[d]) * static_cast<double>(static_cast<float>(kr[d]));
        } else {
            const int8_t* kr = ki + row * kD;
            const double sc = static_cast<double>(ks[row]);
            for (int d = 0; d < kD; ++d) dot += static_cast<double>(q_row[d]) * (static_cast<double>(kr[d]) * sc);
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
        const size_t row = static_cast<size_t>(j) * Hkv + kh;
        if (!kv_i8) {
            const sycl::half* vr = vf + row * kD;
            for (int d = 0; d < kD; ++d) out_row[d] += w * static_cast<double>(static_cast<float>(vr[d]));
        } else {
            const int8_t* vr = vi + row * kD;
            const double sc = static_cast<double>(vs[row]);
            for (int d = 0; d < kD; ++d) out_row[d] += w * (static_cast<double>(vr[d]) * sc);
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
        const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

        for (const auto& sh : kShapes) {
            const size_t rows = static_cast<size_t>(sh.T) * sh.Hq;
            const size_t szQ = rows * kD;
            const size_t kv_rows = static_cast<size_t>(sh.N) * sh.Hkv;
            const size_t szKV = kv_rows * kD;
            const size_t scratch_floats = 64u * rows * static_cast<size_t>(kD + 2);

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
            std::uniform_int_distribution<int> di8(-120, 120);
            std::uniform_real_distribution<float> dsc(0.004f, 0.008f);

            std::vector<float> hQ(szQ);
            for (auto& v : hQ) v = dist(rng);

            std::vector<sycl::half> hKf, hVf;
            std::vector<int8_t> hKi, hVi;
            std::vector<float> hKs, hVs;

            auto* dQ = static_cast<float*>(sycl::aligned_alloc_device(64, szQ * sizeof(float), q));
            sycl::half* dKf = nullptr;
            sycl::half* dVf = nullptr;
            int8_t* dKi = nullptr;
            int8_t* dVi = nullptr;
            float* dKs = nullptr;
            float* dVs = nullptr;
            auto* dO = static_cast<float*>(sycl::aligned_alloc_device(64, szQ * sizeof(float), q));
            auto* dScratch = static_cast<float*>(sycl::aligned_alloc_device(64, scratch_floats * sizeof(float), q));

            q.memcpy(dQ, hQ.data(), szQ * sizeof(float));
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

            launch_paged_attention_d256(
                q, dQ, dKf, dVf, dKi, dVi, dKs, dVs, dO, dScratch, scratch_floats,
                sh.T, sh.Hq, sh.Hkv, sh.N, scale, sh.kv_i8);
            q.wait();

            std::vector<float> gotO(szQ);
            q.memcpy(gotO.data(), dO, szQ * sizeof(float)).wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < gotO.size(); ++i) {
                if (!std::isfinite(gotO[i])) {
                    vr.ok = false;
                    vr.bad_count++;
                    if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Out at idx=" + std::to_string(i);
                }
            }
            if (vr.ok) {
                std::vector<double> scores(sh.N), ref(kD);
                const int group = sh.Hq / sh.Hkv;
                for (int t = 0; t < sh.T; ++t) {
                    const int k_end = (sh.N - sh.T) + t + 1;
                    for (int h = 0; h < sh.Hq; ++h) {
                        if (sh.timed && (h % 4 != 0) && h != sh.Hq - 1) continue;
                        const size_t r = static_cast<size_t>(t) * sh.Hq + h;
                        cpu_ref_row(
                            hQ.data() + r * kD,
                            hKf.empty() ? nullptr : hKf.data(),
                            hVf.empty() ? nullptr : hVf.data(),
                            hKi.empty() ? nullptr : hKi.data(),
                            hVi.empty() ? nullptr : hVi.data(),
                            hKs.empty() ? nullptr : hKs.data(),
                            hVs.empty() ? nullptr : hVs.data(),
                            sh.Hkv, h / group, k_end, static_cast<double>(scale), sh.kv_i8, scores, ref.data());
                        sycl_bench::verify_array_into(gotO.data() + r * kD, ref.data(), kD, kAtol, kRtol, "Out", vr);
                        if (vr.bad_count >= 16) break;
                    }
                    if (vr.bad_count >= 16) break;
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",Hq=" + std::to_string(sh.Hq) +
                       ",Hkv=" + std::to_string(sh.Hkv) + ",D=256,N=" + std::to_string(sh.N) +
                       "," + (sh.kv_i8 ? "I8" : "FP16");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_paged_attention_d256(
                        q, dQ, dKf, dVf, dKi, dVi, dKs, dVs, dO, dScratch, scratch_floats,
                        sh.T, sh.Hq, sh.Hkv, sh.N, scale, sh.kv_i8);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective KV + Q/O memory bytes read/written
                const double kv_bytes = sh.kv_i8
                    ? (2.0 * static_cast<double>(szKV) + 2.0 * static_cast<double>(kv_rows) * 4.0)
                    : (2.0 * static_cast<double>(szKV) * 2.0);
                const double bytes = kv_bytes + 2.0 * static_cast<double>(szQ) * 4.0;
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dQ, q);
            if (dKf) sycl::free(dKf, q);
            if (dVf) sycl::free(dVf, q);
            if (dKi) sycl::free(dKi, q);
            if (dVi) sycl::free(dVi, q);
            if (dKs) sycl::free(dKs, q);
            if (dVs) sycl::free(dVs, q);
            sycl::free(dO, q);
            sycl::free(dScratch, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

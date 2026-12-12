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
    int N1;
    int N2;
    bool has_bias;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {7,    8, 37,   0,  false, 0,  false, "edge_odd_single_part"},
    {5,    8, 61,   19, true,  0,  false, "edge_odd_split_bias"},
    {13,   4, 129,  31, true,  0,  false, "edge_hq4_split_bias"},
    {50,   8, 928,  50, true,  40, true,  "pi05_expert_3cam"},
    {50,   8, 672,  50, true,  40, true,  "pi05_expert_2cam"},
    {50,   8, 1184, 50, true,  35, true,  "pi05_expert_4cam"},
    {928,  8, 928,  0,  true,  15, true,  "pi05_vlm_prefix_3cam"},
    {1184, 8, 1184, 0,  false, 12, true,  "pi05_vlm_prefix_4cam"},
};

constexpr double kAtol = 2e-2;
constexpr double kRtol = 2e-2;

void cpu_ref_row(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& K1,
    const std::vector<sycl::half>& V1,
    const std::vector<sycl::half>& K2,
    const std::vector<sycl::half>& V2,
    const std::vector<float>* bias,
    int row,
    int N1,
    int N2,
    double scale,
    std::vector<double>& scores,
    double* out_row) {
    const int N = N1 + N2;
    const sycl::half* qrow = Q.data() + static_cast<size_t>(row) * kD;
    double max_s = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < N; ++j) {
        const sycl::half* krow = (j < N1)
            ? (K1.data() + static_cast<size_t>(j) * kD)
            : (K2.data() + static_cast<size_t>(j - N1) * kD);
        double dot = 0.0;
        for (int d = 0; d < kD; ++d) {
            dot += static_cast<double>(static_cast<float>(qrow[d])) *
                   static_cast<double>(static_cast<float>(krow[d]));
        }
        double s = dot * scale + (bias ? static_cast<double>((*bias)[j]) : 0.0);
        scores[j] = s;
        if (s > max_s) max_s = s;
    }
    double sum = 0.0;
    for (int j = 0; j < N; ++j) {
        double p = std::exp(scores[j] - max_s);
        scores[j] = p;
        sum += p;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int d = 0; d < kD; ++d) out_row[d] = 0.0;
    for (int j = 0; j < N; ++j) {
        const double w = scores[j] * inv_sum;
        if (w == 0.0) continue;
        const sycl::half* vrow = (j < N1)
            ? (V1.data() + static_cast<size_t>(j) * kD)
            : (V2.data() + static_cast<size_t>(j - N1) * kD);
        for (int d = 0; d < kD; ++d) {
            out_row[d] += w * static_cast<double>(static_cast<float>(vrow[d]));
        }
    }
}

sycl_bench::VerifyResult verify_mqa(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& K1,
    const std::vector<sycl::half>& V1,
    const std::vector<sycl::half>& K2,
    const std::vector<sycl::half>& V2,
    const std::vector<float>* bias,
    const std::vector<float>& gotO,
    const Shape& sh,
    double scale,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    const int total_rows = sh.T * sh.Hq;
    const int N = sh.N1 + sh.N2;
    std::vector<double> scores(N);
    std::vector<double> ref_row(kD);

    std::vector<int> rows_to_check;
    if (!sh.timed || total_rows <= 64) {
        rows_to_check.reserve(total_rows);
        for (int r = 0; r < total_rows; ++r) rows_to_check.push_back(r);
    } else {
        // Check first 16, last 16, and 32 deterministic random rows (covers all head & tile boundaries)
        for (int r = 0; r < 16; ++r) rows_to_check.push_back(r);
        for (int r = total_rows - 16; r < total_rows; ++r) rows_to_check.push_back(r);
        std::mt19937 rng(seed + 777u);
        std::uniform_int_distribution<int> dist(16, total_rows - 17);
        for (int i = 0; i < 32; ++i) rows_to_check.push_back(dist(rng));
    }

    // Also scan entire output for non-finite values
    for (size_t i = 0; i < gotO.size(); ++i) {
        if (!std::isfinite(gotO[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite output at idx=" + std::to_string(i);
        }
    }
    if (!vr.ok) return vr;

    for (int r : rows_to_check) {
        cpu_ref_row(Q, K1, V1, K2, V2, bias, r, sh.N1, sh.N2, scale, scores, ref_row.data());
        const float* got_row = gotO.data() + static_cast<size_t>(r) * kD;
        sycl_bench::verify_array_into(got_row, ref_row.data(), kD, kAtol, kRtol, "Out", vr);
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

        uint32_t seed_base = 20261215u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

        for (const auto& sh : kShapes) {
            const size_t rows = static_cast<size_t>(sh.T) * sh.Hq;
            const size_t szQ = rows * kD;
            const size_t szKV1 = static_cast<size_t>(sh.N1) * kD;
            const size_t szKV2 = static_cast<size_t>(sh.N2) * kD;
            const int N = sh.N1 + sh.N2;
            const size_t scratch_floats = 32u * rows * static_cast<size_t>(kD + 2);

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

            std::vector<sycl::half> hQ(szQ), hK1(szKV1), hV1(szKV1), hK2(szKV2), hV2(szKV2);
            for (auto& v : hQ) v = sycl::half(dist(rng));
            for (auto& v : hK1) v = sycl::half(dist(rng));
            for (auto& v : hV1) v = sycl::half(dist(rng));
            for (auto& v : hK2) v = sycl::half(dist(rng));
            for (auto& v : hV2) v = sycl::half(dist(rng));

            std::vector<float> hBias;
            if (sh.has_bias) {
                hBias.assign(N, 0.0f);
                // Mask last ~15% of part-1 keys like padded prompt tokens in pi0.5
                const int pad_start = (sh.N1 * 85) / 100;
                for (int j = pad_start; j < sh.N1; ++j) hBias[j] = -1e9f;
            }

            auto* dQ = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szQ * sizeof(sycl::half), q));
            auto* dK1 = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV1 * sizeof(sycl::half), q));
            auto* dV1 = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV1 * sizeof(sycl::half), q));
            sycl::half* dK2 = sh.N2 > 0
                ? static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV2 * sizeof(sycl::half), q))
                : nullptr;
            sycl::half* dV2 = sh.N2 > 0
                ? static_cast<sycl::half*>(sycl::aligned_alloc_device(64, szKV2 * sizeof(sycl::half), q))
                : nullptr;
            float* dBias = sh.has_bias
                ? static_cast<float*>(sycl::aligned_alloc_device(64, static_cast<size_t>(N) * sizeof(float), q))
                : nullptr;
            auto* dO = static_cast<float*>(sycl::aligned_alloc_device(64, szQ * sizeof(float), q));
            auto* dScratch = static_cast<float*>(sycl::aligned_alloc_device(64, scratch_floats * sizeof(float), q));

            q.memcpy(dQ, hQ.data(), szQ * sizeof(sycl::half));
            q.memcpy(dK1, hK1.data(), szKV1 * sizeof(sycl::half));
            q.memcpy(dV1, hV1.data(), szKV1 * sizeof(sycl::half));
            if (sh.N2 > 0) {
                q.memcpy(dK2, hK2.data(), szKV2 * sizeof(sycl::half));
                q.memcpy(dV2, hV2.data(), szKV2 * sizeof(sycl::half));
            }
            if (sh.has_bias) q.memcpy(dBias, hBias.data(), static_cast<size_t>(N) * sizeof(float));
            q.memset(dO, 0, szQ * sizeof(float));
            q.wait();

            launch_mqa_attention_d256(
                q, dQ, dK1, dV1, sh.N1, dK2, dV2, sh.N2, dBias, dO, dScratch, scratch_floats, sh.T, sh.Hq, scale);
            q.wait();

            std::vector<float> gotO(szQ);
            q.memcpy(gotO.data(), dO, szQ * sizeof(float)).wait();

            const auto vr = verify_mqa(
                hQ, hK1, hV1, hK2, hV2, sh.has_bias ? &hBias : nullptr, gotO, sh, static_cast<double>(scale), seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",Hq=" + std::to_string(sh.Hq) +
                       ",N1=" + std::to_string(sh.N1) + ",N2=" + std::to_string(sh.N2) +
                       ",D=256" + (sh.has_bias ? ",bias" : "");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_mqa_attention_d256(
                        q, dQ, dK1, dV1, sh.N1, dK2, dV2, sh.N2, dBias, dO, dScratch, scratch_floats, sh.T, sh.Hq, scale);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // 2*D for QK^T + 2*D for PV per (row, key)
                const double flops = 4.0 * static_cast<double>(rows) * static_cast<double>(N) * static_cast<double>(kD);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dQ, q);
            sycl::free(dK1, q);
            sycl::free(dV1, q);
            if (dK2) sycl::free(dK2, q);
            if (dV2) sycl::free(dV2, q);
            if (dBias) sycl::free(dBias, q);
            sycl::free(dO, q);
            sycl::free(dScratch, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

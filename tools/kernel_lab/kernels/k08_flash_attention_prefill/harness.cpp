#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Shape {
    int T;
    int N;
    int Hq;
    int Hkv;
    int D;
    bool causal;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned correctness shapes + 5 diverse LLM prefill/ViT perf shapes.
constexpr Shape kShapes[] = {
    {19,   37,   6,  2,  64,  true,  0,  false, "edge_odd_causal_gqa"},
    {23,   29,   4,  4,  96,  false, 0,  false, "edge_noncausal_d96"},
    {7,    13,   8,  1,  128, true,  0,  false, "edge_tiny_mqa_d128"},
    {512,  512,  32, 8,  64,  true,  25, true,  "prefill_t512_d64"},
    {1024, 1024, 32, 8,  128, true,  12, true,  "prefill_t1024_d128"},
    {2048, 2048, 32, 8,  128, true,  6,  true,  "prefill_t2048_d128"},
    {512,  2048, 32, 4,  128, true,  10, true,  "chunked_t512_n2048"},
    {1024, 1024, 16, 16, 128, false, 10, true,  "full_t1024_noncausal"},
};

constexpr double kAtol = 2e-2;
constexpr double kRtol = 2e-2;

void cpu_ref_row(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& K,
    const std::vector<sycl::half>& V,
    int t,
    int h,
    const Shape& sh,
    double scale,
    std::vector<double>& scores,
    double* out_row) {
    const int group = sh.Hq / sh.Hkv;
    const int kh = h / group;
    const int k_end = sh.causal ? ((sh.N - sh.T) + t + 1) : sh.N;
    const size_t q_off = (static_cast<size_t>(t) * sh.Hq + h) * sh.D;

    scores.resize(k_end);
    double max_s = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < k_end; ++k) {
        const size_t k_off = (static_cast<size_t>(k) * sh.Hkv + kh) * sh.D;
        double dot = 0.0;
        for (int d = 0; d < sh.D; ++d) {
            dot += static_cast<double>(static_cast<float>(Q[q_off + d])) *
                   static_cast<double>(static_cast<float>(K[k_off + d]));
        }
        const double s = dot * scale;
        scores[k] = s;
        if (s > max_s) max_s = s;
    }

    double sum_e = 0.0;
    for (int k = 0; k < k_end; ++k) {
        const double e = std::exp(scores[k] - max_s);
        scores[k] = e;
        sum_e += e;
    }
    const double inv_sum = 1.0 / sum_e;

    for (int d = 0; d < sh.D; ++d) out_row[d] = 0.0;
    for (int k = 0; k < k_end; ++k) {
        const double p = scores[k] * inv_sum;
        const size_t v_off = (static_cast<size_t>(k) * sh.Hkv + kh) * sh.D;
        for (int d = 0; d < sh.D; ++d) {
            out_row[d] += p * static_cast<double>(static_cast<float>(V[v_off + d]));
        }
    }
}

sycl_bench::VerifyResult verify_attention(
    const std::vector<sycl::half>& hQ,
    const std::vector<sycl::half>& hK,
    const std::vector<sycl::half>& hV,
    const std::vector<float>& gotO,
    const Shape& sh,
    double scale,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    const size_t total = static_cast<size_t>(sh.T) * sh.Hq * sh.D;
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(gotO[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Out at idx=" + std::to_string(i);
        }
    }
    if (!vr.ok) return vr;

    std::vector<double> scores;
    const double work = static_cast<double>(sh.T) * sh.N * sh.Hq * sh.D;
    if (work <= 5.0e7) {
        std::vector<double> ref(total);
        for (int t = 0; t < sh.T; ++t) {
            for (int h = 0; h < sh.Hq; ++h) {
                cpu_ref_row(hQ, hK, hV, t, h, sh, scale, scores,
                            ref.data() + (static_cast<size_t>(t) * sh.Hq + h) * sh.D);
            }
        }
        sycl_bench::verify_array_into(gotO.data(), ref.data(), total, kAtol, kRtol, "Out", vr);
        return vr;
    }

    // For large perf shapes: verify boundary rows (first, last, middle) + 64 pseudo-random (t, h) rows in FP64
    std::vector<std::pair<int, int>> rows;
    rows.reserve(96);
    rows.push_back({0, 0});
    rows.push_back({0, sh.Hq - 1});
    rows.push_back({sh.T / 2, sh.Hq / 2});
    rows.push_back({sh.T - 1, 0});
    rows.push_back({sh.T - 1, sh.Hq - 1});
    std::mt19937 rng(seed ^ 0x517CC1B7u);
    std::uniform_int_distribution<int> dt(0, sh.T - 1);
    std::uniform_int_distribution<int> dh(0, sh.Hq - 1);
    for (int i = 0; i < 64; ++i) rows.push_back({dt(rng), dh(rng)});

    std::vector<float> sub_got(rows.size() * sh.D);
    std::vector<double> sub_ref(rows.size() * sh.D);
    for (size_t i = 0; i < rows.size(); ++i) {
        const int t = rows[i].first;
        const int h = rows[i].second;
        const size_t off = (static_cast<size_t>(t) * sh.Hq + h) * sh.D;
        for (int d = 0; d < sh.D; ++d) sub_got[i * sh.D + d] = gotO[off + d];
        cpu_ref_row(hQ, hK, hV, t, h, sh, scale, scores, sub_ref.data() + i * sh.D);
    }
    sycl_bench::verify_array_into(sub_got.data(), sub_ref.data(), sub_got.size(), kAtol, kRtol, "Out", vr);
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

        uint32_t seed_base = 20261218u;
        for (const auto& sh : kShapes) {
            const size_t szQ = static_cast<size_t>(sh.T) * sh.Hq * sh.D;
            const size_t szKV = static_cast<size_t>(sh.N) * sh.Hkv * sh.D;
            const float scale = 1.0f / std::sqrt(static_cast<float>(sh.D));

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

            std::vector<sycl::half> hQ(szQ), hK(szKV), hV(szKV);
            for (size_t i = 0; i < szQ; ++i) hQ[i] = sycl::half(dist(rng));
            for (size_t i = 0; i < szKV; ++i) hK[i] = sycl::half(dist(rng));
            for (size_t i = 0; i < szKV; ++i) hV[i] = sycl::half(dist(rng));

            sycl::half* dQ = sycl::malloc_device<sycl::half>(szQ, q);
            sycl::half* dK = sycl::malloc_device<sycl::half>(szKV, q);
            sycl::half* dV = sycl::malloc_device<sycl::half>(szKV, q);
            float* dO = sycl::malloc_device<float>(szQ, q);

            q.memcpy(dQ, hQ.data(), szQ * sizeof(sycl::half));
            q.memcpy(dK, hK.data(), szKV * sizeof(sycl::half));
            q.memcpy(dV, hV.data(), szKV * sizeof(sycl::half));
            q.memset(dO, 0, szQ * sizeof(float));
            q.wait();

            launch_flash_attention(q, dQ, dK, dV, dO, sh.T, sh.N, sh.Hq, sh.Hkv, sh.D, scale, sh.causal);
            q.wait();

            std::vector<float> gotO(szQ);
            q.memcpy(gotO.data(), dO, szQ * sizeof(float));
            q.wait();

            const auto vr = verify_attention(hQ, hK, hV, gotO, sh, static_cast<double>(scale), seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",N=" + std::to_string(sh.N) +
                       ",Hq=" + std::to_string(sh.Hq) + ",Hkv=" + std::to_string(sh.Hkv) +
                       ",D=" + std::to_string(sh.D) + (sh.causal ? ",causal" : ",full");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_flash_attention(q, dQ, dK, dV, dO, sh.T, sh.N, sh.Hq, sh.Hkv, sh.D, scale, sh.causal);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective FLOPs: 2*D for QK^T + 2*D for PV per active (t, k) pair
                const double active_pairs = sh.causal
                    ? (static_cast<double>(sh.T) * (sh.N - sh.T) +
                       static_cast<double>(sh.T) * (sh.T + 1) * 0.5)
                    : (static_cast<double>(sh.T) * sh.N);
                const double flops = 4.0 * static_cast<double>(sh.Hq) * active_pairs * static_cast<double>(sh.D);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dQ, q);
            sycl::free(dK, q);
            sycl::free(dV, q);
            sycl::free(dO, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

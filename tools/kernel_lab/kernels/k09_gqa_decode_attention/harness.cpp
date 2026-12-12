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

struct Shape {
    int T;
    int Hq;
    int Hkv;
    int D;
    int N;
    bool causal;
    bool kv_i8;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden edge shapes + 5 long-context (>34-69 MB KV cache >> 18 MB L2) B60 decode/verify shapes.
constexpr Shape kShapes[] = {
    {1, 6,  2, 64,  137,   true,  false, 0,  false, "edge_t1_fp16_d64_oddn"},
    {3, 8,  2, 128, 259,   true,  true,  0,  false, "edge_t3_i8_d128_oddn"},
    {2, 4,  4, 96,  193,   false, false, 0,  false, "edge_t2_fp16_d96_full"},
    {1, 32, 8, 128, 16384, true,  false, 50, true,  "decode_t1_fp16_n16k"},
    {1, 32, 4, 128, 32768, true,  false, 50, true,  "decode_t1_fp16_n32k"},
    {1, 32, 8, 128, 32768, true,  true,  50, true,  "decode_t1_i8_n32k"},
    {4, 32, 8, 128, 16384, true,  false, 40, true,  "verify_t4_fp16_n16k"},
    {8, 32, 8, 128, 16384, true,  true,  40, true,  "verify_t8_i8_n16k"},
};

constexpr double kAtol = 1e-3;
constexpr double kRtol = 1e-3;
constexpr size_t kMaxSplits = 64;

void cpu_ref_row(
    const float* q_row,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    int Hkv,
    int D,
    int kh,
    int j_end,
    float scale,
    bool kv_i8,
    std::vector<double>& out_row) {
    std::vector<double> scores(j_end);
    double max_s = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < j_end; ++j) {
        const size_t row = static_cast<size_t>(j) * Hkv + kh;
        double dot = 0.0;
        if (!kv_i8) {
            const sycl::half* kr = k_fp16 + row * D;
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(q_row[d]) * static_cast<double>(static_cast<float>(kr[d]));
            }
        } else {
            const int8_t* kr = k_i8 + row * D;
            const double ks = static_cast<double>(k_scales[row]);
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(q_row[d]) * static_cast<double>(kr[d]);
            }
            dot *= ks;
        }
        const double sc = dot * static_cast<double>(scale);
        scores[j] = sc;
        if (sc > max_s) max_s = sc;
    }

    double denom = 0.0;
    for (int j = 0; j < j_end; ++j) {
        scores[j] = std::exp(scores[j] - max_s);
        denom += scores[j];
    }
    const double inv_d = 1.0 / denom;

    out_row.assign(D, 0.0);
    for (int j = 0; j < j_end; ++j) {
        const double w = scores[j] * inv_d;
        const size_t row = static_cast<size_t>(j) * Hkv + kh;
        if (!kv_i8) {
            const sycl::half* vr = v_fp16 + row * D;
            for (int d = 0; d < D; ++d) {
                out_row[d] += w * static_cast<double>(static_cast<float>(vr[d]));
            }
        } else {
            const int8_t* vr = v_i8 + row * D;
            const double wv = w * static_cast<double>(v_scales[row]);
            for (int d = 0; d < D; ++d) {
                out_row[d] += wv * static_cast<double>(vr[d]);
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

        uint32_t seed_base = 20261209u;
        for (const auto& sh : kShapes) {
            const size_t szQ = static_cast<size_t>(sh.T) * sh.Hq * sh.D;
            const size_t szKV = static_cast<size_t>(sh.N) * sh.Hkv * sh.D;
            const size_t szSc = static_cast<size_t>(sh.N) * sh.Hkv;
            const size_t scratch_floats = static_cast<size_t>(sh.T) * sh.Hq * kMaxSplits * (sh.D + 2);
            const float scale = 1.0f / std::sqrt(static_cast<float>(sh.D));

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::uniform_int_distribution<int> di8(-127, 127);
            std::uniform_real_distribution<float> dsc(0.004f, 0.012f);

            std::vector<float> hq(szQ);
            for (auto& x : hq) x = dist(rng);

            std::vector<sycl::half> hk_h, hv_h;
            std::vector<int8_t> hk_i8, hv_i8;
            std::vector<float> hks, hvs;

            sycl::half* dk_h = nullptr;
            sycl::half* dv_h = nullptr;
            int8_t* dk_i8 = nullptr;
            int8_t* dv_i8 = nullptr;
            float* dks = nullptr;
            float* dvs = nullptr;

            float* dq = sycl::malloc_device<float>(szQ, q);
            float* dout = sycl::malloc_device<float>(szQ, q);
            float* dscratch = sycl::malloc_device<float>(scratch_floats, q);
            q.memcpy(dq, hq.data(), szQ * sizeof(float));
            q.memset(dout, 0, szQ * sizeof(float));

            if (!sh.kv_i8) {
                hk_h.resize(szKV);
                hv_h.resize(szKV);
                for (size_t i = 0; i < szKV; ++i) {
                    hk_h[i] = static_cast<sycl::half>(dist(rng));
                    hv_h[i] = static_cast<sycl::half>(dist(rng));
                }
                dk_h = sycl::malloc_device<sycl::half>(szKV, q);
                dv_h = sycl::malloc_device<sycl::half>(szKV, q);
                q.memcpy(dk_h, hk_h.data(), szKV * sizeof(sycl::half));
                q.memcpy(dv_h, hv_h.data(), szKV * sizeof(sycl::half));
            } else {
                hk_i8.resize(szKV);
                hv_i8.resize(szKV);
                hks.resize(szSc);
                hvs.resize(szSc);
                for (size_t i = 0; i < szKV; ++i) {
                    hk_i8[i] = static_cast<int8_t>(di8(rng));
                    hv_i8[i] = static_cast<int8_t>(di8(rng));
                }
                for (size_t i = 0; i < szSc; ++i) {
                    hks[i] = dsc(rng);
                    hvs[i] = dsc(rng);
                }
                dk_i8 = sycl::malloc_device<int8_t>(szKV, q);
                dv_i8 = sycl::malloc_device<int8_t>(szKV, q);
                dks = sycl::malloc_device<float>(szSc, q);
                dvs = sycl::malloc_device<float>(szSc, q);
                q.memcpy(dk_i8, hk_i8.data(), szKV * sizeof(int8_t));
                q.memcpy(dv_i8, hv_i8.data(), szKV * sizeof(int8_t));
                q.memcpy(dks, hks.data(), szSc * sizeof(float));
                q.memcpy(dvs, hvs.data(), szSc * sizeof(float));
            }
            q.wait();

            launch_gqa_decode_attention(q, dq, dk_h, dv_h, dk_i8, dv_i8, dks, dvs, dout,
                                        dscratch, scratch_floats,
                                        sh.T, sh.Hq, sh.Hkv, sh.D, sh.N, scale, sh.causal, sh.kv_i8);
            q.wait();

            std::vector<float> got(szQ);
            q.memcpy(got.data(), dout, szQ * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            const int gqa = sh.Hq / sh.Hkv;
            std::vector<std::pair<int, int>> check_pairs;
            if (!sh.timed) {
                for (int t = 0; t < sh.T; ++t)
                    for (int h = 0; h < sh.Hq; ++h)
                        check_pairs.push_back({t, h});
            } else {
                // Sample across first/last tokens and multiple KV-head groups
                std::vector<int> ts = {0, sh.T - 1};
                if (sh.T > 2) ts.push_back(sh.T / 2);
                std::vector<int> hs = {0, 1, gqa - 1, gqa, sh.Hq / 2, sh.Hq - 1};
                for (int t : ts) {
                    for (int h : hs) {
                        if (h < sh.Hq) check_pairs.push_back({t, h});
                    }
                }
            }

            std::vector<double> ref_row;
            for (const auto& [t, h] : check_pairs) {
                const int kh = h / gqa;
                const int j_end = sh.causal ? (sh.N - sh.T + t + 1) : sh.N;
                const size_t off = (static_cast<size_t>(t) * sh.Hq + h) * sh.D;
                cpu_ref_row(hq.data() + off,
                            hk_h.empty() ? nullptr : hk_h.data(),
                            hv_h.empty() ? nullptr : hv_h.data(),
                            hk_i8.empty() ? nullptr : hk_i8.data(),
                            hv_i8.empty() ? nullptr : hv_i8.data(),
                            hks.empty() ? nullptr : hks.data(),
                            hvs.empty() ? nullptr : hvs.data(),
                            sh.Hkv, sh.D, kh, j_end, scale, sh.kv_i8, ref_row);
                sycl_bench::verify_array_into(got.data() + off, ref_row.data(), sh.D, kAtol, kRtol, "out", vr);
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",Hq=" + std::to_string(sh.Hq) +
                       ",Hkv=" + std::to_string(sh.Hkv) + ",D=" + std::to_string(sh.D) +
                       ",N=" + std::to_string(sh.N) + (sh.kv_i8 ? ",I8" : ",FP16");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 8, sh.iters, [&]() {
                    launch_gqa_decode_attention(q, dq, dk_h, dv_h, dk_i8, dv_i8, dks, dvs, dout,
                                                dscratch, scratch_floats,
                                                sh.T, sh.Hq, sh.Hkv, sh.D, sh.N, scale, sh.causal, sh.kv_i8);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Minimum algorithmic bytes: read K & V caches once + read Q + write O
                const double kv_bytes = sh.kv_i8
                    ? (2.0 * static_cast<double>(szKV) * 1.0 + 2.0 * static_cast<double>(szSc) * 4.0)
                    : (2.0 * static_cast<double>(szKV) * 2.0);
                const double qo_bytes = 2.0 * static_cast<double>(szQ) * 4.0;
                rec.throughput = ((kv_bytes + qo_bytes) / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dq, q);
            sycl::free(dout, q);
            sycl::free(dscratch, q);
            if (dk_h) sycl::free(dk_h, q);
            if (dv_h) sycl::free(dv_h, q);
            if (dk_i8) sycl::free(dk_i8, q);
            if (dv_i8) sycl::free(dv_i8, q);
            if (dks) sycl::free(dks, q);
            if (dvs) sycl::free(dvs, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

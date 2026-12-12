#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kD = 128;

struct Shape {
    int T;
    int Hk;
    int Hv;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {64,   2,  4,  0,  false, "edge_1chunk_hk2_hv4"},
    {128,  4,  8,  0,  false, "edge_2chunks_hk4_hv8"},
    {192,  2,  8,  0,  false, "edge_3chunks_g4"},
    {512,  16, 32, 20, true,  "qwen35_4b_t512_hv32"},
    {1024, 16, 32, 12, true,  "qwen4_35b_t1024_hv32"},
    {2048, 16, 32, 8,  true,  "qwen4_35b_t2048_hv32"},
    {1024, 16, 48, 10, true,  "qwen38_27b_t1024_hv48"},
    {2048, 16, 48, 6,  true,  "qwen38_27b_t2048_hv48"},
};

constexpr double kAtol = 3e-3;
constexpr double kRtol = 3e-3;

double cpu_softplus(double x) {
    return (x > 20.0) ? x : std::log1p(std::exp(x));
}

void cpu_ref_head(
    const std::vector<float>& y,
    const std::vector<float>& a,
    const std::vector<float>& b,
    const std::vector<float>& dt_bias,
    const std::vector<float>& neg_a,
    const std::vector<float>& state_in,
    int T,
    int Hk,
    int Hv,
    int hv,
    std::vector<double>& ref_state,
    std::vector<double>& ref_out_head) {
    const int ratio = Hv / Hk;
    const int kh = hv / ratio;
    const int C = (2 * Hk + Hv) * kD;
    const int q_off = kh * kD;
    const int k_off = (Hk + kh) * kD;
    const int v_off = (2 * Hk + hv) * kD;

    ref_state.resize(kD * kD);
    const size_t st_base = static_cast<size_t>(hv) * kD * kD;
    for (int idx = 0; idx < kD * kD; ++idx) ref_state[idx] = static_cast<double>(state_in[st_base + idx]);
    ref_out_head.resize(static_cast<size_t>(T) * kD);

    std::vector<double> kv(kD), delta(kD);
    for (int t = 0; t < T; ++t) {
        const float* yrow = y.data() + static_cast<size_t>(t) * C;
        const double log_dec = static_cast<double>(neg_a[hv]) *
                               cpu_softplus(static_cast<double>(a[static_cast<size_t>(t) * Hv + hv]) +
                                            static_cast<double>(dt_bias[hv]));
        const double dec = std::exp(log_dec);
        const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(b[static_cast<size_t>(t) * Hv + hv])));

        for (int j = 0; j < kD; ++j) kv[j] = 0.0;
        for (int i = 0; i < kD; ++i) {
            const double ki = static_cast<double>(yrow[k_off + i]);
            double* srow = ref_state.data() + i * kD;
            for (int j = 0; j < kD; ++j) {
                srow[j] *= dec;
                kv[j] += srow[j] * ki;
            }
        }
        for (int j = 0; j < kD; ++j) {
            delta[j] = beta * (static_cast<double>(yrow[v_off + j]) - kv[j]);
        }
        double* orow = ref_out_head.data() + static_cast<size_t>(t) * kD;
        for (int j = 0; j < kD; ++j) orow[j] = 0.0;
        for (int i = 0; i < kD; ++i) {
            const double ki = static_cast<double>(yrow[k_off + i]);
            const double qi = static_cast<double>(yrow[q_off + i]);
            double* srow = ref_state.data() + i * kD;
            for (int j = 0; j < kD; ++j) {
                srow[j] += ki * delta[j];
                orow[j] += srow[j] * qi;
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

        uint32_t seed_base = 20261221u;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(kD));

        for (const auto& sh : kShapes) {
            const int C = (2 * sh.Hk + sh.Hv) * kD;
            const size_t szY = static_cast<size_t>(sh.T) * C;
            const size_t szAB = static_cast<size_t>(sh.T) * sh.Hv;
            const size_t szS = static_cast<size_t>(sh.Hv) * kD * kD;
            const size_t szO = static_cast<size_t>(sh.T) * sh.Hv * kD;
            const size_t chunks = static_cast<size_t>(sh.T / 64);
            const size_t scratch_bytes = chunks * static_cast<size_t>(sh.Hv) * 131072u;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::uniform_real_distribution<float> da(-1.5f, 0.5f);
            std::uniform_real_distribution<float> db(-1.0f, 1.0f);
            std::uniform_real_distribution<float> dneg(-0.4f, -0.05f);
            std::uniform_real_distribution<float> dst(-0.15f, 0.15f);

            std::vector<float> hY(szY), hA(szAB), hB(szAB), hDt(sh.Hv), hNegA(sh.Hv), hSin(szS);
            // Populate q (L2-normed * q_scale), k (L2-normed), v
            for (int t = 0; t < sh.T; ++t) {
                float* row = hY.data() + static_cast<size_t>(t) * C;
                for (int kh = 0; kh < sh.Hk; ++kh) {
                    float qn = 0.0f, kn = 0.0f;
                    float* qp = row + kh * kD;
                    float* kp = row + (sh.Hk + kh) * kD;
                    for (int d = 0; d < kD; ++d) {
                        qp[d] = dist(rng);
                        kp[d] = dist(rng);
                        qn += qp[d] * qp[d];
                        kn += kp[d] * kp[d];
                    }
                    const float qi = q_scale / std::sqrt(qn + 1e-6f);
                    const float ki = 1.0f / std::sqrt(kn + 1e-6f);
                    for (int d = 0; d < kD; ++d) {
                        qp[d] *= qi;
                        kp[d] *= ki;
                    }
                }
                float* vp = row + (2 * sh.Hk) * kD;
                for (int i = 0; i < sh.Hv * kD; ++i) vp[i] = 0.5f * dist(rng);
            }
            for (auto& v : hA) v = da(rng);
            for (auto& v : hB) v = db(rng);
            for (auto& v : hDt) v = 0.2f * db(rng);
            for (auto& v : hNegA) v = dneg(rng);
            for (auto& v : hSin) v = dst(rng);

            auto* dY = static_cast<float*>(sycl::aligned_alloc_device(64, szY * sizeof(float), q));
            auto* dA = static_cast<float*>(sycl::aligned_alloc_device(64, szAB * sizeof(float), q));
            auto* dB = static_cast<float*>(sycl::aligned_alloc_device(64, szAB * sizeof(float), q));
            auto* dDt = static_cast<float*>(sycl::aligned_alloc_device(64, sh.Hv * sizeof(float), q));
            auto* dNegA = static_cast<float*>(sycl::aligned_alloc_device(64, sh.Hv * sizeof(float), q));
            auto* dSin = static_cast<float*>(sycl::aligned_alloc_device(64, szS * sizeof(float), q));
            auto* dSout = static_cast<float*>(sycl::aligned_alloc_device(64, szS * sizeof(float), q));
            auto* dOut = static_cast<float*>(sycl::aligned_alloc_device(64, szO * sizeof(float), q));
            void* dScratch = sycl::aligned_alloc_device(64, scratch_bytes, q);

            q.memcpy(dY, hY.data(), szY * sizeof(float));
            q.memcpy(dA, hA.data(), szAB * sizeof(float));
            q.memcpy(dB, hB.data(), szAB * sizeof(float));
            q.memcpy(dDt, hDt.data(), sh.Hv * sizeof(float));
            q.memcpy(dNegA, hNegA.data(), sh.Hv * sizeof(float));
            q.memcpy(dSin, hSin.data(), szS * sizeof(float));
            q.memset(dSout, 0, szS * sizeof(float));
            q.memset(dOut, 0, szO * sizeof(float));
            q.wait();

            launch_gdn_scan(q, dY, dA, dB, dDt, dNegA, dSin, dSout, dOut, dScratch, scratch_bytes, sh.T, sh.Hk, sh.Hv);
            q.wait();

            std::vector<float> gotS(szS), gotO(szO);
            q.memcpy(gotS.data(), dSout, szS * sizeof(float));
            q.memcpy(gotO.data(), dOut, szO * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < gotO.size(); ++i) {
                if (!std::isfinite(gotO[i])) {
                    vr.ok = false;
                    vr.bad_count++;
                    if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Out at idx=" + std::to_string(i);
                }
            }
            for (size_t i = 0; i < gotS.size() && vr.ok; ++i) {
                if (!std::isfinite(gotS[i])) {
                    vr.ok = false;
                    vr.bad_count++;
                    if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite state_out at idx=" + std::to_string(i);
                }
            }
            if (vr.ok) {
                std::vector<int> heads;
                if (!sh.timed) {
                    for (int hv = 0; hv < sh.Hv; ++hv) heads.push_back(hv);
                } else {
                    heads = {0, 1, sh.Hv / 2, sh.Hv - 1};
                }
                std::vector<double> ref_st, ref_oh;
                for (int hv : heads) {
                    cpu_ref_head(hY, hA, hB, hDt, hNegA, hSin, sh.T, sh.Hk, sh.Hv, hv, ref_st, ref_oh);
                    sycl_bench::verify_array_into(
                        gotS.data() + static_cast<size_t>(hv) * kD * kD, ref_st.data(), kD * kD, kAtol, kRtol,
                        "state_out", vr);
                    for (int t = 0; t < sh.T && vr.bad_count < 16; ++t) {
                        if (sh.timed && (t % 32 != 0) && t != sh.T - 1) continue;
                        const float* go = gotO.data() + (static_cast<size_t>(t) * sh.Hv + hv) * kD;
                        sycl_bench::verify_array_into(go, ref_oh.data() + static_cast<size_t>(t) * kD, kD, kAtol, kRtol,
                                                      "out", vr);
                    }
                    if (vr.bad_count >= 16) break;
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",Hk=" + std::to_string(sh.Hk) +
                       ",Hv=" + std::to_string(sh.Hv) + ",Dk=128,Dv=128";
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_gdn_scan(
                        q, dY, dA, dB, dDt, dNegA, dSin, dSout, dOut, dScratch, scratch_bytes, sh.T, sh.Hk, sh.Hv);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Logical IO bytes: y + a + b + state_in + state_out + out
                const double bytes = static_cast<double>(szY + 2 * szAB + 2 * szS + szO) * sizeof(float);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dY, q);
            sycl::free(dA, q);
            sycl::free(dB, q);
            sycl::free(dDt, q);
            sycl::free(dNegA, q);
            sycl::free(dSin, q);
            sycl::free(dSout, q);
            sycl::free(dOut, q);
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

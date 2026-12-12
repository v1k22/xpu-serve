#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int T;
    int Hk;
    int Hv;
    int Dk;
    int Dv;
    float eps;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned correctness shapes + 5 diverse Qwen3.5/4 GDN decode/verify/prefill shapes.
constexpr Shape kShapes[] = {
    {1,   3,  6,   48,  48,  1e-6f, 0,  false, "edge_t1_nonpow2"},
    {5,   2,  8,   64,  96,  0.0f,  0,  false, "edge_t5_rect_nonorm"},
    {9,   5,  15,  32,  64,  1e-6f, 0,  false, "edge_t9_odd_hv"},
    {1,   64, 256, 128, 128, 1e-6f, 40, true,  "decode_t1_hv256_d128"},
    {4,   64, 256, 128, 128, 1e-6f, 30, true,  "verify_t4_hv256_d128"},
    {8,   64, 256, 128, 128, 1e-6f, 25, true,  "verify_t8_hv256_d128"},
    {64,  16, 64,  128, 128, 1e-6f, 20, true,  "prefill_t64_hv64_d128"},
    {128, 16, 64,  64,  64,  1e-6f, 25, true,  "prefill_t128_hv64_d64"},
};

constexpr double kAtol = 1e-3;
constexpr double kRtol = 1e-3;

void cpu_ref_head(
    const std::vector<float>& hq,
    const std::vector<float>& hk,
    const std::vector<float>& hv_buf,
    const std::vector<float>& hg,
    const std::vector<float>& hbeta,
    const std::vector<float>& hsin,
    int hv,
    const Shape& sh,
    std::vector<double>& ref_state,
    std::vector<double>& ref_out) {
    const int group = sh.Hv / sh.Hk;
    const int kh = hv / group;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(sh.Dk));

    ref_state.resize(static_cast<size_t>(sh.Dk) * sh.Dv);
    const size_t s_off = static_cast<size_t>(hv) * sh.Dk * sh.Dv;
    for (size_t i = 0; i < ref_state.size(); ++i) ref_state[i] = static_cast<double>(hsin[s_off + i]);

    ref_out.resize(static_cast<size_t>(sh.T) * sh.Dv);
    std::vector<double> qhat(sh.Dk), khat(sh.Dk), kv(sh.Dv);

    for (int t = 0; t < sh.T; ++t) {
        const size_t qk_off = (static_cast<size_t>(t) * sh.Hk + kh) * sh.Dk;
        const size_t v_off = (static_cast<size_t>(t) * sh.Hv + hv) * sh.Dv;
        double qn = q_scale, kn = 1.0;
        if (sh.eps > 0.0f) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < sh.Dk; ++d) {
                const double qv = hq[qk_off + d];
                const double kv0 = hk[qk_off + d];
                sq += qv * qv;
                sk += kv0 * kv0;
            }
            qn = q_scale / std::sqrt(sq + static_cast<double>(sh.eps));
            kn = 1.0 / std::sqrt(sk + static_cast<double>(sh.eps));
        }
        for (int d = 0; d < sh.Dk; ++d) {
            qhat[d] = static_cast<double>(hq[qk_off + d]) * qn;
            khat[d] = static_cast<double>(hk[qk_off + d]) * kn;
        }
        const double decay = std::exp(static_cast<double>(hg[static_cast<size_t>(t) * sh.Hv + hv]));
        const double b = static_cast<double>(hbeta[static_cast<size_t>(t) * sh.Hv + hv]);

        for (int j = 0; j < sh.Dv; ++j) {
            double s_dot = 0.0;
            for (int i = 0; i < sh.Dk; ++i) {
                ref_state[i * sh.Dv + j] *= decay;
                s_dot += ref_state[i * sh.Dv + j] * khat[i];
            }
            kv[j] = s_dot;
        }
        for (int j = 0; j < sh.Dv; ++j) {
            const double delta = b * (static_cast<double>(hv_buf[v_off + j]) - kv[j]);
            double o_dot = 0.0;
            for (int i = 0; i < sh.Dk; ++i) {
                ref_state[i * sh.Dv + j] += khat[i] * delta;
                o_dot += ref_state[i * sh.Dv + j] * qhat[i];
            }
            ref_out[static_cast<size_t>(t) * sh.Dv + j] = o_dot;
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
        for (const auto& sh : kShapes) {
            const size_t szQK = static_cast<size_t>(sh.T) * sh.Hk * sh.Dk;
            const size_t szVO = static_cast<size_t>(sh.T) * sh.Hv * sh.Dv;
            const size_t szG = static_cast<size_t>(sh.T) * sh.Hv;
            const size_t szS = static_cast<size_t>(sh.Hv) * sh.Dk * sh.Dv;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_qk(-1.0f, 1.0f);
            std::uniform_real_distribution<float> dist_g(-0.5f, -0.02f);
            std::uniform_real_distribution<float> dist_b(0.05f, 0.5f);
            std::uniform_real_distribution<float> dist_s(-0.25f, 0.25f);

            std::vector<float> hq(szQK), hk(szQK), hv_buf(szVO), hg(szG), hbeta(szG), hsin(szS);
            for (size_t i = 0; i < szQK; ++i) { hq[i] = dist_qk(rng); hk[i] = dist_qk(rng); }
            for (size_t i = 0; i < szVO; ++i) hv_buf[i] = dist_qk(rng);
            for (size_t i = 0; i < szG; ++i) { hg[i] = dist_g(rng); hbeta[i] = dist_b(rng); }
            for (size_t i = 0; i < szS; ++i) hsin[i] = dist_s(rng);

            float* dq = sycl::malloc_device<float>(szQK, q);
            float* dk = sycl::malloc_device<float>(szQK, q);
            float* dv = sycl::malloc_device<float>(szVO, q);
            float* dg = sycl::malloc_device<float>(szG, q);
            float* dbeta = sycl::malloc_device<float>(szG, q);
            float* dsin = sycl::malloc_device<float>(szS, q);
            float* dsout = sycl::malloc_device<float>(szS, q);
            float* dout = sycl::malloc_device<float>(szVO, q);

            q.memcpy(dq, hq.data(), szQK * sizeof(float));
            q.memcpy(dk, hk.data(), szQK * sizeof(float));
            q.memcpy(dv, hv_buf.data(), szVO * sizeof(float));
            q.memcpy(dg, hg.data(), szG * sizeof(float));
            q.memcpy(dbeta, hbeta.data(), szG * sizeof(float));
            q.memcpy(dsin, hsin.data(), szS * sizeof(float));
            q.memset(dsout, 0, szS * sizeof(float));
            q.memset(dout, 0, szVO * sizeof(float));
            q.wait();

            launch_gated_delta(q, dq, dk, dv, dg, dbeta, dsin, dsout, dout,
                               sh.T, sh.Hk, sh.Hv, sh.Dk, sh.Dv, sh.eps);
            q.wait();

            std::vector<float> got_sout(szS), got_out(szVO);
            q.memcpy(got_sout.data(), dsout, szS * sizeof(float));
            q.memcpy(got_out.data(), dout, szVO * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < szVO && vr.ok; ++i) {
                if (!std::isfinite(got_out[i])) { vr.ok = false; vr.bad_count++; vr.fail_msg = "Non-finite out"; }
            }
            for (size_t i = 0; i < szS && vr.ok; ++i) {
                if (!std::isfinite(got_sout[i])) { vr.ok = false; vr.bad_count++; vr.fail_msg = "Non-finite state_out"; }
            }

            if (vr.ok) {
                // Verify all heads for edge shapes, and 8 sampled heads (incl. first & last) for large perf shapes
                std::vector<int> check_heads;
                if (!sh.timed || sh.Hv <= 16) {
                    for (int h = 0; h < sh.Hv; ++h) check_heads.push_back(h);
                } else {
                    check_heads = {0, 1, sh.Hv / 4, sh.Hv / 2, (3 * sh.Hv) / 4, sh.Hv - 2, sh.Hv - 1};
                }
                std::vector<double> ref_s, ref_o;
                std::vector<float> got_h_o(static_cast<size_t>(sh.T) * sh.Dv);
                for (int hv : check_heads) {
                    cpu_ref_head(hq, hk, hv_buf, hg, hbeta, hsin, hv, sh, ref_s, ref_o);
                    for (int t = 0; t < sh.T; ++t) {
                        const size_t src = (static_cast<size_t>(t) * sh.Hv + hv) * sh.Dv;
                        for (int d = 0; d < sh.Dv; ++d) got_h_o[static_cast<size_t>(t) * sh.Dv + d] = got_out[src + d];
                    }
                    sycl_bench::verify_array_into(got_h_o.data(), ref_o.data(), ref_o.size(), kAtol, kRtol, "out", vr);
                    sycl_bench::verify_array_into(
                        got_sout.data() + static_cast<size_t>(hv) * sh.Dk * sh.Dv,
                        ref_s.data(), ref_s.size(), kAtol, kRtol, "state_out", vr);
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "T=" + std::to_string(sh.T) + ",Hk=" + std::to_string(sh.Hk) +
                       ",Hv=" + std::to_string(sh.Hv) + ",D=" + std::to_string(sh.Dk) + "x" + std::to_string(sh.Dv);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_gated_delta(q, dq, dk, dv, dg, dbeta, dsin, dsout, dout,
                                       sh.T, sh.Hk, sh.Hv, sh.Dk, sh.Dv, sh.eps);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: read state_in + write state_out + read q,k,v,g,beta + write out
                const double bytes = 4.0 * (2.0 * static_cast<double>(szS) +
                                            2.0 * static_cast<double>(szQK) +
                                            2.0 * static_cast<double>(szVO) +
                                            2.0 * static_cast<double>(szG));
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dq, q);
            sycl::free(dk, q);
            sycl::free(dv, q);
            sycl::free(dg, q);
            sycl::free(dbeta, q);
            sycl::free(dsin, q);
            sycl::free(dsout, q);
            sycl::free(dout, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

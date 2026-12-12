#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int n;
    int k;
    int r;
    int V;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {3,  5,  96,  512,   0,  false, "edge_n3_k5_r96"},
    {7,  9,  160, 1024,  0,  false, "edge_n7_k9_r160"},
    {5,  13, 320, 2048,  0,  false, "edge_n5_k13_r320"},
    {16, 16, 256, 16384, 40, true,  "dflash_n16_k16_r256"},
    {32, 16, 512, 32768, 30, true,  "dflash_n32_k16_r512"},
    {32, 32, 256, 32768, 30, true,  "dflash_n32_k32_r256"},
    {64, 16, 512, 65536, 20, true,  "dflash_n64_k16_r512"},
    {64, 32, 256, 65536, 20, true,  "dflash_n64_k32_r256"},
};

constexpr double kAtol = 3e-3;
constexpr double kRtol = 3e-3;

void cpu_ref(
    const std::vector<float>& unary,
    const std::vector<int32_t>& cand,
    const std::vector<int32_t>& anchor,
    const std::vector<float>& hidden,
    const std::vector<sycl::half>& pred,
    const std::vector<sycl::half>& succ,
    int n,
    int k,
    int r,
    std::vector<double>& out) {
    out.assign(static_cast<size_t>(n) * k * k, 0.0);
    for (int i = 0; i < n; ++i) {
        const float* hid = hidden.data() + static_cast<size_t>(i) * r;
        const float* un = unary.data() + static_cast<size_t>(i) * k;
        for (int j = 0; j < k; ++j) {
            const int32_t sid = (i == 0) ? anchor[j] : cand[static_cast<size_t>(i - 1) * k + j];
            const sycl::half* pr = pred.data() + static_cast<size_t>(sid) * r;
            for (int c = 0; c < k; ++c) {
                const int32_t cid = cand[static_cast<size_t>(i) * k + c];
                const sycl::half* sr = succ.data() + static_cast<size_t>(cid) * r;
                double acc = 0.0;
                for (int d = 0; d < r; ++d) {
                    acc += static_cast<double>(static_cast<float>(pr[d])) *
                           static_cast<double>(hid[d]) *
                           static_cast<double>(static_cast<float>(sr[d]));
                }
                out[(static_cast<size_t>(i) * k + j) * k + c] = static_cast<double>(un[c]) + acc;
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

        uint32_t seed_base = 20261222u;
        for (const auto& sh : kShapes) {
            const size_t sz_unary = static_cast<size_t>(sh.n) * sh.k;
            const size_t sz_cand = static_cast<size_t>(sh.n) * sh.k;
            const size_t sz_anchor = static_cast<size_t>(sh.k);
            const size_t sz_hidden = static_cast<size_t>(sh.n) * sh.r;
            const size_t sz_tbl = static_cast<size_t>(sh.V) * sh.r;
            const size_t sz_out = static_cast<size_t>(sh.n) * sh.k * sh.k;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::uniform_int_distribution<int32_t> idist(0, sh.V - 1);

            std::vector<float> h_unary(sz_unary), h_hidden(sz_hidden);
            std::vector<int32_t> h_cand(sz_cand), h_anchor(sz_anchor);
            std::vector<sycl::half> h_pred(sz_tbl), h_succ(sz_tbl);

            for (auto& v : h_unary) v = dist(rng);
            for (auto& v : h_hidden) v = dist(rng);
            for (auto& v : h_cand) v = idist(rng);
            for (auto& v : h_anchor) v = idist(rng);
            for (auto& v : h_pred) v = sycl::half(dist(rng));
            for (auto& v : h_succ) v = sycl::half(dist(rng));

            auto* d_unary = static_cast<float*>(sycl::aligned_alloc_device(64, sz_unary * sizeof(float), q));
            auto* d_cand = static_cast<int32_t*>(sycl::aligned_alloc_device(64, sz_cand * sizeof(int32_t), q));
            auto* d_anchor = static_cast<int32_t*>(sycl::aligned_alloc_device(64, sz_anchor * sizeof(int32_t), q));
            auto* d_hidden = static_cast<float*>(sycl::aligned_alloc_device(64, sz_hidden * sizeof(float), q));
            auto* d_pred = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_tbl * sizeof(sycl::half), q));
            auto* d_succ = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_tbl * sizeof(sycl::half), q));
            auto* d_out = static_cast<float*>(sycl::aligned_alloc_device(64, sz_out * sizeof(float), q));

            q.memcpy(d_unary, h_unary.data(), sz_unary * sizeof(float));
            q.memcpy(d_cand, h_cand.data(), sz_cand * sizeof(int32_t));
            q.memcpy(d_anchor, h_anchor.data(), sz_anchor * sizeof(int32_t));
            q.memcpy(d_hidden, h_hidden.data(), sz_hidden * sizeof(float));
            q.memcpy(d_pred, h_pred.data(), sz_tbl * sizeof(sycl::half));
            q.memcpy(d_succ, h_succ.data(), sz_tbl * sizeof(sycl::half));
            q.memset(d_out, 0, sz_out * sizeof(float));
            q.wait();

            launch_dflash_selector(
                q, d_unary, d_cand, d_anchor, d_hidden, d_pred, d_succ, d_out, sh.n, sh.k, sh.r, sh.V);
            q.wait();

            std::vector<float> got(sz_out);
            q.memcpy(got.data(), d_out, sz_out * sizeof(float)).wait();

            std::vector<double> ref;
            cpu_ref(h_unary, h_cand, h_anchor, h_hidden, h_pred, h_succ, sh.n, sh.k, sh.r, ref);
            sycl_bench::VerifyResult vr;
            sycl_bench::verify_array_into(got.data(), ref.data(), sz_out, kAtol, kRtol, "scores", vr);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "n=" + std::to_string(sh.n) + ",k=" + std::to_string(sh.k) +
                       ",r=" + std::to_string(sh.r) + ",V=" + std::to_string(sh.V);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_dflash_selector(
                        q, d_unary, d_cand, d_anchor, d_hidden, d_pred, d_succ, d_out, sh.n, sh.k, sh.r, sh.V);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Logical IO bytes: 2*n*k rows of FP16 codebook + hidden + unary + cand + anchor + scores
                const double bytes =
                    static_cast<double>(2 * sh.n * sh.k * sh.r) * sizeof(sycl::half) +
                    static_cast<double>(sz_hidden + sz_unary + sz_out) * sizeof(float) +
                    static_cast<double>(sz_cand + sz_anchor) * sizeof(int32_t);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(d_unary, q);
            sycl::free(d_cand, q);
            sycl::free(d_anchor, q);
            sycl::free(d_hidden, q);
            sycl::free(d_pred, q);
            sycl::free(d_succ, q);
            sycl::free(d_out, q);
            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int M;
    int N;
    int K;
    int G;
    bool affine;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {3,  48,    256,  32,  true,  0,  false, "edge_m3_n48_k256_g32"},
    {5,  80,    512,  64,  false, 0,  false, "edge_m5_n80_k512_g64_sym"},
    {7,  112,   768,  128, true,  0,  false, "edge_m7_n112_k768_g128"},
    {3,  2048,  2048, 128, true,  40, true,  "mtp3_qwen4_n2k_g128"},
    {4,  9216,  2560, 128, true,  30, true,  "mtp4_qwen35_n9k_g128"},
    {5,  17408, 5120, 128, false, 20, true,  "mtp5_qwen38_n17k_sym"},
    {8,  8192,  5120, 64,  true,  20, true,  "mtp8_qwen38_n8k_g64"},
    {16, 9216,  2560, 32,  true,  20, true,  "mtp16_qwen35_n9k_g32"},
};

constexpr double kAtol = 3e-2;
constexpr double kRtol = 5e-3;

void cpu_ref_sample(
    const std::vector<float>& x,
    const std::vector<uint8_t>& codes,
    const std::vector<sycl::half>& scales,
    const std::vector<sycl::half>& biases,
    bool affine,
    int M,
    int N,
    int K,
    int G,
    const std::vector<int>& check_cols,
    std::vector<double>& ref_vals) {
    const int groups = K / G;
    ref_vals.assign(static_cast<size_t>(M) * check_cols.size(), 0.0);
    for (int m = 0; m < M; ++m) {
        const float* xr = x.data() + static_cast<size_t>(m) * K;
        for (size_t ci = 0; ci < check_cols.size(); ++ci) {
            const int n = check_cols[ci];
            const uint8_t* cr = codes.data() + static_cast<size_t>(n) * (K / 2);
            const sycl::half* sr = scales.data() + static_cast<size_t>(n) * groups;
            const sycl::half* br = affine ? (biases.data() + static_cast<size_t>(n) * groups) : nullptr;
            double acc = 0.0;
            for (int g = 0; g < groups; ++g) {
                const double s = static_cast<double>(static_cast<float>(sr[g]));
                const double b = affine ? static_cast<double>(static_cast<float>(br[g])) : (-8.0 * s);
                const int k0 = g * G;
                for (int j = 0; j < G; j += 2) {
                    const uint8_t byte = cr[(k0 + j) >> 1];
                    const int q0 = byte & 0x0F;
                    const int q1 = byte >> 4;
                    acc += static_cast<double>(xr[k0 + j]) * (s * q0 + b) +
                           static_cast<double>(xr[k0 + j + 1]) * (s * q1 + b);
                }
            }
            ref_vals[static_cast<size_t>(m) * check_cols.size() + ci] = acc;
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

        uint32_t seed_base = 20261223u;
        for (const auto& sh : kShapes) {
            const int groups = sh.K / sh.G;
            const size_t sz_x = static_cast<size_t>(sh.M) * sh.K;
            const size_t sz_c = static_cast<size_t>(sh.N) * (sh.K / 2);
            const size_t sz_s = static_cast<size_t>(sh.N) * groups;
            const size_t sz_y = static_cast<size_t>(sh.M) * sh.N;
            const size_t scratch_bytes =
                ((static_cast<size_t>(sh.M) * sh.K * sizeof(sycl::half) + 63u) & ~size_t(63u)) +
                ((static_cast<size_t>(groups) * 32u * sizeof(float) + 63u) & ~size_t(63u)) + 4096u;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dx(-0.5f, 0.5f);
            std::uniform_real_distribution<float> ds(0.01f, 0.08f);
            std::uniform_real_distribution<float> db(-0.5f, 0.5f);
            std::uniform_int_distribution<int> dc(0, 255);

            std::vector<float> hx(sz_x);
            std::vector<uint8_t> hc(sz_c);
            std::vector<sycl::half> hs(sz_s), hb(sh.affine ? sz_s : 0);
            for (auto& v : hx) v = dx(rng);
            for (auto& v : hc) v = static_cast<uint8_t>(dc(rng));
            for (auto& v : hs) v = sycl::half(ds(rng));
            for (auto& v : hb) v = sycl::half(db(rng));

            auto* d_x = static_cast<float*>(sycl::aligned_alloc_device(64, sz_x * sizeof(float), q));
            auto* d_c = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, sz_c, q));
            auto* d_s = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_s * sizeof(sycl::half), q));
            sycl::half* d_b = sh.affine
                ? static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_s * sizeof(sycl::half), q))
                : nullptr;
            auto* d_y = static_cast<float*>(sycl::aligned_alloc_device(64, sz_y * sizeof(float), q));
            void* d_scratch = sycl::aligned_alloc_device(64, scratch_bytes, q);

            q.memcpy(d_x, hx.data(), sz_x * sizeof(float));
            q.memcpy(d_c, hc.data(), sz_c);
            q.memcpy(d_s, hs.data(), sz_s * sizeof(sycl::half));
            if (d_b) q.memcpy(d_b, hb.data(), sz_s * sizeof(sycl::half));
            q.memset(d_y, 0, sz_y * sizeof(float));
            q.wait();

            launch_xmx_gemv_verify(q, d_x, d_c, d_s, d_b, d_y, d_scratch, scratch_bytes, sh.M, sh.N, sh.K, sh.G);
            q.wait();

            std::vector<float> got(sz_y);
            q.memcpy(got.data(), d_y, sz_y * sizeof(float)).wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < sz_y; ++i) {
                if (!std::isfinite(got[i])) {
                    vr.ok = false;
                    vr.bad_count++;
                    if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite Y at idx=" + std::to_string(i);
                }
            }
            if (vr.ok) {
                std::vector<int> cols;
                if (!sh.timed) {
                    for (int n = 0; n < sh.N; ++n) cols.push_back(n);
                } else {
                    const int step = std::max(1, sh.N / 64);
                    for (int n = 0; n < sh.N; n += step) cols.push_back(n);
                    if (cols.back() != sh.N - 1) cols.push_back(sh.N - 1);
                }
                std::vector<double> ref_vals;
                cpu_ref_sample(hx, hc, hs, hb, sh.affine, sh.M, sh.N, sh.K, sh.G, cols, ref_vals);
                std::vector<float> got_sub(static_cast<size_t>(sh.M) * cols.size());
                for (int m = 0; m < sh.M; ++m) {
                    for (size_t ci = 0; ci < cols.size(); ++ci) {
                        got_sub[static_cast<size_t>(m) * cols.size() + ci] =
                            got[static_cast<size_t>(m) * sh.N + cols[ci]];
                    }
                }
                sycl_bench::verify_array_into(got_sub.data(), ref_vals.data(), got_sub.size(), kAtol, kRtol, "Y", vr);
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "M=" + std::to_string(sh.M) + ",N=" + std::to_string(sh.N) +
                       ",K=" + std::to_string(sh.K) + ",g=" + std::to_string(sh.G) +
                       (sh.affine ? ",aff" : ",sym");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_xmx_gemv_verify(
                        q, d_x, d_c, d_s, d_b, d_y, d_scratch, scratch_bytes, sh.M, sh.N, sh.K, sh.G);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double w_bytes = static_cast<double>(sz_c) +
                                       static_cast<double>(sz_s) * sizeof(sycl::half) * (sh.affine ? 2.0 : 1.0);
                const double io_bytes = w_bytes + static_cast<double>(sz_x + sz_y) * sizeof(float);
                rec.throughput = (io_bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(d_x, q);
            sycl::free(d_c, q);
            sycl::free(d_s, q);
            if (d_b) sycl::free(d_b, q);
            sycl::free(d_y, q);
            sycl::free(d_scratch, q);
            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

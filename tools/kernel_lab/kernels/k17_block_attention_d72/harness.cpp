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
    int num_blocks;
    int block_size;
    int H;
    int D;
    int iters;
    bool timed;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {1, 256, 16, 72, 0,  false, "edge_1cam_siglip"},
    {2, 64,  8,  72, 0,  false, "edge_small_block64"},
    {2, 128, 16, 72, 0,  false, "edge_block128_h16"},
    {2, 256, 16, 72, 60, true,  "pi05_siglip_2cam"},
    {3, 256, 16, 72, 50, true,  "pi05_siglip_3cam"},
    {4, 256, 16, 72, 40, true,  "pi05_siglip_4cam"},
    {6, 256, 16, 72, 30, true,  "pi05_siglip_6cam"},
    {8, 256, 16, 72, 25, true,  "pi05_siglip_8cam"},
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
    const int blk = t / sh.block_size;
    const int k0 = blk * sh.block_size;
    const sycl::half* qrow = Q.data() + (static_cast<size_t>(t) * sh.H + h) * sh.D;
    double max_s = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < sh.block_size; ++j) {
        const sycl::half* krow = K.data() + (static_cast<size_t>(k0 + j) * sh.H + h) * sh.D;
        double dot = 0.0;
        for (int d = 0; d < sh.D; ++d) {
            dot += static_cast<double>(static_cast<float>(qrow[d])) *
                   static_cast<double>(static_cast<float>(krow[d]));
        }
        const double s = dot * scale;
        scores[j] = s;
        if (s > max_s) max_s = s;
    }
    double sum = 0.0;
    for (int j = 0; j < sh.block_size; ++j) {
        const double p = std::exp(scores[j] - max_s);
        scores[j] = p;
        sum += p;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int d = 0; d < sh.D; ++d) out_row[d] = 0.0;
    for (int j = 0; j < sh.block_size; ++j) {
        const double w = scores[j] * inv;
        const sycl::half* vrow = V.data() + (static_cast<size_t>(k0 + j) * sh.H + h) * sh.D;
        for (int d = 0; d < sh.D; ++d) {
            out_row[d] += w * static_cast<double>(static_cast<float>(vrow[d]));
        }
    }
}

sycl_bench::VerifyResult verify_block_attn(
    const std::vector<sycl::half>& Q,
    const std::vector<sycl::half>& K,
    const std::vector<sycl::half>& V,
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

    const int T = sh.num_blocks * sh.block_size;
    std::vector<double> scores(sh.block_size);
    std::vector<double> ref(sh.D);

    std::vector<std::pair<int, int>> pairs;
    if (!sh.timed && T * sh.H <= 512) {
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < sh.H; ++h) pairs.emplace_back(t, h);
    } else {
        // Check first & last token of every block across head 0 and H-1, plus 64 random (t, h)
        for (int b = 0; b < sh.num_blocks; ++b) {
            pairs.emplace_back(b * sh.block_size, 0);
            pairs.emplace_back(b * sh.block_size + sh.block_size - 1, sh.H - 1);
        }
        std::mt19937 rng(seed + 1717u);
        std::uniform_int_distribution<int> dt(0, T - 1), dh(0, sh.H - 1);
        for (int i = 0; i < 64; ++i) pairs.emplace_back(dt(rng), dh(rng));
    }

    for (auto [t, h] : pairs) {
        cpu_ref_row(Q, K, V, t, h, sh, scale, scores, ref.data());
        const float* got = gotO.data() + (static_cast<size_t>(t) * sh.H + h) * sh.D;
        sycl_bench::verify_array_into(got, ref.data(), sh.D, kAtol, kRtol, "Out", vr);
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

        uint32_t seed_base = 20261217u;
        for (const auto& sh : kShapes) {
            const int T = sh.num_blocks * sh.block_size;
            const size_t sz = static_cast<size_t>(T) * sh.H * sh.D;
            const float scale = 1.0f / std::sqrt(static_cast<float>(sh.D));

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

            std::vector<sycl::half> hQ(sz), hK(sz), hV(sz);
            for (size_t i = 0; i < sz; ++i) hQ[i] = sycl::half(dist(rng));
            for (size_t i = 0; i < sz; ++i) hK[i] = sycl::half(dist(rng));
            for (size_t i = 0; i < sz; ++i) hV[i] = sycl::half(dist(rng));

            auto* dQ = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz * sizeof(sycl::half), q));
            auto* dK = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz * sizeof(sycl::half), q));
            auto* dV = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz * sizeof(sycl::half), q));
            auto* dO = static_cast<float*>(sycl::aligned_alloc_device(64, sz * sizeof(float), q));

            q.memcpy(dQ, hQ.data(), sz * sizeof(sycl::half));
            q.memcpy(dK, hK.data(), sz * sizeof(sycl::half));
            q.memcpy(dV, hV.data(), sz * sizeof(sycl::half));
            q.memset(dO, 0, sz * sizeof(float));
            q.wait();

            launch_block_attention_d72(q, dQ, dK, dV, dO, sh.num_blocks, sh.block_size, sh.H, sh.D, scale);
            q.wait();

            std::vector<float> gotO(sz);
            q.memcpy(gotO.data(), dO, sz * sizeof(float)).wait();

            const auto vr = verify_block_attn(hQ, hK, hV, gotO, sh, static_cast<double>(scale), seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "B=" + std::to_string(sh.num_blocks) + ",blk=" + std::to_string(sh.block_size) +
                       ",H=" + std::to_string(sh.H) + ",D=" + std::to_string(sh.D);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_block_attention_d72(q, dQ, dK, dV, dO, sh.num_blocks, sh.block_size, sh.H, sh.D, scale);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // 4 * D FLOPs per (query, key) pair inside each block
                const double flops = 4.0 * static_cast<double>(sh.num_blocks) * static_cast<double>(sh.H) *
                                     static_cast<double>(sh.block_size) * static_cast<double>(sh.block_size) *
                                     static_cast<double>(sh.D);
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

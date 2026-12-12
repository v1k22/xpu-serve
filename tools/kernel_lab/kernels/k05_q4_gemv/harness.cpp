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
    int group;
    bool symmetric;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned correctness shapes + 5 GDDR6-bound LLM decode / spec-verify shapes (31-84 MB > 18 MB L2).
constexpr Shape kShapes[] = {
    {1, 137,   384,  32,  true,  0,  false, "edge_m1_sym_oddn"},
    {3, 257,   640,  64,  false, 0,  false, "edge_m3_aff_g64"},
    {7, 513,   1152, 128, true,  0,  false, "edge_m7_sym_g128"},
    {1, 14336, 4096, 128, false, 60, true,  "decode_m1_mlp_g128"},
    {1, 12288, 5120, 64,  true,  60, true,  "decode_m1_sym_g64"},
    {1, 32768, 4096, 32,  false, 30, true,  "decode_m1_lmhead_g32"},
    {4, 14336, 4096, 128, false, 50, true,  "verify_m4_mlp_g128"},
    {8, 12288, 5120, 64,  true,  40, true,  "verify_m8_sym_g64"},
};

constexpr double kAtol = 2e-2;
constexpr double kRtol = 1e-3;

double cpu_dot_q4(
    const std::vector<float>& x,
    const std::vector<uint8_t>& codes,
    const std::vector<sycl::half>& scales,
    const std::vector<sycl::half>* biases,
    int m,
    int n,
    int K,
    int group) {
    const int groups = K / group;
    const size_t x_off = static_cast<size_t>(m) * K;
    const size_t c_off = static_cast<size_t>(n) * (K / 2);
    const size_t g_off = static_cast<size_t>(n) * groups;
    double acc = 0.0;
    for (int g = 0; g < groups; ++g) {
        const double sc = static_cast<double>(static_cast<float>(scales[g_off + g]));
        const double bi = biases ? static_cast<double>(static_cast<float>((*biases)[g_off + g])) : (-8.0 * sc);
        const int k0 = g * group;
        for (int j = 0; j < group; j += 2) {
            const uint8_t byte = codes[c_off + (k0 + j) / 2];
            const int q0 = byte & 0x0F;
            const int q1 = (byte >> 4) & 0x0F;
            acc += static_cast<double>(x[x_off + k0 + j]) * (sc * q0 + bi);
            acc += static_cast<double>(x[x_off + k0 + j + 1]) * (sc * q1 + bi);
        }
    }
    return acc;
}

sycl_bench::VerifyResult verify_gemv(
    const std::vector<float>& hx,
    const std::vector<uint8_t>& hcodes,
    const std::vector<sycl::half>& hscales,
    const std::vector<sycl::half>* hbiases,
    const std::vector<float>& gotY,
    const Shape& sh,
    uint32_t seed) {
    sycl_bench::VerifyResult vr;
    const size_t total = static_cast<size_t>(sh.M) * sh.N;
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(gotY[i])) {
            vr.ok = false;
            vr.bad_count++;
            if (vr.fail_msg.empty()) vr.fail_msg = "Non-finite output at idx=" + std::to_string(i);
        }
    }
    if (!vr.ok) return vr;

    const double work = static_cast<double>(sh.M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
    if (work <= 1.0e7) {
        std::vector<double> ref(total);
        for (int m = 0; m < sh.M; ++m) {
            for (int n = 0; n < sh.N; ++n) {
                ref[static_cast<size_t>(m) * sh.N + n] =
                    cpu_dot_q4(hx, hcodes, hscales, hbiases, m, n, sh.K, sh.group);
            }
        }
        sycl_bench::verify_array_into(gotY.data(), ref.data(), total, kAtol, kRtol, "y", vr);
        return vr;
    }

    // For large perf shapes: verify boundary rows/cols + 512 deterministic pseudo-random (m, n) entries in FP64
    std::vector<std::pair<int, int>> coords;
    coords.reserve(600);
    for (int m = 0; m < sh.M; ++m) {
        coords.push_back({m, 0});
        coords.push_back({m, 1});
        coords.push_back({m, sh.N - 2});
        coords.push_back({m, sh.N - 1});
    }
    std::mt19937 rng(seed ^ 0xA5A55A5Au);
    std::uniform_int_distribution<int> dm(0, sh.M - 1);
    std::uniform_int_distribution<int> dn(0, sh.N - 1);
    for (int i = 0; i < 512; ++i) coords.push_back({dm(rng), dn(rng)});

    std::vector<float> sub_got(coords.size());
    std::vector<double> sub_ref(coords.size());
    for (size_t i = 0; i < coords.size(); ++i) {
        const int m = coords[i].first;
        const int n = coords[i].second;
        sub_got[i] = gotY[static_cast<size_t>(m) * sh.N + n];
        sub_ref[i] = cpu_dot_q4(hx, hcodes, hscales, hbiases, m, n, sh.K, sh.group);
    }
    sycl_bench::verify_array_into(sub_got.data(), sub_ref.data(), coords.size(), kAtol, kRtol, "y", vr);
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
        for (const auto& sh : kShapes) {
            const int groups = sh.K / sh.group;
            const size_t szX = static_cast<size_t>(sh.M) * sh.K;
            const size_t szC = static_cast<size_t>(sh.N) * (sh.K / 2);
            const size_t szG = static_cast<size_t>(sh.N) * groups;
            const size_t szY = static_cast<size_t>(sh.M) * sh.N;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
            std::uniform_real_distribution<float> dist_sc(0.01f, 0.08f);
            std::uniform_real_distribution<float> dist_bi(-0.4f, -0.05f);

            std::vector<float> hx(szX);
            for (size_t i = 0; i < szX; ++i) hx[i] = dist_x(rng);

            std::vector<uint8_t> hcodes(szC);
            for (size_t i = 0; i < szC; i += 4) {
                const uint32_t r = rng();
                for (int b = 0; b < 4 && (i + b) < szC; ++b) {
                    hcodes[i + b] = static_cast<uint8_t>((r >> (8 * b)) & 0xFFu);
                }
            }

            std::vector<sycl::half> hscales(szG);
            for (size_t i = 0; i < szG; ++i) hscales[i] = sycl::half(dist_sc(rng));

            std::vector<sycl::half> hbiases;
            if (!sh.symmetric) {
                hbiases.resize(szG);
                for (size_t i = 0; i < szG; ++i) hbiases[i] = sycl::half(dist_bi(rng));
            }

            float* dx = sycl::malloc_device<float>(szX, q);
            uint8_t* dcodes = sycl::malloc_device<uint8_t>(szC, q);
            sycl::half* dscales = sycl::malloc_device<sycl::half>(szG, q);
            sycl::half* dbiases = sh.symmetric ? nullptr : sycl::malloc_device<sycl::half>(szG, q);
            float* dy = sycl::malloc_device<float>(szY, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memcpy(dcodes, hcodes.data(), szC * sizeof(uint8_t));
            q.memcpy(dscales, hscales.data(), szG * sizeof(sycl::half));
            if (dbiases) q.memcpy(dbiases, hbiases.data(), szG * sizeof(sycl::half));
            q.memset(dy, 0, szY * sizeof(float));
            q.wait();

            launch_q4_gemv(q, dx, dcodes, dscales, dbiases, dy, sh.M, sh.N, sh.K, sh.group);
            q.wait();

            std::vector<float> gotY(szY);
            q.memcpy(gotY.data(), dy, szY * sizeof(float));
            q.wait();

            const auto vr = verify_gemv(hx, hcodes, hscales, sh.symmetric ? nullptr : &hbiases, gotY, sh, seed_base);
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "M=" + std::to_string(sh.M) + ",N=" + std::to_string(sh.N) +
                       ",K=" + std::to_string(sh.K) + ",g" + std::to_string(sh.group) +
                       (sh.symmetric ? ",sym" : ",aff");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 10, sh.iters, [&]() {
                    launch_q4_gemv(q, dx, dcodes, dscales, dbiases, dy, sh.M, sh.N, sh.K, sh.group);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: codes + scales + optional biases + x + y
                const double bytes = static_cast<double>(szC) +
                                     static_cast<double>(szG) * sizeof(sycl::half) * (sh.symmetric ? 1.0 : 2.0) +
                                     static_cast<double>(szX + szY) * sizeof(float);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dcodes, q);
            sycl::free(dscales, q);
            if (dbiases) sycl::free(dbiases, q);
            sycl::free(dy, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

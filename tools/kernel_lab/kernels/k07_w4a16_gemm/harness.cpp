#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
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

// 3 hidden odd/unaligned edge shapes + 5 diverse LLM prefill W4A16 shapes.
constexpr Shape kShapes[] = {
    {17,   37,    96,   32,  true,  0,  false, "edge_odd_sym_g32"},
    {33,   129,   192,  64,  false, 0,  false, "edge_odd_aff_g64"},
    {65,   77,    256,  128, true,  0,  false, "edge_odd_sym_g128"},
    {64,   4096,  4096, 128, false, 20, true,  "prefill_m64_g128"},
    {128,  4096,  4096, 64,  true,  18, true,  "prefill_m128_sym_g64"},
    {512,  4096,  4096, 128, false, 12, true,  "prefill_m512_g128"},
    {1024, 4096,  4096, 128, false, 10, true,  "prefill_m1024_g128"},
    {512,  11008, 4096, 64,  true,  8,  true,  "mlp_m512_n11008_sym"},
};

constexpr double kAtol = 5e-2;
constexpr double kRtol = 1e-2;

double cpu_dot_w4a16(
    const std::vector<sycl::half>& x,
    const std::vector<uint8_t>& codes,
    const std::vector<sycl::half>& scales,
    const std::vector<sycl::half>* biases,
    int m, int n, int K, int group) {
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
            acc += static_cast<double>(static_cast<float>(x[x_off + k0 + j])) * (sc * (byte & 0x0F) + bi);
            acc += static_cast<double>(static_cast<float>(x[x_off + k0 + j + 1])) * (sc * ((byte >> 4) & 0x0F) + bi);
        }
    }
    return acc;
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
            const int groups = sh.K / sh.group;
            const size_t szX = static_cast<size_t>(sh.M) * sh.K;
            const size_t szC = static_cast<size_t>(sh.N) * (sh.K / 2);
            const size_t szG = static_cast<size_t>(sh.N) * groups;
            const size_t szY = static_cast<size_t>(sh.M) * sh.N;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
            std::uniform_real_distribution<float> dist_sc(0.01f, 0.06f);
            std::uniform_real_distribution<float> dist_bi(-0.3f, -0.05f);

            std::vector<sycl::half> hx(szX);
            for (size_t i = 0; i < szX; ++i) hx[i] = sycl::half(dist_x(rng));
            std::vector<uint8_t> hcodes(szC);
            for (size_t i = 0; i < szC; i += 4) {
                const uint32_t r = rng();
                for (int b = 0; b < 4 && (i + b) < szC; ++b) hcodes[i + b] = static_cast<uint8_t>((r >> (8 * b)) & 0xFFu);
            }
            std::vector<sycl::half> hscales(szG), hbiases;
            for (size_t i = 0; i < szG; ++i) hscales[i] = sycl::half(dist_sc(rng));
            if (!sh.symmetric) {
                hbiases.resize(szG);
                for (size_t i = 0; i < szG; ++i) hbiases[i] = sycl::half(dist_bi(rng));
            }

            sycl::half* dx = sycl::malloc_device<sycl::half>(szX, q);
            uint8_t* dcodes = sycl::malloc_device<uint8_t>(szC, q);
            sycl::half* dscales = sycl::malloc_device<sycl::half>(szG, q);
            sycl::half* dbiases = sh.symmetric ? nullptr : sycl::malloc_device<sycl::half>(szG, q);
            float* dy = sycl::malloc_device<float>(szY, q);

            q.memcpy(dx, hx.data(), szX * sizeof(sycl::half));
            q.memcpy(dcodes, hcodes.data(), szC);
            q.memcpy(dscales, hscales.data(), szG * sizeof(sycl::half));
            if (dbiases) q.memcpy(dbiases, hbiases.data(), szG * sizeof(sycl::half));
            q.memset(dy, 0, szY * sizeof(float));
            q.wait();

            launch_w4a16_gemm(q, dx, dcodes, dscales, dbiases, dy, sh.M, sh.N, sh.K, sh.group);
            q.wait();

            std::vector<float> gotY(szY);
            q.memcpy(gotY.data(), dy, szY * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < szY && vr.ok; ++i) {
                if (!std::isfinite(gotY[i])) { vr.ok = false; vr.bad_count++; vr.fail_msg = "Non-finite y"; }
            }
            if (vr.ok) {
                const auto* bi_p = sh.symmetric ? nullptr : &hbiases;
                const double work = static_cast<double>(sh.M) * sh.N * sh.K;
                if (work <= 1.0e7) {
                    std::vector<double> ref(szY);
                    for (int m = 0; m < sh.M; ++m)
                        for (int n = 0; n < sh.N; ++n)
                            ref[static_cast<size_t>(m) * sh.N + n] =
                                cpu_dot_w4a16(hx, hcodes, hscales, bi_p, m, n, sh.K, sh.group);
                    sycl_bench::verify_array_into(gotY.data(), ref.data(), szY, kAtol, kRtol, "y", vr);
                } else {
                    std::vector<std::pair<int, int>> coords;
                    coords.reserve(560);
                    coords.push_back({0, 0}); coords.push_back({0, sh.N - 1});
                    coords.push_back({sh.M - 1, 0}); coords.push_back({sh.M - 1, sh.N - 1});
                    std::uniform_int_distribution<int> dm(0, sh.M - 1), dn(0, sh.N - 1);
                    for (int i = 0; i < 512; ++i) coords.push_back({dm(rng), dn(rng)});
                    std::vector<float> sg(coords.size());
                    std::vector<double> sr(coords.size());
                    for (size_t i = 0; i < coords.size(); ++i) {
                        sg[i] = gotY[static_cast<size_t>(coords[i].first) * sh.N + coords[i].second];
                        sr[i] = cpu_dot_w4a16(hx, hcodes, hscales, bi_p, coords[i].first, coords[i].second, sh.K, sh.group);
                    }
                    sycl_bench::verify_array_into(sg.data(), sr.data(), coords.size(), kAtol, kRtol, "y", vr);
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K) +
                       ",g" + std::to_string(sh.group) + (sh.symmetric ? ",sym" : ",aff");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_w4a16_gemm(q, dx, dcodes, dscales, dbiases, dy, sh.M, sh.N, sh.K, sh.group);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double flops = 2.0 * static_cast<double>(sh.M) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
                rec.throughput = (flops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dx, q);
            sycl::free(dcodes, q);
            sycl::free(dscales, q);
            if (dbiases) sycl::free(dbiases, q);
            sycl::free(dy, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tflops", "TFLOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

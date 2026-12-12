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

// 3 hidden odd/unaligned edge shapes + 5 GDDR6-bound fused gate+up MLP shapes (36-67 MB total weights > 18 MB L2).
constexpr Shape kShapes[] = {
    {1, 137,   384,  32,  true,  0,  false, "edge_m1_sym_oddn"},
    {3, 257,   640,  64,  false, 0,  false, "edge_m3_aff_g64"},
    {7, 513,   1152, 128, true,  0,  false, "edge_m7_sym_g128"},
    {1, 11008, 4096, 128, false, 50, true,  "decode_m1_11k_g128"},
    {1, 14336, 4096, 64,  true,  40, true,  "decode_m1_14k_sym_g64"},
    {1, 12288, 5120, 128, false, 40, true,  "decode_m1_12k_k5120"},
    {4, 11008, 4096, 128, false, 40, true,  "verify_m4_11k_g128"},
    {8, 12288, 5120, 64,  true,  30, true,  "verify_m8_12k_sym_g64"},
};

constexpr double kAtol = 2e-2;
constexpr double kRtol = 2e-3;

double cpu_dot_q4(
    const std::vector<float>& x,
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
            acc += static_cast<double>(x[x_off + k0 + j]) * (sc * (byte & 0x0F) + bi);
            acc += static_cast<double>(x[x_off + k0 + j + 1]) * (sc * ((byte >> 4) & 0x0F) + bi);
        }
    }
    return acc;
}

double cpu_swiglu_entry(
    const std::vector<float>& hx,
    const std::vector<uint8_t>& gc, const std::vector<sycl::half>& gs, const std::vector<sycl::half>* gb,
    const std::vector<uint8_t>& uc, const std::vector<sycl::half>& us, const std::vector<sycl::half>* ub,
    int m, int n, int K, int group) {
    const double g = cpu_dot_q4(hx, gc, gs, gb, m, n, K, group);
    const double u = cpu_dot_q4(hx, uc, us, ub, m, n, K, group);
    const double silu = g / (1.0 + std::exp(-g));
    return silu * u;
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

        uint32_t seed_base = 20261216u;
        for (const auto& sh : kShapes) {
            const int groups = sh.K / sh.group;
            const size_t szX = static_cast<size_t>(sh.M) * sh.K;
            const size_t szC = static_cast<size_t>(sh.N) * (sh.K / 2);
            const size_t szG = static_cast<size_t>(sh.N) * groups;
            const size_t szY = static_cast<size_t>(sh.M) * sh.N;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist_x(-0.35f, 0.35f);
            std::uniform_real_distribution<float> dist_sc(0.01f, 0.06f);
            std::uniform_real_distribution<float> dist_bi(-0.3f, -0.05f);

            std::vector<float> hx(szX);
            for (size_t i = 0; i < szX; ++i) hx[i] = dist_x(rng);

            auto fill_bytes = [&](std::vector<uint8_t>& buf) {
                buf.resize(szC);
                for (size_t i = 0; i < szC; i += 4) {
                    const uint32_t r = rng();
                    for (int b = 0; b < 4 && (i + b) < szC; ++b) buf[i + b] = static_cast<uint8_t>((r >> (8 * b)) & 0xFFu);
                }
            };
            std::vector<uint8_t> hgc, huc;
            fill_bytes(hgc);
            fill_bytes(huc);

            std::vector<sycl::half> hgs(szG), hus(szG), hgb, hub;
            for (size_t i = 0; i < szG; ++i) { hgs[i] = sycl::half(dist_sc(rng)); hus[i] = sycl::half(dist_sc(rng)); }
            if (!sh.symmetric) {
                hgb.resize(szG); hub.resize(szG);
                for (size_t i = 0; i < szG; ++i) { hgb[i] = sycl::half(dist_bi(rng)); hub[i] = sycl::half(dist_bi(rng)); }
            }

            float* dx = sycl::malloc_device<float>(szX, q);
            uint8_t* dgc = sycl::malloc_device<uint8_t>(szC, q);
            sycl::half* dgs = sycl::malloc_device<sycl::half>(szG, q);
            sycl::half* dgb = sh.symmetric ? nullptr : sycl::malloc_device<sycl::half>(szG, q);
            uint8_t* duc = sycl::malloc_device<uint8_t>(szC, q);
            sycl::half* dus = sycl::malloc_device<sycl::half>(szG, q);
            sycl::half* dub = sh.symmetric ? nullptr : sycl::malloc_device<sycl::half>(szG, q);
            float* dy = sycl::malloc_device<float>(szY, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memcpy(dgc, hgc.data(), szC);
            q.memcpy(dgs, hgs.data(), szG * sizeof(sycl::half));
            if (dgb) q.memcpy(dgb, hgb.data(), szG * sizeof(sycl::half));
            q.memcpy(duc, huc.data(), szC);
            q.memcpy(dus, hus.data(), szG * sizeof(sycl::half));
            if (dub) q.memcpy(dub, hub.data(), szG * sizeof(sycl::half));
            q.memset(dy, 0, szY * sizeof(float));
            q.wait();

            launch_q4_swiglu_gemv(q, dx, dgc, dgs, dgb, duc, dus, dub, dy, sh.M, sh.N, sh.K, sh.group);
            q.wait();

            std::vector<float> gotY(szY);
            q.memcpy(gotY.data(), dy, szY * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            for (size_t i = 0; i < szY && vr.ok; ++i) {
                if (!std::isfinite(gotY[i])) { vr.ok = false; vr.bad_count++; vr.fail_msg = "Non-finite y"; }
            }
            if (vr.ok) {
                const auto* gb_p = sh.symmetric ? nullptr : &hgb;
                const auto* ub_p = sh.symmetric ? nullptr : &hub;
                const double work = static_cast<double>(sh.M) * sh.N * sh.K;
                if (work <= 1.0e7) {
                    std::vector<double> ref(szY);
                    for (int m = 0; m < sh.M; ++m)
                        for (int n = 0; n < sh.N; ++n)
                            ref[static_cast<size_t>(m) * sh.N + n] =
                                cpu_swiglu_entry(hx, hgc, hgs, gb_p, huc, hus, ub_p, m, n, sh.K, sh.group);
                    sycl_bench::verify_array_into(gotY.data(), ref.data(), szY, kAtol, kRtol, "y", vr);
                } else {
                    std::vector<std::pair<int, int>> coords;
                    coords.reserve(560);
                    for (int m = 0; m < sh.M; ++m) {
                        coords.push_back({m, 0}); coords.push_back({m, sh.N - 1});
                    }
                    std::uniform_int_distribution<int> dm(0, sh.M - 1), dn(0, sh.N - 1);
                    for (int i = 0; i < 512; ++i) coords.push_back({dm(rng), dn(rng)});
                    std::vector<float> sg(coords.size());
                    std::vector<double> sr(coords.size());
                    for (size_t i = 0; i < coords.size(); ++i) {
                        sg[i] = gotY[static_cast<size_t>(coords[i].first) * sh.N + coords[i].second];
                        sr[i] = cpu_swiglu_entry(hx, hgc, hgs, gb_p, huc, hus, ub_p, coords[i].first, coords[i].second, sh.K, sh.group);
                    }
                    sycl_bench::verify_array_into(sg.data(), sr.data(), coords.size(), kAtol, kRtol, "y", vr);
                }
            }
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
                const auto ts = sycl_bench::time_median_us(q, 8, sh.iters, [&]() {
                    launch_q4_swiglu_gemv(q, dx, dgc, dgs, dgb, duc, dus, dub, dy, sh.M, sh.N, sh.K, sh.group);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: 2*(codes + scales + optional biases) + x + y
                const double bytes = 2.0 * (static_cast<double>(szC) +
                                            static_cast<double>(szG) * sizeof(sycl::half) * (sh.symmetric ? 1.0 : 2.0)) +
                                     static_cast<double>(szX + szY) * sizeof(float);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dgc, q); sycl::free(dgs, q); if (dgb) sycl::free(dgb, q);
            sycl::free(duc, q); sycl::free(dus, q); if (dub) sycl::free(dub, q);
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

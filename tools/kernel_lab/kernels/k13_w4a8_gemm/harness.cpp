#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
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
    int group_size;
    bool affine;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden edge shapes + 5 prefill W4A8 GEMM shapes (compute-bound INT8 XMX on B60).
constexpr Shape kShapes[] = {
    {19,   72,    128,  64,  true,  0,  false, "edge_small_affine_g64"},
    {37,   96,    256,  128, false, 0,  false, "edge_odd_m_sym_g128"},
    {1,    128,   256,  64,  true,  0,  false, "edge_m1_g64"},
    {256,  4096,  4096, 128, true,  30, true,  "prefill_m256_n4k_g128"},
    {512,  4096,  4096, 64,  false, 25, true,  "prefill_m512_n4k_sym_g64"},
    {1024, 4096,  4096, 128, true,  20, true,  "prefill_m1024_n4k_g128"},
    {512,  11008, 4096, 128, false, 15, true,  "prefill_m512_n11k_sym_g128"},
    {1024, 8192,  4096, 64,  true,  12, true,  "prefill_m1024_n8k_g64"},
};

constexpr double kAtol = 2e-2;
constexpr double kRtol = 1e-2;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

void cpu_ref_w4a8_row(
    const float* x_row,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    int N,
    int K,
    int group_size,
    bool affine,
    std::vector<double>& out_row) {
    const int groups = K / group_size;
    const size_t row_bytes = static_cast<size_t>(K) / 2;

    std::vector<int8_t> xq(K);
    std::vector<double> x_sc(groups), x_sm(groups);
    for (int g = 0; g < groups; ++g) {
        double amax = 0.0;
        double sum = 0.0;
        for (int j = 0; j < group_size; ++j) {
            const double v = static_cast<double>(x_row[g * group_size + j]);
            amax = std::max(amax, std::abs(v));
            sum += v;
        }
        const double sc = amax / 127.0;
        const double inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
        x_sc[g] = sc;
        x_sm[g] = sum;
        for (int j = 0; j < group_size; ++j) {
            const int qi = std::clamp(static_cast<int>(std::rint(static_cast<double>(x_row[g * group_size + j]) * inv)), -127, 127);
            xq[g * group_size + j] = static_cast<int8_t>(qi);
        }
    }

    out_row.resize(N);
    for (int n = 0; n < N; ++n) {
        const uint8_t* cptr = codes + static_cast<size_t>(n) * row_bytes;
        const sycl::half* sptr = scales + static_cast<size_t>(n) * groups;
        const sycl::half* bptr = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;
        double acc = 0.0;
        for (int g = 0; g < groups; ++g) {
            const double ws = static_cast<double>(static_cast<float>(sptr[g]));
            const double wb_c = affine ? (static_cast<double>(static_cast<float>(bptr[g])) + 8.0 * ws) : 0.0;
            int32_t dot = 0;
            const int k0 = g * group_size;
            for (int j = 0; j < group_size; j += 2) {
                const uint8_t byte = cptr[(k0 + j) >> 1];
                const int32_t q0 = static_cast<int32_t>(byte & 0x0Fu) - 8;
                const int32_t q1 = static_cast<int32_t>((byte >> 4) & 0x0Fu) - 8;
                dot += static_cast<int32_t>(xq[k0 + j]) * q0 + static_cast<int32_t>(xq[k0 + j + 1]) * q1;
            }
            acc += (static_cast<double>(dot) * x_sc[g]) * ws + x_sm[g] * wb_c;
        }
        out_row[n] = acc;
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

        uint32_t seed_base = 20261213u;
        for (const auto& sh : kShapes) {
            const int groups = sh.K / sh.group_size;
            const int m_pad = ((sh.M + 31) / 32) * 32;
            const size_t szX = static_cast<size_t>(sh.M) * sh.K;
            const size_t szCodes = static_cast<size_t>(sh.N) * (sh.K / 2);
            const size_t szScales = static_cast<size_t>(sh.N) * groups;
            const size_t szY = static_cast<size_t>(sh.M) * sh.N;

            // Generous 64B-aligned scratch for quantized X, transposed scales & sums
            const size_t scratch_bytes =
                align64(static_cast<size_t>(m_pad) * sh.K) +
                4 * align64(static_cast<size_t>(groups) * m_pad * sizeof(float)) +
                (1u << 20);

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> d_x(-0.8f, 0.8f);
            std::uniform_real_distribution<float> d_s(0.01f, 0.04f);
            std::uniform_real_distribution<float> d_b(-0.2f, 0.2f);
            std::uniform_int_distribution<uint32_t> d_byte(0, 255);

            std::vector<float> hx(szX);
            for (auto& v : hx) v = d_x(rng);
            std::vector<uint8_t> hcodes(szCodes);
            for (auto& b : hcodes) b = static_cast<uint8_t>(d_byte(rng));
            std::vector<sycl::half> hscales(szScales), hbiases;
            for (auto& sc : hscales) sc = static_cast<sycl::half>(d_s(rng));
            if (sh.affine) {
                hbiases.resize(szScales);
                for (auto& bi : hbiases) bi = static_cast<sycl::half>(d_b(rng));
            }

            float* dx = sycl::aligned_alloc_device<float>(64, szX, q);
            uint8_t* dcodes = sycl::aligned_alloc_device<uint8_t>(64, szCodes, q);
            sycl::half* dscales = sycl::aligned_alloc_device<sycl::half>(64, szScales, q);
            sycl::half* dbiases = sh.affine ? sycl::aligned_alloc_device<sycl::half>(64, szScales, q) : nullptr;
            float* dy = sycl::aligned_alloc_device<float>(64, szY, q);
            void* dscratch = sycl::aligned_alloc_device(64, scratch_bytes, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memcpy(dcodes, hcodes.data(), szCodes);
            q.memcpy(dscales, hscales.data(), szScales * sizeof(sycl::half));
            if (sh.affine) q.memcpy(dbiases, hbiases.data(), szScales * sizeof(sycl::half));
            q.memset(dy, 0, szY * sizeof(float));
            q.wait();

            launch_w4a8_gemm(q, dx, dcodes, dscales, dbiases, dy, dscratch, scratch_bytes,
                             sh.M, sh.N, sh.K, sh.group_size);
            q.wait();

            std::vector<float> got(szY);
            q.memcpy(got.data(), dy, szY * sizeof(float));
            q.wait();

            sycl_bench::VerifyResult vr;
            std::vector<int> check_rows;
            if (!sh.timed) {
                for (int r = 0; r < sh.M; ++r) check_rows.push_back(r);
            } else {
                check_rows = {0, 1, 7, sh.M / 3, sh.M / 2, sh.M - 2, sh.M - 1};
                std::uniform_int_distribution<int> dr(0, sh.M - 1);
                for (int i = 0; i < 12; ++i) check_rows.push_back(dr(rng));
            }

            std::vector<double> ref_row;
            for (int r : check_rows) {
                cpu_ref_w4a8_row(hx.data() + static_cast<size_t>(r) * sh.K,
                                 hcodes.data(), hscales.data(), sh.affine ? hbiases.data() : nullptr,
                                 sh.N, sh.K, sh.group_size, sh.affine, ref_row);
                sycl_bench::verify_array_into(got.data() + static_cast<size_t>(r) * sh.N,
                                              ref_row.data(), sh.N, kAtol, kRtol, "y", vr);
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.M) + "x" + std::to_string(sh.N) + "x" + std::to_string(sh.K) +
                       ",g=" + std::to_string(sh.group_size) + (sh.affine ? ",aff" : ",sym");
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 5, sh.iters, [&]() {
                    launch_w4a8_gemm(q, dx, dcodes, dscales, dbiases, dy, dscratch, scratch_bytes,
                                     sh.M, sh.N, sh.K, sh.group_size);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                const double ops = 2.0 * static_cast<double>(sh.M) * sh.N * sh.K;
                rec.throughput = (ops / (ts.median_us * 1e-6)) / 1e12;
            }

            sycl::free(dx, q);
            sycl::free(dcodes, q);
            sycl::free(dscales, q);
            if (dbiases) sycl::free(dbiases, q);
            sycl::free(dy, q);
            sycl::free(dscratch, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "tops", "TOPS", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

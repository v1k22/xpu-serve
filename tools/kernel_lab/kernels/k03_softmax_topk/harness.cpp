#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int rows;
    int width;
    int k;
    bool inject_ties;
    int iters;
    bool timed;
    const char* tag;
};

// 3 hidden odd/unaligned + tie-break edge shapes + 5 diverse GDDR6-bound MoE router & LLM vocab head shapes.
constexpr Shape kShapes[] = {
    {7,    73,     5,  true,  0,  false, "edge_odd_ties"},
    {13,   513,    9,  true,  0,  false, "edge_router_odd_k9"},
    {3,    4099,   33, false, 0,  false, "edge_vocab_odd_k33"},
    {8192, 256,    8,  false, 60, true,  "moe_r8192_e256_k8"},
    {4096, 512,    16, false, 60, true,  "moe_r4096_e512_k16"},
    {256,  32768,  32, false, 40, true,  "vocab_r256_w32k_k32"},
    {128,  128256, 50, false, 25, true,  "vocab_r128_w128k_k50"},
    {64,   152064, 64, false, 30, true,  "vocab_r64_w152k_k64"},
};

constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-4;

void cpu_ref_row(
    const float* row_logits,
    int width,
    int k,
    std::vector<double>& ref_vals,
    std::vector<int32_t>& ref_idx) {
    double m = static_cast<double>(row_logits[0]);
    for (int c = 1; c < width; ++c) m = std::max(m, static_cast<double>(row_logits[c]));
    double sum_e = 0.0;
    for (int c = 0; c < width; ++c) sum_e += std::exp(static_cast<double>(row_logits[c]) - m);

    std::vector<int32_t> ord(width);
    std::iota(ord.begin(), ord.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        if (row_logits[a] != row_logits[b]) return row_logits[a] > row_logits[b];
        return a < b;
    };
    std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), cmp);

    ref_vals.resize(k);
    ref_idx.resize(k);
    for (int i = 0; i < k; ++i) {
        const int32_t c = ord[i];
        ref_idx[i] = c;
        ref_vals[i] = std::exp(static_cast<double>(row_logits[c]) - m) / sum_e;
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
            const size_t szX = static_cast<size_t>(sh.rows) * sh.width;
            const size_t szOut = static_cast<size_t>(sh.rows) * sh.k;

            std::mt19937 rng(seed_base++);
            std::uniform_real_distribution<float> dist(-6.0f, 6.0f);

            std::vector<float> hx(szX);
            for (size_t i = 0; i < szX; ++i) hx[i] = dist(rng);
            if (sh.inject_ties) {
                // Inject deliberate exact ties at the top of each row to verify lower-index tie-breaking
                for (int r = 0; r < sh.rows; ++r) {
                    const size_t base = static_cast<size_t>(r) * sh.width;
                    hx[base + 2] = 7.5f;
                    hx[base + sh.width / 2] = 7.5f;
                    hx[base + sh.width - 1] = 7.5f;
                }
            }

            float* dx = sycl::malloc_device<float>(szX, q);
            float* dvals = sycl::malloc_device<float>(szOut, q);
            int32_t* didx = sycl::malloc_device<int32_t>(szOut, q);

            q.memcpy(dx, hx.data(), szX * sizeof(float));
            q.memset(dvals, 0, szOut * sizeof(float));
            q.memset(didx, 0, szOut * sizeof(int32_t));
            q.wait();

            launch_softmax_topk(q, dx, dvals, didx, sh.rows, sh.width, sh.k);
            q.wait();

            std::vector<float> got_vals(szOut);
            std::vector<int32_t> got_idx(szOut);
            q.memcpy(got_vals.data(), dvals, szOut * sizeof(float));
            q.memcpy(got_idx.data(), didx, szOut * sizeof(int32_t));
            q.wait();

            sycl_bench::VerifyResult vr;
            std::vector<int> check_rows;
            if (!sh.timed || sh.rows <= 64) {
                for (int r = 0; r < sh.rows; ++r) check_rows.push_back(r);
            } else {
                check_rows = {0, 1, 2, sh.rows / 3, sh.rows / 2, sh.rows - 2, sh.rows - 1};
                std::uniform_int_distribution<int> dr(0, sh.rows - 1);
                for (int i = 0; i < 32; ++i) check_rows.push_back(dr(rng));
            }

            std::vector<double> ref_v;
            std::vector<int32_t> ref_i;
            for (int r : check_rows) {
                cpu_ref_row(hx.data() + static_cast<size_t>(r) * sh.width, sh.width, sh.k, ref_v, ref_i);
                const size_t off = static_cast<size_t>(r) * sh.k;
                sycl_bench::verify_array_into(got_vals.data() + off, ref_v.data(), sh.k, kAtol, kRtol, "values", vr);
                for (int j = 0; j < sh.k; ++j) {
                    if (got_idx[off + j] != ref_i[j]) {
                        vr.ok = false;
                        vr.bad_count++;
                        if (vr.fail_msg.empty()) {
                            vr.fail_msg = "Index mismatch at row=" + std::to_string(r) + " pos=" + std::to_string(j) +
                                          " (got=" + std::to_string(got_idx[off + j]) +
                                          ", ref=" + std::to_string(ref_i[j]) + ")";
                        }
                    }
                }
            }
            if (!vr.ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = std::to_string(sh.rows) + "x" + std::to_string(sh.width) + ",k=" + std::to_string(sh.k);
            rec.timed = sh.timed;
            rec.ok = vr.ok;
            rec.max_abs = vr.max_abs;
            rec.max_rel = vr.max_rel;
            rec.bad_count = vr.bad_count;
            rec.fail_msg = vr.fail_msg;

            if (vr.ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 10, sh.iters, [&]() {
                    launch_softmax_topk(q, dx, dvals, didx, sh.rows, sh.width, sh.k);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Effective bytes: read logits + write values + write indices
                const double bytes = 4.0 * static_cast<double>(szX) + 8.0 * static_cast<double>(szOut);
                rec.throughput = (bytes / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(dx, q);
            sycl::free(dvals, q);
            sycl::free(didx, q);

            records.push_back(std::move(rec));
        }

        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

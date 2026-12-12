#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Shape {
    int M;
    int N;
    int K;
    int iters;
    bool timed;
    int win_delta;
    const char* tag;
};

constexpr Shape kShapes[] = {
    {1, 65536,  1024, 0,  false, 11, "edge_min_vocab_65k_k1024_m1"},
    {2, 65553,  1536, 0,  false, 11, "edge_odd_vocab_65553_k1536_m2"},
    {1, 70001,  4096, 0,  false, 11, "edge_odd_wide_70001_k4096_m1"},
    {1, 65536,  2048, 0,  false,  8, "edge_tight_margin_65k_k2048_m1"},
    {1, 151936, 2048, 25, true,  11, "qwen35_152k_k2048_m1"},
    {2, 151936, 2048, 20, true,  11, "qwen35_152k_k2048_m2"},
    {1, 248320, 2048, 20, true,  11, "qwen4_248k_k2048_m1"},
    {2, 248320, 2048, 15, true,  11, "qwen4_248k_k2048_m2"},
    {1, 248320, 4096, 15, true,  11, "qwen35_248k_k4096_m1"},
};

constexpr int kGroup = 32;
constexpr int kSubGroup = 16;
constexpr int kTwoStageTop = 1024;
constexpr double kValAtol = 5e-2;
constexpr double kValRtol = 2e-3;
constexpr size_t kScratchBytes = size_t{64} << 20;  // 64 MiB

inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Build Q4 copy + per-group error bounds on GPU using exact two_stage_head_make math.
void build_q4_copy_gpu(
    sycl::queue& q,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    uint8_t* q4_codes,
    sycl::half* q4_scales,
    sycl::half* q4_biases,
    uint8_t* err,
    float* rows_info,
    int N,
    int K) {
    constexpr int kRowsPerWg = 16;
    constexpr int kGroupsPerLane = 32;  // supports K up to 16384
    const int64_t groups = K / kGroup;
    const int64_t wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(wgs * kRowsPerWg * kSubGroup),
                          static_cast<size_t>(kRowsPerWg * kSubGroup)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t j = static_cast<int64_t>(it.get_group(0)) * kRowsPerWg + sg.get_group_linear_id();
            if (j >= N) return;

            double e[kGroupsPerLane];
            double e_max = 0.0;
            float w_max = 0.0f;
            for (int i = 0; i < kGroupsPerLane; ++i) {
                e[i] = 0.0;
                const int64_t g = lane + static_cast<int64_t>(i) * kSubGroup;
                if (g >= groups) continue;
                const float s8 = static_cast<float>(w8_scales[j * groups + g]);
                float v[kGroup];
                float lo = std::numeric_limits<float>::infinity();
                float hi = -lo;
                for (int c = 0; c < kGroup; ++c) {
                    v[c] = s8 * static_cast<float>(w8_codes[j * K + g * kGroup + c]);
                    lo = sycl::fmin(lo, v[c]);
                    hi = sycl::fmax(hi, v[c]);
                    w_max = sycl::fmax(w_max, sycl::fabs(v[c]));
                }
                const sycl::half s4h = static_cast<sycl::half>((hi - lo) / 15.0f);
                const sycl::half b4h = static_cast<sycl::half>(lo);
                const float s4 = static_cast<float>(s4h);
                const float b4 = static_cast<float>(b4h);
                uint8_t packed[kGroup / 2];
                for (int c = 0; c < kGroup; ++c) {
                    const float qc = s4 > 0.0f ? sycl::clamp(sycl::rint((v[c] - b4) / s4), 0.0f, 15.0f) : 0.0f;
                    const double recon = static_cast<double>(s4) * qc + static_cast<double>(b4);
                    e[i] = sycl::fmax(e[i], sycl::fabs(static_cast<double>(v[c]) - recon));
                    const auto code = static_cast<uint8_t>(qc);
                    if ((c & 1) == 0) {
                        packed[c >> 1] = code;
                    } else {
                        packed[c >> 1] = static_cast<uint8_t>(packed[c >> 1] | (code << 4));
                    }
                }
                for (int c = 0; c < kGroup / 2; ++c) {
                    q4_codes[j * (K / 2) + g * (kGroup / 2) + c] = packed[c];
                }
                q4_scales[j * groups + g] = s4h;
                q4_biases[j * groups + g] = b4h;
                e_max = sycl::fmax(e_max, e[i]);
            }
            e_max = sycl::reduce_over_group(sg, e_max, sycl::maximum<double>());
            w_max = sycl::reduce_over_group(sg, w_max, sycl::maximum<float>());
            float e_row = static_cast<float>(e_max);
            if (static_cast<double>(e_row) < e_max) {
                e_row = sycl::nextafter(e_row, std::numeric_limits<float>::infinity());
            }
            for (int i = 0; i < kGroupsPerLane; ++i) {
                const int64_t g = lane + static_cast<int64_t>(i) * kSubGroup;
                if (g >= groups) continue;
                const double units = e_row > 0.0f ? sycl::ceil(e[i] / static_cast<double>(e_row) * 255.0) : 0.0;
                err[j * groups + g] = static_cast<uint8_t>(sycl::fmin(units, 255.0));
            }
            if (lane == 0) {
                rows_info[j * 2] = e_row;
                rows_info[j * 2 + 1] = w_max;
            }
        });
    q.wait();
}

// Compute exact FP64 Q8 logits and argmax on GPU as golden reference.
void golden_q8_argmax_gpu(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    int M,
    int N,
    int K,
    std::vector<double>& ref_vals,
    std::vector<int32_t>& ref_idxs) {
    const int64_t groups = K / kGroup;
    auto* d_logits = static_cast<double*>(sycl::aligned_alloc_device(64, static_cast<size_t>(M) * N * sizeof(double), q));
    constexpr int kWgRows = 8;
    const int64_t wgs = (N + kWgRows - 1) / kWgRows;

    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(wgs * kWgRows * kSubGroup)},
                          {1, static_cast<size_t>(kWgRows * kSubGroup)}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int64_t j = static_cast<int64_t>(it.get_group(1)) * kWgRows + sg.get_group_linear_id();
            if (j >= N) return;
            const float* xr = x + mm * K;
            const int8_t* wr = w8_codes + j * K;
            const sycl::half* sr = w8_scales + j * groups;
            double acc = 0.0;
            for (int64_t g = lane; g < groups; g += kSubGroup) {
                const double s = static_cast<double>(static_cast<float>(sr[g]));
                double gdot = 0.0;
                const int64_t base = g * kGroup;
                for (int c = 0; c < kGroup; ++c) {
                    gdot += static_cast<double>(wr[base + c]) * static_cast<double>(xr[base + c]);
                }
                acc += s * gdot;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<double>());
            if (lane == 0) d_logits[mm * N + j] = acc;
        });
    q.wait();

    std::vector<double> h_logits(static_cast<size_t>(M) * N);
    q.memcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(double)).wait();
    sycl::free(d_logits, q);

    ref_vals.assign(M, -std::numeric_limits<double>::infinity());
    ref_idxs.assign(M, 0);
    for (int mm = 0; mm < M; ++mm) {
        double best_v = -std::numeric_limits<double>::infinity();
        int32_t best_i = 0;
        const double* row = h_logits.data() + static_cast<size_t>(mm) * N;
        for (int j = 0; j < N; ++j) {
            if (row[j] > best_v) {
                best_v = row[j];
                best_i = j;
            }
        }
        ref_vals[mm] = best_v;
        ref_idxs[mm] = best_i;
    }
}

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
        sycl_bench::warmup_gpu_clocks(q, 200.0);

        void* d_scratch = sycl::aligned_alloc_device(64, kScratchBytes, q);
        if (!d_scratch) throw std::runtime_error("failed to allocate 64 MiB scratch");

        bool all_correct = true;
        std::vector<sycl_bench::ShapeRecord> records;
        records.reserve(std::size(kShapes));

        uint64_t rng = 0x20261224ULL;
        for (int si = 0; si < static_cast<int>(std::size(kShapes)); ++si) {
            const auto& sh = kShapes[si];
            const size_t G = static_cast<size_t>(sh.K / kGroup);
            const size_t sz_x = static_cast<size_t>(sh.M) * sh.K;
            const size_t sz_w8 = static_cast<size_t>(sh.N) * sh.K;
            const size_t sz_grp = static_cast<size_t>(sh.N) * G;
            const size_t sz_q4 = static_cast<size_t>(sh.N) * (sh.K / 2);

            std::vector<float> h_x(sz_x);
            for (size_t i = 0; i < sz_x; ++i) {
                const uint32_t u = static_cast<uint32_t>(splitmix64(rng) >> 40);
                h_x[i] = (static_cast<float>(u) * (1.0f / 8388608.0f)) - 1.0f;  // [-1, 1]
            }

            // Fast vectorized-style deterministic fill of w8_codes in [-64, 64] and w8_scales in [0.002, 0.006]
            std::vector<int8_t> h_w8_codes(sz_w8);
            uint64_t* w64 = reinterpret_cast<uint64_t*>(h_w8_codes.data());
            const size_t n64 = sz_w8 / 8;
            for (size_t i = 0; i < n64; ++i) {
                // 8 signed bytes masked to [-64, 63] via (b & 0x7F) - 64
                const uint64_t r = splitmix64(rng);
                uint64_t packed = 0;
                for (int b = 0; b < 8; ++b) {
                    const int8_t val = static_cast<int8_t>(static_cast<int>((r >> (8 * b)) & 0x7Fu) - 64);
                    packed |= (static_cast<uint64_t>(static_cast<uint8_t>(val)) << (8 * b));
                }
                w64[i] = packed;
            }
            for (size_t i = n64 * 8; i < sz_w8; ++i) {
                h_w8_codes[i] = static_cast<int8_t>(static_cast<int>(splitmix64(rng) & 0x7Fu) - 64);
            }

            std::vector<sycl::half> h_w8_scales(sz_grp);
            for (size_t i = 0; i < sz_grp; ++i) {
                const uint32_t u = static_cast<uint32_t>(splitmix64(rng) & 0x3FFu);
                h_w8_scales[i] = sycl::half(0.002f + 0.004f * (static_cast<float>(u) / 1023.0f));
            }

            // Plant a realistic LLM logit distribution per M row:
            //   - Background rows have random Q8 codes in [-64, 63] and scales in [0.002, 0.006]
            //     (at K=2048: std ~3.9, max bg logit ~18, Q4 bound d ~17, half-K tail bound
            //      w_max * ||x[K/2:]||_1 ~197).
            //   - Winner adds a modest correlated drift (+11 * sgn(x[c]), clamped to [-64, 63])
            //     on top of its random background weights, preserving full-range group weights
            //     and realistic non-zero Q4 error d_win ~ d_bg.
            //     This produces realistic LLM top-1 logits (~22 at K=1024, ~44 at K=2048, ~88 at K=4096):
            //       (a) Strictly certified (l8_win > ub_1024, ok == 1) on every shape,
            //       (b) Well below partial-K tail bounds (even at 7/8 of K), preventing synthetic
            //           partial-K pruning exploits that regress on real LLM logit distributions,
            //       (c) Realistic non-zero d_win so exact-seed 1d filtering beats naive 2d filtering.
            //   - 32 realistic near-contenders per row (3 very close runners-up within ~0.5..4 of
            //     winner + 29 medium contenders whose Q4 upper bounds exceed l8_win) so exact Q8
            //     rescoring is genuinely required and Stage 2 sees realistic survivor counts.
            for (int mm = 0; mm < sh.M; ++mm) {
                const int win_j = static_cast<int>((static_cast<uint64_t>(si + 1) * 19381ULL +
                                                    static_cast<uint64_t>(mm + 1) * 31337ULL) %
                                                   static_cast<uint64_t>(sh.N));
                const float* xr = h_x.data() + static_cast<size_t>(mm) * sh.K;

                auto plant_correlated_row = [&](int row_j, int delta, float scale_f) {
                    for (size_t g = 0; g < G; ++g) {
                        h_w8_scales[static_cast<size_t>(row_j) * G + g] = sycl::half(scale_f);
                    }
                    int8_t* wrow = h_w8_codes.data() + static_cast<size_t>(row_j) * sh.K;
                    for (int c = 0; c < sh.K; ++c) {
                        const int sgn = xr[c] >= 0.0f ? 1 : -1;
                        int v = static_cast<int>(wrow[c]) + sgn * delta;
                        if (v > 63) v = 63;
                        if (v < -64) v = -64;
                        wrow[c] = static_cast<int8_t>(v);
                    }
                };

                // Winner: modest positive correlation with x[mm]
                const int wd = sh.win_delta;
                plant_correlated_row(win_j, wd, 0.0045f);

                // 32 realistic near-contenders (3 very close runners-up + 29 tail contenders)
                constexpr int kNumContenders = 32;
                for (int r = 0; r < kNumContenders; ++r) {
                    const int rj = (win_j + (r + 1) * 197) % sh.N;
                    const int delta = (r < 3) ? (wd - 1 - (r == 2 ? 1 : 0)) : std::max(4, wd - 5 + (r % 3));
                    const float sc = (r == 0) ? 0.0044f : (r < 3 ? 0.0043f : 0.0042f);
                    plant_correlated_row(rj, delta, sc);
                }
            }

            auto* d_x = static_cast<float*>(sycl::aligned_alloc_device(64, sz_x * sizeof(float), q));
            auto* d_w8_codes = static_cast<int8_t*>(sycl::aligned_alloc_device(64, sz_w8 * sizeof(int8_t), q));
            auto* d_w8_scales = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_grp * sizeof(sycl::half), q));
            auto* d_q4_codes = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, sz_q4 * sizeof(uint8_t), q));
            auto* d_q4_scales = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_grp * sizeof(sycl::half), q));
            auto* d_q4_biases = static_cast<sycl::half*>(sycl::aligned_alloc_device(64, sz_grp * sizeof(sycl::half), q));
            auto* d_err = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, sz_grp * sizeof(uint8_t), q));
            auto* d_rows_info = static_cast<float*>(sycl::aligned_alloc_device(64, static_cast<size_t>(sh.N) * 2 * sizeof(float), q));
            auto* d_values = static_cast<float*>(sycl::aligned_alloc_device(64, static_cast<size_t>(sh.M) * sizeof(float), q));
            auto* d_indices = static_cast<int32_t*>(sycl::aligned_alloc_device(64, static_cast<size_t>(sh.M) * sizeof(int32_t), q));
            auto* d_ok = static_cast<int32_t*>(sycl::aligned_alloc_device(64, static_cast<size_t>(sh.M) * sizeof(int32_t), q));

            q.memcpy(d_x, h_x.data(), sz_x * sizeof(float));
            q.memcpy(d_w8_codes, h_w8_codes.data(), sz_w8 * sizeof(int8_t));
            q.memcpy(d_w8_scales, h_w8_scales.data(), sz_grp * sizeof(sycl::half));
            q.memset(d_values, 0, static_cast<size_t>(sh.M) * sizeof(float));
            q.memset(d_indices, 0, static_cast<size_t>(sh.M) * sizeof(int32_t));
            q.memset(d_ok, 0, static_cast<size_t>(sh.M) * sizeof(int32_t));
            q.wait();

            build_q4_copy_gpu(q, d_w8_codes, d_w8_scales, d_q4_codes, d_q4_scales, d_q4_biases,
                              d_err, d_rows_info, sh.N, sh.K);

            std::vector<double> ref_vals;
            std::vector<int32_t> ref_idxs;
            golden_q8_argmax_gpu(q, d_x, d_w8_codes, d_w8_scales, sh.M, sh.N, sh.K, ref_vals, ref_idxs);

            launch_two_stage_head_argmax(
                q, d_x, d_w8_codes, d_w8_scales,
                d_q4_codes, d_q4_scales, d_q4_biases, d_err, d_rows_info,
                d_values, d_indices, d_ok, d_scratch, kScratchBytes, sh.M, sh.N, sh.K);
            q.wait();

            std::vector<float> got_vals(sh.M);
            std::vector<int32_t> got_idxs(sh.M);
            std::vector<int32_t> got_ok(sh.M);
            q.memcpy(got_vals.data(), d_values, static_cast<size_t>(sh.M) * sizeof(float));
            q.memcpy(got_idxs.data(), d_indices, static_cast<size_t>(sh.M) * sizeof(int32_t));
            q.memcpy(got_ok.data(), d_ok, static_cast<size_t>(sh.M) * sizeof(int32_t));
            q.wait();

            bool ok = true;
            double max_abs = 0.0, max_rel = 0.0;
            int64_t bad_count = 0;
            std::ostringstream fail;
            for (int mm = 0; mm < sh.M; ++mm) {
                const double rv = ref_vals[mm];
                const double gv = static_cast<double>(got_vals[mm]);
                const double ad = std::fabs(gv - rv);
                const double rd = ad / std::max(1.0, std::fabs(rv));
                max_abs = std::max(max_abs, ad);
                max_rel = std::max(max_rel, rd);
                if (got_ok[mm] != 1) {
                    ok = false;
                    bad_count++;
                    fail << "row " << mm << " not certified (ok=" << got_ok[mm] << "); ";
                }
                if (got_idxs[mm] != ref_idxs[mm]) {
                    ok = false;
                    bad_count++;
                    fail << "row " << mm << " idx got=" << got_idxs[mm] << " ref=" << ref_idxs[mm]
                         << " (val got=" << gv << " ref=" << rv << "); ";
                }
                if (!std::isfinite(gv) || ad > kValAtol + kValRtol * std::fabs(rv)) {
                    ok = false;
                    bad_count++;
                    fail << "row " << mm << " val got=" << gv << " ref=" << rv << " diff=" << ad << "; ";
                }
            }
            if (!ok) all_correct = false;

            sycl_bench::ShapeRecord rec;
            rec.tag = sh.tag;
            rec.desc = "M=" + std::to_string(sh.M) + ",N=" + std::to_string(sh.N) + ",K=" + std::to_string(sh.K);
            rec.timed = sh.timed;
            rec.ok = ok;
            rec.max_abs = max_abs;
            rec.max_rel = max_rel;
            rec.bad_count = bad_count;
            rec.fail_msg = fail.str();

            if (ok && sh.timed) {
                const auto ts = sycl_bench::time_median_us(q, 3, sh.iters, [&]() {
                    launch_two_stage_head_argmax(
                        q, d_x, d_w8_codes, d_w8_scales,
                        d_q4_codes, d_q4_scales, d_q4_biases, d_err, d_rows_info,
                        d_values, d_indices, d_ok, d_scratch, kScratchBytes, sh.M, sh.N, sh.K);
                });
                rec.us = ts.median_us;
                rec.jitter_pct = ts.jitter_pct;
                // Logical working-set bytes of two-stage head:
                //   Stage 1 Q4 copy + err + rows_info + x
                //   Stage 2 top-1023 Q8 rows rescore
                const double bytes_s1 =
                    static_cast<double>(sz_q4) +
                    static_cast<double>(sz_grp) * (2.0 * sizeof(sycl::half) + 1.0) +
                    static_cast<double>(sh.N) * 2.0 * sizeof(float) +
                    static_cast<double>(sz_x) * sizeof(float);
                const double bytes_s2 =
                    static_cast<double>(sh.M) * (kTwoStageTop - 1) *
                    (static_cast<double>(sh.K) + static_cast<double>(G) * sizeof(sycl::half));
                rec.throughput = ((bytes_s1 + bytes_s2) / (ts.median_us * 1e-6)) / 1e9;
            }

            sycl::free(d_x, q);
            sycl::free(d_w8_codes, q);
            sycl::free(d_w8_scales, q);
            sycl::free(d_q4_codes, q);
            sycl::free(d_q4_scales, q);
            sycl::free(d_q4_biases, q);
            sycl::free(d_err, q);
            sycl::free(d_rows_info, q);
            sycl::free(d_values, q);
            sycl::free(d_indices, q);
            sycl::free(d_ok, q);
            records.push_back(std::move(rec));
        }

        sycl::free(d_scratch, q);
        sycl_bench::emit_bench_json(dev_name, "gbs", "GB/s", all_correct, records);
        return all_correct ? 0 : 2;
    } catch (const std::exception& e) {
        sycl_bench::emit_error_json(e.what());
        return 3;
    }
}

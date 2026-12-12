#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

// Tuned standalone SYCL 2020 baseline (no Xe2-private intrinsics):
// Each 16-lane sub-group owns 1 query row (16 floats/lane across D=256) with split-K
// across key blocks of 32 and vectorized 128-bit FP16 loads, followed by a split-K combine.
void launch_mqa_attention_d256(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K1,
    const sycl::half* V1,
    int N1,
    const sycl::half* K2,
    const sycl::half* V2,
    int N2,
    const float* key_bias,
    float* Out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    float scale) {
    constexpr int kSg = 16;
    constexpr int kSgsPerWg = 8;
    constexpr int kD = 256;
    constexpr int kPerLane = kD / kSg;  // 16
    constexpr float kLog2e = 1.4426950408889634f;

    const int rows = T * Hq;
    const int N = N1 + N2;
    const float qk2 = scale * kLog2e;

    int splits = 1;
    if (rows <= 512 && N >= 256) {
        splits = std::clamp(2048 / std::max(rows, 1), 1, 16);
        const int max_by_scratch = static_cast<int>(scratch_floats / (static_cast<size_t>(rows) * (kD + 2)));
        splits = std::min(splits, std::max(1, max_by_scratch));
        splits = std::min(splits, std::max(1, N / 64));
    }

    const int keys_per_split = (N + splits - 1) / splits;
    const int wg_rows = (rows + kSgsPerWg - 1) / kSgsPerWg;
    const size_t total_wgs = static_cast<size_t>(wg_rows) * static_cast<size_t>(splits);

    q.parallel_for(
        sycl::nd_range<1>(total_wgs * (kSgsPerWg * kSg), kSgsPerWg * kSg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int wg = static_cast<int>(it.get_group_linear_id());
            const int sp = wg % splits;
            const int rb = wg / splits;
            const int r = rb * kSgsPerWg + static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            if (r >= rows) return;

            const int j_begin = sp * keys_per_split;
            const int j_end = sycl::min(N, j_begin + keys_per_split);

            using H8 = sycl::vec<sycl::half, 8>;
            const sycl::half* qrow = Q + static_cast<size_t>(r) * kD + lane * kPerLane;
            const H8 qh0 = *reinterpret_cast<const H8*>(qrow);
            const H8 qh1 = *reinterpret_cast<const H8*>(qrow + 8);
            float qv[kPerLane];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = static_cast<float>(qh0[i]);
                qv[i + 8] = static_cast<float>(qh1[i]);
            }

            float acc[kPerLane];
            #pragma unroll
            for (int i = 0; i < kPerLane; ++i) acc[i] = 0.0f;
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;

            for (int j = j_begin; j < j_end; ++j) {
                const sycl::half* kbase = (j < N1)
                    ? (K1 + static_cast<size_t>(j) * kD + lane * kPerLane)
                    : (K2 + static_cast<size_t>(j - N1) * kD + lane * kPerLane);
                const sycl::half* vbase = (j < N1)
                    ? (V1 + static_cast<size_t>(j) * kD + lane * kPerLane)
                    : (V2 + static_cast<size_t>(j - N1) * kD + lane * kPerLane);
                const H8 kh0 = *reinterpret_cast<const H8*>(kbase);
                const H8 kh1 = *reinterpret_cast<const H8*>(kbase + 8);
                float pdot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pdot = sycl::fma(qv[i], static_cast<float>(kh0[i]), pdot);
                    pdot = sycl::fma(qv[i + 8], static_cast<float>(kh1[i]), pdot);
                }
                const float dot = sycl::reduce_over_group(sg, pdot, sycl::plus<float>{});
                const float sc = dot * qk2 + (key_bias ? key_bias[j] * kLog2e : 0.0f);
                const float nm = sycl::fmax(m, sc);
                const float alpha = (l == 0.0f) ? 0.0f : sycl::native::exp2(m - nm);
                const float p = sycl::native::exp2(sc - nm);
                const H8 vh0 = *reinterpret_cast<const H8*>(vbase);
                const H8 vh1 = *reinterpret_cast<const H8*>(vbase + 8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = sycl::fma(p, static_cast<float>(vh0[i]), acc[i] * alpha);
                    acc[i + 8] = sycl::fma(p, static_cast<float>(vh1[i]), acc[i + 8] * alpha);
                }
                l = l * alpha + p;
                m = nm;
            }

            if (splits == 1) {
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* orow = Out + static_cast<size_t>(r) * kD + lane * kPerLane;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) orow[i] = acc[i] * inv_l;
            } else {
                float* prow = scratch + (static_cast<size_t>(r) * splits + sp) * (kD + 2);
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) prow[lane * kPerLane + i] = acc[i];
                if (lane == 0) {
                    prow[kD] = m;
                    prow[kD + 1] = l;
                }
            }
        });

    if (splits > 1) {
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * kSg, kSg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                const int r = static_cast<int>(it.get_group_linear_id());
                const int lane = static_cast<int>(it.get_local_linear_id());
                const float* base = scratch + static_cast<size_t>(r) * splits * (kD + 2);
                float m = -std::numeric_limits<float>::infinity();
                for (int sp = 0; sp < splits; ++sp) {
                    const float lm = base[sp * (kD + 2) + kD];
                    const float ll = base[sp * (kD + 2) + kD + 1];
                    if (ll > 0.0f) m = sycl::fmax(m, lm);
                }
                float acc[kPerLane];
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) acc[i] = 0.0f;
                float l = 0.0f;
                for (int sp = 0; sp < splits; ++sp) {
                    const float* prow = base + sp * (kD + 2);
                    const float ll = prow[kD + 1];
                    if (ll <= 0.0f) continue;
                    const float w = sycl::native::exp2(prow[kD] - m);
                    l += ll * w;
                    #pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        acc[i] = sycl::fma(w, prow[lane * kPerLane + i], acc[i]);
                    }
                }
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* orow = Out + static_cast<size_t>(r) * kD + lane * kPerLane;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) orow[i] = acc[i] * inv_l;
            });
    }
}

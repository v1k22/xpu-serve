#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

// Tuned standalone SYCL 2020 split-K flash-decoding baseline at D=256 (no Xe2-private intrinsics):
// One 16-lane sub-group per (query row, split) with 128-bit vectorized loads + split-K combine.
void launch_paged_attention_d256(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    int Hkv,
    int N,
    float scale,
    bool kv_i8) {
    constexpr int kSg = 16;
    constexpr int kD = 256;
    constexpr int kPerLane = kD / kSg;  // 16
    constexpr int kSlot = kD + 2;
    constexpr float kLog2e = 1.4426950408889634f;

    const int rows = T * Hq;
    const int group = Hq / Hkv;
    const int past = N - T;
    const float qk2 = scale * kLog2e;

    int splits = 1;
    if (N >= 512) {
        const int max_cap = static_cast<int>(scratch_floats / (static_cast<size_t>(rows) * kSlot));
        splits = std::clamp(std::min({256 / std::max(rows, 1), N / 256, max_cap}), 1, 64);
    }

    const int total_wgs = rows * splits;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_wgs) * kSg, kSg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int wg = static_cast<int>(it.get_group_linear_id());
            const int r = wg / splits;
            const int sp = wg % splits;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int t = r / Hq;
            const int hq = r % Hq;
            const int kh = hq / group;
            const int k_end = past + t + 1;
            const int share = (k_end + splits - 1) / splits;
            const int lo = sp * share;
            const int hi = sycl::min(k_end, lo + share);

            using F4 = sycl::vec<float, 4>;
            using H8 = sycl::vec<sycl::half, 8>;
            using I8 = sycl::vec<int8_t, 8>;
            const float* qr = q_in + static_cast<size_t>(r) * kD + lane * kPerLane;
            float qv[kPerLane];
            float acc[kPerLane];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const F4 fv = *reinterpret_cast<const F4*>(qr + b * 4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[b * 4 + i] = fv[i];
                    acc[b * 4 + i] = 0.0f;
                }
            }

            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (int j = lo; j < hi; ++j) {
                const size_t row = static_cast<size_t>(j) * Hkv + kh;
                float pdot = 0.0f;
                float kf = qk2;
                if (!kv_i8) {
                    const sycl::half* kr = k_fp16 + row * kD + lane * kPerLane;
                    const H8 kh0 = *reinterpret_cast<const H8*>(kr);
                    const H8 kh1 = *reinterpret_cast<const H8*>(kr + 8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        pdot = sycl::fma(qv[i], static_cast<float>(kh0[i]), pdot);
                        pdot = sycl::fma(qv[i + 8], static_cast<float>(kh1[i]), pdot);
                    }
                } else {
                    const int8_t* kr = k_i8 + row * kD + lane * kPerLane;
                    const I8 ki0 = *reinterpret_cast<const I8*>(kr);
                    const I8 ki1 = *reinterpret_cast<const I8*>(kr + 8);
                    kf = qk2 * k_scales[row];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        pdot = sycl::fma(qv[i], static_cast<float>(ki0[i]), pdot);
                        pdot = sycl::fma(qv[i + 8], static_cast<float>(ki1[i]), pdot);
                    }
                }
                const float sc = sycl::reduce_over_group(sg, pdot, sycl::plus<float>{}) * kf;
                const float nm = sycl::fmax(m, sc);
                const float alpha = (l == 0.0f) ? 0.0f : sycl::native::exp2(m - nm);
                const float p = sycl::native::exp2(sc - nm);
                if (!kv_i8) {
                    const sycl::half* vr = v_fp16 + row * kD + lane * kPerLane;
                    const H8 vh0 = *reinterpret_cast<const H8*>(vr);
                    const H8 vh1 = *reinterpret_cast<const H8*>(vr + 8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = sycl::fma(p, static_cast<float>(vh0[i]), acc[i] * alpha);
                        acc[i + 8] = sycl::fma(p, static_cast<float>(vh1[i]), acc[i + 8] * alpha);
                    }
                } else {
                    const int8_t* vr = v_i8 + row * kD + lane * kPerLane;
                    const I8 vi0 = *reinterpret_cast<const I8*>(vr);
                    const I8 vi1 = *reinterpret_cast<const I8*>(vr + 8);
                    const float pvs = p * v_scales[row];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = sycl::fma(pvs, static_cast<float>(vi0[i]), acc[i] * alpha);
                        acc[i + 8] = sycl::fma(pvs, static_cast<float>(vi1[i]), acc[i + 8] * alpha);
                    }
                }
                l = l * alpha + p;
                m = nm;
            }

            if (splits == 1) {
                const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* orow = out + static_cast<size_t>(r) * kD + lane * kPerLane;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) orow[i] = acc[i] * inv;
            } else {
                float* prow = scratch + (static_cast<size_t>(r) * splits + sp) * kSlot;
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
                const float* base = scratch + static_cast<size_t>(r) * splits * kSlot;
                float m = -std::numeric_limits<float>::infinity();
                for (int sp = 0; sp < splits; ++sp) {
                    if (base[sp * kSlot + kD + 1] > 0.0f) m = sycl::fmax(m, base[sp * kSlot + kD]);
                }
                float acc[kPerLane];
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) acc[i] = 0.0f;
                float l = 0.0f;
                for (int sp = 0; sp < splits; ++sp) {
                    const float* prow = base + sp * kSlot;
                    const float ll = prow[kD + 1];
                    if (ll <= 0.0f) continue;
                    const float w = sycl::native::exp2(prow[kD] - m);
                    l += ll * w;
                    #pragma unroll
                    for (int i = 0; i < kPerLane; ++i) acc[i] = sycl::fma(w, prow[lane * kPerLane + i], acc[i]);
                }
                const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                float* orow = out + static_cast<size_t>(r) * kD + lane * kPerLane;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) orow[i] = acc[i] * inv;
            });
    }
}

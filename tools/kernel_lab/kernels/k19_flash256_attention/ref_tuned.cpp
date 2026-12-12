#include "kernel_api.hpp"
#include <cmath>
#include <limits>

// Tuned standalone SYCL 2020 baseline (no Xe2-private intrinsics):
// Each 16-lane sub-group owns 1 query row (16 dims/lane across D=256) with 128-bit vectorized loads
// and log2 online softmax over causal keys.
void launch_flash256_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K_fp16,
    const sycl::half* V_fp16,
    const int8_t* K_i8,
    const int8_t* V_i8,
    const float* K_scales,
    const float* V_scales,
    float* Out,
    float* /*scratch*/,
    size_t /*scratch_floats*/,
    int T,
    int N,
    int Hq,
    int Hkv,
    float scale,
    bool kv_i8) {
    constexpr int kSg = 16;
    constexpr int kSgs = 8;
    constexpr int kWg = kSgs * kSg;
    constexpr int kD = 256;
    constexpr int kPerLane = kD / kSg;
    constexpr float kLog2e = 1.4426950408889634f;

    const int group = Hq / Hkv;
    const int past = N - T;
    const float qk2 = scale * kLog2e;
    const int total_rows = T * Hq;
    const int wgs = (total_rows + kSgs - 1) / kSgs;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(wgs) * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int r = static_cast<int>(it.get_group_linear_id()) * kSgs + static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            if (r >= total_rows) return;
            const int t = r / Hq;
            const int h = r % Hq;
            const int kh = h / group;
            const int k_end = past + t + 1;

            using H8 = sycl::vec<sycl::half, 8>;
            using I8 = sycl::vec<int8_t, 8>;
            const sycl::half* qrow = Q + static_cast<size_t>(r) * kD + lane * kPerLane;
            const H8 qh0 = *reinterpret_cast<const H8*>(qrow);
            const H8 qh1 = *reinterpret_cast<const H8*>(qrow + 8);
            float qv[kPerLane];
            float acc[kPerLane];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qv[i] = static_cast<float>(qh0[i]);
                qv[i + 8] = static_cast<float>(qh1[i]);
                acc[i] = 0.0f;
                acc[i + 8] = 0.0f;
            }
            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;

            for (int j = 0; j < k_end; ++j) {
                const size_t row = static_cast<size_t>(j) * Hkv + kh;
                float pdot = 0.0f;
                float kf = qk2;
                if (!kv_i8) {
                    const sycl::half* kr = K_fp16 + row * kD + lane * kPerLane;
                    const H8 kh0 = *reinterpret_cast<const H8*>(kr);
                    const H8 kh1 = *reinterpret_cast<const H8*>(kr + 8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        pdot = sycl::fma(qv[i], static_cast<float>(kh0[i]), pdot);
                        pdot = sycl::fma(qv[i + 8], static_cast<float>(kh1[i]), pdot);
                    }
                } else {
                    const int8_t* kr = K_i8 + row * kD + lane * kPerLane;
                    const I8 ki0 = *reinterpret_cast<const I8*>(kr);
                    const I8 ki1 = *reinterpret_cast<const I8*>(kr + 8);
                    kf = qk2 * K_scales[row];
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
                    const sycl::half* vr = V_fp16 + row * kD + lane * kPerLane;
                    const H8 vh0 = *reinterpret_cast<const H8*>(vr);
                    const H8 vh1 = *reinterpret_cast<const H8*>(vr + 8);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = sycl::fma(p, static_cast<float>(vh0[i]), acc[i] * alpha);
                        acc[i + 8] = sycl::fma(p, static_cast<float>(vh1[i]), acc[i + 8] * alpha);
                    }
                } else {
                    const int8_t* vr = V_i8 + row * kD + lane * kPerLane;
                    const I8 vi0 = *reinterpret_cast<const I8*>(vr);
                    const I8 vi1 = *reinterpret_cast<const I8*>(vr + 8);
                    const float pvs = p * V_scales[row];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[i] = sycl::fma(pvs, static_cast<float>(vi0[i]), acc[i] * alpha);
                        acc[i + 8] = sycl::fma(pvs, static_cast<float>(vi1[i]), acc[i + 8] * alpha);
                    }
                }
                l = l * alpha + p;
                m = nm;
            }
            const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
            float* orow = Out + static_cast<size_t>(r) * kD + lane * kPerLane;
            #pragma unroll
            for (int i = 0; i < kPerLane; ++i) orow[i] = acc[i] * inv;
        });
}

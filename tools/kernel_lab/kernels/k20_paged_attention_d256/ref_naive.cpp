#include "kernel_api.hpp"
#include <cmath>
#include <limits>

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
    float* /*scratch*/,
    size_t /*scratch_floats*/,
    int T,
    int Hq,
    int Hkv,
    int N,
    float scale,
    bool kv_i8) {
    const int group = Hq / Hkv;
    const int past = N - T;
    constexpr int kSG = 16;
    constexpr int kPer = 256 / kSG;  // 16 elements per lane
    sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(Hq) * kSG),
        sycl::range<2>(1, kSG));
    q.parallel_for(ndr, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSG)]] {
        const int t = static_cast<int>(it.get_group(0));
        const int hq = static_cast<int>(it.get_group(1));
        const int lane = static_cast<int>(it.get_local_id(1));
        auto sg = it.get_sub_group();
        const int kh = hq / group;
        const int k_end = past + t + 1;
        const float* qr = q_in + (static_cast<size_t>(t) * Hq + hq) * 256;
        float* orow = out + (static_cast<size_t>(t) * Hq + hq) * 256;

        float qreg[kPer];
        float acc[kPer];
        for (int i = 0; i < kPer; ++i) {
            qreg[i] = qr[lane + i * kSG];
            acc[i] = 0.0f;
        }
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int j = 0; j < k_end; ++j) {
            const size_t row = static_cast<size_t>(j) * Hkv + kh;
            float partial = 0.0f;
            if (!kv_i8) {
                const sycl::half* kr = k_fp16 + row * 256;
                for (int i = 0; i < kPer; ++i) partial += qreg[i] * static_cast<float>(kr[lane + i * kSG]);
            } else {
                const int8_t* kr = k_i8 + row * 256;
                const float ks = k_scales[row];
                for (int i = 0; i < kPer; ++i) partial += qreg[i] * (static_cast<float>(kr[lane + i * kSG]) * ks);
            }
            const float dot = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
            const float sc = dot * scale;
            const float nm = sycl::fmax(m, sc);
            const float alpha = (l == 0.0f) ? 0.0f : sycl::exp(m - nm);
            const float p = sycl::exp(sc - nm);
            if (!kv_i8) {
                const sycl::half* vr = v_fp16 + row * 256;
                for (int i = 0; i < kPer; ++i) acc[i] = acc[i] * alpha + p * static_cast<float>(vr[lane + i * kSG]);
            } else {
                const int8_t* vr = v_i8 + row * 256;
                const float pvs = p * v_scales[row];
                for (int i = 0; i < kPer; ++i) acc[i] = acc[i] * alpha + pvs * static_cast<float>(vr[lane + i * kSG]);
            }
            l = l * alpha + p;
            m = nm;
        }
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int i = 0; i < kPer; ++i) orow[lane + i * kSG] = acc[i] * inv;
    });
}

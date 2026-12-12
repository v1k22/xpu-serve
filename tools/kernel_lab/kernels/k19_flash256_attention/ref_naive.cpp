#include "kernel_api.hpp"
#include <cmath>
#include <limits>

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
    const int group = Hq / Hkv;
    const int past = N - T;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(Hq)), [=](sycl::id<2> idx) {
        const int t = static_cast<int>(idx[0]);
        const int h = static_cast<int>(idx[1]);
        const int kh = h / group;
        const int k_end = past + t + 1;
        const sycl::half* qrow = Q + (static_cast<size_t>(t) * Hq + h) * 256;
        float* orow = Out + (static_cast<size_t>(t) * Hq + h) * 256;

        float acc[256];
        for (int d = 0; d < 256; ++d) acc[d] = 0.0f;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int j = 0; j < k_end; ++j) {
            const size_t row = static_cast<size_t>(j) * Hkv + kh;
            float dot = 0.0f;
            if (!kv_i8) {
                const sycl::half* kr = K_fp16 + row * 256;
                for (int d = 0; d < 256; ++d) dot += static_cast<float>(qrow[d]) * static_cast<float>(kr[d]);
            } else {
                const int8_t* kr = K_i8 + row * 256;
                const float ks = K_scales[row];
                for (int d = 0; d < 256; ++d) dot += static_cast<float>(qrow[d]) * (static_cast<float>(kr[d]) * ks);
            }
            const float sc = dot * scale;
            const float nm = sycl::fmax(m, sc);
            const float alpha = (l == 0.0f) ? 0.0f : sycl::exp(m - nm);
            const float p = sycl::exp(sc - nm);
            if (!kv_i8) {
                const sycl::half* vr = V_fp16 + row * 256;
                for (int d = 0; d < 256; ++d) acc[d] = acc[d] * alpha + p * static_cast<float>(vr[d]);
            } else {
                const int8_t* vr = V_i8 + row * 256;
                const float pvs = p * V_scales[row];
                for (int d = 0; d < 256; ++d) acc[d] = acc[d] * alpha + pvs * static_cast<float>(vr[d]);
            }
            l = l * alpha + p;
            m = nm;
        }
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < 256; ++d) orow[d] = acc[d] * inv;
    });
}

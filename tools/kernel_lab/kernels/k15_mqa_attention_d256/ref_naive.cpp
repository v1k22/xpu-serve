#include "kernel_api.hpp"
#include <cmath>
#include <limits>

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
    float* /*scratch*/,
    size_t /*scratch_floats*/,
    int T,
    int Hq,
    float scale) {
    const int rows = T * Hq;
    const int N = N1 + N2;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
        const int r = static_cast<int>(idx[0]);
        const sycl::half* qrow = Q + static_cast<size_t>(r) * 256;
        float* orow = Out + static_cast<size_t>(r) * 256;

        float acc[256];
        for (int d = 0; d < 256; ++d) acc[d] = 0.0f;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;

        for (int j = 0; j < N; ++j) {
            const sycl::half* krow = (j < N1)
                ? (K1 + static_cast<size_t>(j) * 256)
                : (K2 + static_cast<size_t>(j - N1) * 256);
            const sycl::half* vrow = (j < N1)
                ? (V1 + static_cast<size_t>(j) * 256)
                : (V2 + static_cast<size_t>(j - N1) * 256);
            float dot = 0.0f;
            for (int d = 0; d < 256; ++d) {
                dot += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
            }
            const float sc = dot * scale + (key_bias ? key_bias[j] : 0.0f);
            const float nm = sycl::fmax(m, sc);
            const float alpha = (l == 0.0f) ? 0.0f : sycl::exp(m - nm);
            const float p = sycl::exp(sc - nm);
            for (int d = 0; d < 256; ++d) {
                acc[d] = acc[d] * alpha + p * static_cast<float>(vrow[d]);
            }
            l = l * alpha + p;
            m = nm;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < 256; ++d) orow[d] = acc[d] * inv_l;
    });
}

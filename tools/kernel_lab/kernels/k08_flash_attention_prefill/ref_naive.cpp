#include "kernel_api.hpp"
#include <cmath>
#include <limits>

// Naive baseline (20-point reference anchor):
// 1 work-item per (t, h) doing a straightforward online-softmax loop over keys and scalar dot/acc over D.
void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal) {
    if (T <= 0 || N <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0) return;

    const int group = Hq / Hkv;
    const size_t total = static_cast<size_t>(T) * Hq;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int gid = static_cast<int>(idx[0]);
        const int t = gid / Hq;
        const int h = gid % Hq;
        const int kh = h / group;
        const int k_end = causal ? ((N - T) + t + 1) : N;

        const sycl::half* q_row = Q + (static_cast<size_t>(t) * Hq + h) * D;
        float* o_row = Out + (static_cast<size_t>(t) * Hq + h) * D;

        float acc[128];
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;

        float m_max = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;

        for (int k = 0; k < k_end; ++k) {
            const sycl::half* k_row = K + (static_cast<size_t>(k) * Hkv + kh) * D;
            const sycl::half* v_row = V + (static_cast<size_t>(k) * Hkv + kh) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot = sycl::fma(static_cast<float>(q_row[d]), static_cast<float>(k_row[d]), dot);
            }
            const float s = dot * scale;
            const float m_new = sycl::fmax(m_max, s);
            const float alpha = (m_max == -std::numeric_limits<float>::infinity()) ? 0.0f : sycl::exp(m_max - m_new);
            const float p = sycl::exp(s - m_new);
            l_sum = l_sum * alpha + p;
            for (int d = 0; d < D; ++d) {
                acc[d] = sycl::fma(p, static_cast<float>(v_row[d]), acc[d] * alpha);
            }
            m_max = m_new;
        }

        const float inv_l = 1.0f / l_sum;
        for (int d = 0; d < D; ++d) {
            o_row[d] = acc[d] * inv_l;
        }
    });
}

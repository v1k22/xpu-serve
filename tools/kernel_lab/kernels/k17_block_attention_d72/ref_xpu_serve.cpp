#include "kernel_api.hpp"
#include "backend/sycl/attention/sycl_attention.h"
#include <cmath>
#include <limits>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k17_block_attention_d72).
// Calls xs::sycl_be::block_attention_d72<float> directly on all 5 timed shapes and edge_1cam_siglip.
void launch_block_attention_d72(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int num_blocks,
    int block_size,
    int H,
    int D,
    float scale) {
    const int T = num_blocks * block_size;
    xs::sycl_be::AttentionShape s;
    s.tokens = T;
    s.kv_len = T;
    s.q_heads = H;
    s.kv_heads = H;
    s.head_dim = D;
    s.scale = scale;
    s.causal = false;
    s.block = block_size;

    if (xs::sycl_be::block_attention_d72_fits(s, Q, K, V, Out)) {
        xs::sycl_be::block_attention_d72<float>(q, Q, K, V, Out, s);
        return;
    }

    q.parallel_for(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(H)), [=](sycl::id<2> idx) {
        const int t = static_cast<int>(idx[0]);
        const int h = static_cast<int>(idx[1]);
        const int k0 = (t / block_size) * block_size;
        const sycl::half* qrow = Q + (static_cast<size_t>(t) * H + h) * D;
        float* orow = Out + (static_cast<size_t>(t) * H + h) * D;
        float acc[80];
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int j = 0; j < block_size; ++j) {
            const sycl::half* krow = K + (static_cast<size_t>(k0 + j) * H + h) * D;
            const sycl::half* vrow = V + (static_cast<size_t>(k0 + j) * H + h) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += static_cast<float>(qrow[d]) * static_cast<float>(krow[d]);
            const float sc = dot * scale;
            const float nm = sycl::fmax(m, sc);
            const float alpha = (l == 0.0f) ? 0.0f : sycl::exp(m - nm);
            const float p = sycl::exp(sc - nm);
            for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * static_cast<float>(vrow[d]);
            l = l * alpha + p;
            m = nm;
        }
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < D; ++d) orow[d] = acc[d] * inv;
    });
}

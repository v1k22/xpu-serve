#include "kernel_api.hpp"
#include "backend/sycl/attention/sycl_attention.h"
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

float* ensure_part_scratch(sycl::queue& q, size_t floats) {
    static sycl::queue* cached_q = nullptr;
    static float* buf = nullptr;
    static size_t cap = 0;
    if (floats == 0) return nullptr;
    if (cached_q != &q || floats > cap) {
        if (buf && cached_q) sycl::free(buf, *cached_q);
        cap = floats;
        buf = static_cast<float*>(sycl::aligned_alloc_device(64, cap * sizeof(float), q));
        cached_q = &q;
    }
    return buf;
}

}  // namespace

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k08_flash_attention_prefill).
// Mirrors sycl_attention_paths.cpp: long_attention for non-causal D=128 when it fits, else flash_attention
// (+ attention_combine if split > 1).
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
    xs::sycl_be::AttentionShape s;
    s.tokens = T;
    s.q_heads = Hq;
    s.kv_heads = Hkv;
    s.head_dim = D;
    s.kv_len = N;
    s.scale = scale;
    s.causal = causal;

    if (xs::sycl_be::long_attention_fits(s, Q, K, V)) {
        xs::sycl_be::long_attention<sycl::half, float>(q, Q, K, V, Out, s);
        return;
    }
    if (xs::sycl_be::flash_attention_fits(s, K, V)) {
        const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        const int64_t split = xs::sycl_be::flash_attention_split(s, cu);
        if (split <= 1) {
            xs::sycl_be::flash_attention<sycl::half, float>(q, Q, K, V, Out, s, 1, nullptr);
        } else {
            const int64_t rows = int64_t{T} * Hq;
            float* part = ensure_part_scratch(q, static_cast<size_t>(rows * split * (D + 2)));
            xs::sycl_be::flash_attention<sycl::half, float>(q, Q, K, V, Out, s, split, part);
            xs::sycl_be::attention_combine<float>(q, part, Out, rows, split, D);
        }
        return;
    }

    const int group = Hq / Hkv;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(Hq)), [=](sycl::id<2> idx) {
        const int t = static_cast<int>(idx[0]);
        const int h = static_cast<int>(idx[1]);
        const int kh = h / group;
        const int k_end = causal ? ((N - T) + t + 1) : N;
        const sycl::half* qrow = Q + (static_cast<size_t>(t) * Hq + h) * D;
        float* orow = Out + (static_cast<size_t>(t) * Hq + h) * D;

        float acc[128];
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int k = 0; k < k_end; ++k) {
            const sycl::half* krow = K + (static_cast<size_t>(k) * Hkv + kh) * D;
            const sycl::half* vrow = V + (static_cast<size_t>(k) * Hkv + kh) * D;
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
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < D; ++d) orow[d] = acc[d] * inv_l;
    });
}

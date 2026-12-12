#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {

constexpr int WG = 128;

template <int K, int V>
struct ConvKernel {
    const float* x;
    const float* w;
    const float* sin;
    float* sout;
    float* y;
    int tokens;
    int channels;
    int cols;
    int TC;
    bool silu;

    using vec = sycl::vec<float, V>;

    inline vec load_ext(int r, size_t c) const {
        const float* p;
        if (r < K - 1) p = sin + (size_t)r * channels + c;
        else           p = x + (size_t)(r - (K - 1)) * channels + c;
        if constexpr (V == 1) {
            return vec(*p);
        } else {
            return *reinterpret_cast<const vec*>(p);
        }
    }

    inline void store(float* p, vec v) const {
        if constexpr (V == 1) {
            *p = (float)v[0];
        } else {
            *reinterpret_cast<vec*>(p) = v;
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const int chunk = (int)(gid / (size_t)cols);
        const int col = (int)(gid % (size_t)cols);
        const int t0 = chunk * TC;
        if (t0 >= tokens) return;
        const size_t c = (size_t)col * V;

        vec wv[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            vec t;
#pragma unroll
            for (int v = 0; v < V; ++v) t[v] = w[(c + v) * K + j];
            wv[j] = t;
        }

        const int tend = std::min(t0 + TC, tokens);

        vec win[K];
#pragma unroll
        for (int i = 0; i < K - 1; ++i) win[i] = load_ext(t0 + i, c);

#pragma unroll 4
        for (int t = t0; t < tend; ++t) {
            win[K - 1] = load_ext(t + K - 1, c);
            vec acc = wv[0] * win[0];
#pragma unroll
            for (int j = 1; j < K; ++j) acc += wv[j] * win[j];
            if (silu) {
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    float a = acc[v];
                    acc[v] = a / (1.0f + sycl::exp(-a));
                }
            }
            store(y + (size_t)t * channels + c, acc);
#pragma unroll
            for (int j = 0; j < K - 1; ++j) win[j] = win[j + 1];
        }

        if (chunk == 0) {
#pragma unroll
            for (int r = 0; r < K - 1; ++r) {
                vec s = load_ext(tokens + r, c);
                store(sout + (size_t)r * channels + c, s);
            }
        }
    }
};

template <int K, int V>
void run(sycl::queue& q, const float* x, const float* w, const float* sin,
         float* sout, float* y, int tokens, int channels, bool silu) {
    int cols = channels / V;
    // target at least ~32K work-items for occupancy
    const long target = 32768;
    int chunksWanted = (int)std::max<long>(1, target / std::max(cols, 1));
    int TC = (tokens + chunksWanted - 1) / chunksWanted;
    TC = std::max(TC, 16);
    TC = std::min(TC, std::max(tokens, 1));
    int chunks = (tokens + TC - 1) / TC;
    size_t total = (size_t)chunks * cols;
    size_t padded = ((total + WG - 1) / WG) * WG;
    ConvKernel<K, V> k{x, w, sin, sout, y, tokens, channels, cols, TC, silu};
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(padded),
                                         sycl::range<1>(WG)),
                       [=](sycl::nd_item<1> it) {
                           if (it.get_global_id(0) >= total) return;
                           k(it);
                       });
    });
}

template <int K>
void dispatchV(sycl::queue& q, const float* x, const float* w, const float* sin,
               float* sout, float* y, int tokens, int channels, bool silu) {
    auto al = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15) == 0; };
    if ((channels % 4 == 0) && al(x) && al(sin) && al(sout) && al(y))
        run<K, 4>(q, x, w, sin, sout, y, tokens, channels, silu);
    else
        run<K, 1>(q, x, w, sin, sout, y, tokens, channels, silu);
}

}  // namespace

void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu) {
#define CASE(KK) case KK: dispatchV<KK>(q, x, w, state_in, state_out, y, tokens, channels, silu); break;
    switch (kernel) {
        CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(9)
        CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
        default: break;
    }
#undef CASE
}

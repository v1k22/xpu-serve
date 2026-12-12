// Causal and dynamic convolutions over a carried state (the last K - 1 inputs), alone or over the segments of a
// step of several sequences; and a stateful op's per-token inputs kept in each segment's slot (keep_segment_inputs).

#include "backend/sycl/linear_attention/sycl_linear_attention.h"

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

// Row t of channel c of a dynamic conv over x' = [state_in; x]: an output (t < tokens) or a row of the state it
// leaves (t - tokens).
inline void dynamic_conv_at(int64_t t, int64_t c, const float* x, const float* w, const float* taps,
                            const float* state_in, float* state_out, float* y, int64_t tokens, int64_t channels,
                            int64_t kernel, int64_t groups) {
    const int64_t past = kernel - 1;
    // the input j tokens back from t is row past + t - j of x'
    auto ext = [&](int64_t r) { return r < past ? state_in[r * channels + c] : x[(r - past) * channels + c]; };
    if (t < tokens) {
        const float* tap = taps + (t * groups + c / (channels / groups)) * kernel;
        float acc = 0.0f;
        for (int64_t j = 0; j < kernel; ++j)
            acc += (w[j * channels + c] + tap[j]) * ext(past + t - j);
        y[t * channels + c] = acc;
    } else {
        const int64_t r = t - tokens;
        state_out[r * channels + c] = ext(tokens + r);
    }
}

// The same for a causal conv.
inline void causal_conv_at(int64_t t, int64_t c, const float* x, const float* w, const float* state_in,
                           float* state_out, float* y, int64_t tokens, int64_t channels, int64_t kernel, bool silu) {
    const int64_t past = kernel - 1;
    auto ext = [&](int64_t r) { return r < past ? state_in[r * channels + c] : x[(r - past) * channels + c]; };
    if (t < tokens) {
        float acc = 0.0f;
        for (int64_t j = 0; j < kernel; ++j)
            acc += w[c * kernel + j] * ext(t + j);
        y[t * channels + c] = silu ? apply_unary<UnaryOp::Silu>(acc, 0.0f, 0.0f) : acc;
    } else {
        const int64_t r = t - tokens;
        state_out[r * channels + c] = ext(tokens + r);
    }
}

// Vectorized sliding-window causal conv (ported from tools/kernel_lab champion k10_causal_conv1d_silu):
// each work-item holds V contiguous channels' filter taps and K-element sliding window in registers across TC tokens,
// reading each input row once instead of K times and writing state_out in the same launch (chunk == 0).
template <int K, int V>
struct CausalConvWindow {
    const float* x;
    const float* w;
    const float* state_in;
    float* state_out;
    float* y;
    int64_t tokens;
    int64_t channels;
    int64_t cols;
    int64_t tc;
    bool silu;

    using Vec = sycl::vec<float, V>;

    inline Vec load_ext(int64_t r, int64_t c) const {
        const float* p = (r < K - 1) ? (state_in + r * channels + c) : (x + (r - (K - 1)) * channels + c);
        if constexpr (V == 1) {
            return Vec(*p);
        } else {
            return *reinterpret_cast<const Vec*>(p);
        }
    }

    inline void store_vec(float* p, Vec v) const {
        if constexpr (V == 1) {
            *p = static_cast<float>(v[0]);
        } else {
            *reinterpret_cast<Vec*>(p) = v;
        }
    }

    void operator()(size_t gid) const {
        const int64_t chunk = static_cast<int64_t>(gid) / cols;
        const int64_t col = static_cast<int64_t>(gid) % cols;
        const int64_t t0 = chunk * tc;
        if (t0 >= tokens) return;
        const int64_t c = col * V;

        Vec wv[K];
#pragma unroll
        for (int j = 0; j < K; ++j) {
            Vec tv;
#pragma unroll
            for (int lane = 0; lane < V; ++lane) tv[lane] = w[(c + lane) * K + j];
            wv[j] = tv;
        }

        const int64_t tend = std::min(t0 + tc, tokens);

        Vec win[K];
#pragma unroll
        for (int i = 0; i < K - 1; ++i) win[i] = load_ext(t0 + i, c);

#pragma unroll 4
        for (int64_t t = t0; t < tend; ++t) {
            win[K - 1] = load_ext(t + K - 1, c);
            Vec acc = wv[0] * win[0];
#pragma unroll
            for (int j = 1; j < K; ++j) acc += wv[j] * win[j];
            if (silu) {
#pragma unroll
                for (int lane = 0; lane < V; ++lane) {
                    acc[lane] = apply_unary<UnaryOp::Silu>(static_cast<float>(acc[lane]), 0.0f, 0.0f);
                }
            }
            store_vec(y + t * channels + c, acc);
#pragma unroll
            for (int j = 0; j < K - 1; ++j) win[j] = win[j + 1];
        }

        if (chunk == 0) {
#pragma unroll
            for (int r = 0; r < K - 1; ++r) {
                store_vec(state_out + r * channels + c, load_ext(tokens + r, c));
            }
        }
    }
};

template <int K, int V>
void launch_causal_conv_kv(sycl::queue& q, const float* x, const float* w, const float* state_in, float* state_out,
                           float* y, int64_t tokens, int64_t channels, bool silu) {
    constexpr size_t kWg = 128;
    const int64_t cols = channels / V;
    // Target >= 32K work-items for full GPU occupancy while amortizing K-1 halo loads over >= 16 tokens per chunk.
    const int64_t chunks_wanted = std::max<int64_t>(1, 32768 / std::max<int64_t>(cols, 1));
    int64_t tc = (tokens + chunks_wanted - 1) / chunks_wanted;
    tc = std::max<int64_t>(tc, 16);
    tc = std::min<int64_t>(tc, std::max<int64_t>(tokens, 1));
    const int64_t chunks = (tokens + tc - 1) / tc;
    const size_t total = static_cast<size_t>(chunks) * static_cast<size_t>(cols);
    const size_t padded = ((total + kWg - 1) / kWg) * kWg;
    const CausalConvWindow<K, V> kern{x, w, state_in, state_out, y, tokens, channels, cols, tc, silu};
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(padded), sycl::range<1>(kWg)), [=](sycl::nd_item<1> it) {
        const size_t gid = it.get_global_linear_id();
        if (gid >= total) return;
        kern(gid);
    });
}

template <int K>
void dispatch_causal_conv_v(sycl::queue& q, const float* x, const float* w, const float* state_in, float* state_out,
                            float* y, int64_t tokens, int64_t channels, bool silu) {
    auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
    if ((channels % 4 == 0) && aligned16(x) && aligned16(state_in) && aligned16(state_out) && aligned16(y)) {
        launch_causal_conv_kv<K, 4>(q, x, w, state_in, state_out, y, tokens, channels, silu);
    } else {
        launch_causal_conv_kv<K, 1>(q, x, w, state_in, state_out, y, tokens, channels, silu);
    }
}

}  // namespace

void dynamic_conv(sycl::queue& q, const float* x, const float* w, const float* taps, const float* state_in,
                  float* state_out, float* y, int64_t tokens, int64_t channels, int64_t kernel, int64_t groups) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(tokens + kernel - 1), static_cast<size_t>(channels)),
                         [=](sycl::item<2> it) {
                             dynamic_conv_at(static_cast<int64_t>(it[0]), static_cast<int64_t>(it[1]), x, w, taps,
                                             state_in, state_out, y, tokens, channels, kernel, groups);
                         });
}

void causal_conv(sycl::queue& q, const float* x, const float* w, const float* state_in, float* state_out, float* y,
                 int64_t tokens, int64_t channels, int64_t kernel, bool silu) {
    if (tokens > 0 && channels > 0 && state_in != state_out && kernel >= 2 && kernel <= 16) {
        switch (kernel) {
            case 2:  dispatch_causal_conv_v<2>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 3:  dispatch_causal_conv_v<3>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 4:  dispatch_causal_conv_v<4>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 5:  dispatch_causal_conv_v<5>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 6:  dispatch_causal_conv_v<6>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 7:  dispatch_causal_conv_v<7>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 8:  dispatch_causal_conv_v<8>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 9:  dispatch_causal_conv_v<9>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 10: dispatch_causal_conv_v<10>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 11: dispatch_causal_conv_v<11>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 12: dispatch_causal_conv_v<12>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 13: dispatch_causal_conv_v<13>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 14: dispatch_causal_conv_v<14>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 15: dispatch_causal_conv_v<15>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            case 16: dispatch_causal_conv_v<16>(q, x, w, state_in, state_out, y, tokens, channels, silu); return;
            default: break;
        }
    }
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(tokens + kernel - 1), static_cast<size_t>(channels)),
                         [=](sycl::item<2> it) {
                             causal_conv_at(static_cast<int64_t>(it[0]), static_cast<int64_t>(it[1]), x, w, state_in,
                                            state_out, y, tokens, channels, kernel, silu);
                         });
}

void dynamic_conv_segments(sycl::queue& q, const float* x, const float* w, const float* taps, const StateSegment* segs,
                           int64_t count, int64_t max_tokens, float* y, int64_t channels, int64_t kernel,
                           int64_t groups) {
    const sycl::range<3> range(static_cast<size_t>(count), static_cast<size_t>(max_tokens + kernel - 1),
                               static_cast<size_t>(channels));
    syclex::parallel_for(q, range, [=](sycl::item<3> it) {
        const StateSegment s = segs[it[0]];
        const auto t = static_cast<int64_t>(it[1]);
        if (t >= s.tokens + kernel - 1) return;
        dynamic_conv_at(t, static_cast<int64_t>(it[2]), x + s.first * channels, w, taps + s.first * groups * kernel,
                        s.in, s.out, y + s.first * channels, s.tokens, channels, kernel, groups);
    });
}

void causal_conv_segments(sycl::queue& q, const float* x, const float* w, const StateSegment* segs, int64_t count,
                          int64_t max_tokens, float* y, int64_t channels, int64_t kernel, bool silu) {
    const sycl::range<3> range(static_cast<size_t>(count), static_cast<size_t>(max_tokens + kernel - 1),
                               static_cast<size_t>(channels));
    syclex::parallel_for(q, range, [=](sycl::item<3> it) {
        const StateSegment s = segs[it[0]];
        const auto t = static_cast<int64_t>(it[1]);
        if (t >= s.tokens + kernel - 1) return;
        causal_conv_at(t, static_cast<int64_t>(it[2]), x + s.first * channels, w, s.in, s.out,
                       y + s.first * channels, s.tokens, channels, kernel, silu);
    });
}

void keep_segment_inputs(sycl::queue& q, const SegmentInputs& in, const StateSegment* segs, int64_t count,
                         int64_t max_tokens) {
    XS_CHECK(in.count >= 1 && in.count <= 4, "sycl keep_segment_inputs: ", in.count, " inputs");
    const int64_t widest = *std::max_element(in.row, in.row + in.count);
    const sycl::range<2> range(static_cast<size_t>(count * in.count), static_cast<size_t>(max_tokens * widest));
    syclex::parallel_for(q, range, [=](sycl::item<2> it) {
        const auto t = static_cast<int>(it[0] % static_cast<size_t>(in.count));
        const StateSegment s = segs[it[0] / static_cast<size_t>(in.count)];
        const auto e = static_cast<int64_t>(it[1]);
        if (s.keep[t] == nullptr || e >= s.tokens * in.row[t]) return;
        s.keep[t][e] = in.src[t][s.first * in.row[t] + e];
    });
}

}  // namespace xs::sycl_be

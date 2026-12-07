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

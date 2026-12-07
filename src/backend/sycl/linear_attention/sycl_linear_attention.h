#pragma once

// The linear-attention family of the SYCL backend's kernels: the gated delta rule (Gated DeltaNet) and the causal
// and dynamic convolutions over a carried state, alone or over the segments of a step of several sequences.

#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// graph.h DynamicConv: x [T, C], w [K, C], taps [T, G, K]; the state as causal_conv's.
void dynamic_conv(sycl::queue& q, const float* x, const float* w, const float* taps, const float* state_in,
                  float* state_out, float* y, int64_t tokens, int64_t channels, int64_t kernel, int64_t groups);

// x [T, C], w [C, K]; reads the previous K-1 inputs from state_in [K-1, C] and writes the new ones to state_out.
// `silu` applies SiLU to the output (a fused Silu op).
void causal_conv(sycl::queue& q, const float* x, const float* w, const float* state_in, float* state_out, float* y,
                 int64_t tokens, int64_t channels, int64_t kernel, bool silu);

// Gated delta rule (graph.h GatedDelta). state_in / state_out [Hv, Dk, Dv]; Dk a multiple of 32 up to 512.
void gated_delta(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g, const float* beta,
                 const float* state_in, float* state_out, float* out, int64_t tokens, int64_t k_heads,
                 int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps);

// A segment of a step over several sequences (Session::run_segments) for an op with state: its rows of the op's
// inputs and outputs, and its sequence's state, read from `in` and written to `out`.
struct StateSegment {
    const float* in = nullptr;
    float* out = nullptr;
    int64_t first = 0;
    int64_t tokens = 0;
    // A step a truncate may cut back inside: where each per-token input of the op goes in the sequence's slot (its
    // replay, keep_segment_inputs); null otherwise.
    float* keep[4] = {};
};
// The per-token inputs of a stateful op over `count` segments, copied in one launch to each segment's keep[t]: input t
// is src[t] [T, row[t]].
struct SegmentInputs {
    const float* src[4] = {};
    int64_t row[4] = {};
    int count = 0;
};
void keep_segment_inputs(sycl::queue& q, const SegmentInputs& in, const StateSegment* segs, int64_t count,
                         int64_t max_tokens);
// causal_conv, dynamic_conv and gated_delta over `count` segments in one launch: `segs` in device memory, `max_tokens`
// the most rows a segment has. gated_delta_segments returns false, launching nothing, for a shape it does not take
// (Dk other than 64 or 128, Dv not a multiple of 16).
void causal_conv_segments(sycl::queue& q, const float* x, const float* w, const StateSegment* segs, int64_t count,
                          int64_t max_tokens, float* y, int64_t channels, int64_t kernel, bool silu);
void dynamic_conv_segments(sycl::queue& q, const float* x, const float* w, const float* taps, const StateSegment* segs,
                           int64_t count, int64_t max_tokens, float* y, int64_t channels, int64_t kernel,
                           int64_t groups);
bool gated_delta_segments(sycl::queue& q, const float* qp, const float* kp, const float* vp, const float* g,
                          const float* beta, const StateSegment* segs, int64_t count, int64_t max_tokens, float* out,
                          int64_t k_heads, int64_t v_heads, int64_t dk, int64_t dv, float qk_l2norm_eps);

}  // namespace xs::sycl_be

#pragma once

// The linear-attention family of the SYCL backend's kernels: the gated delta rule (Gated DeltaNet) and the causal
// and dynamic convolutions over a carried state, alone or over the segments of a step of several sequences.

#include <cstdint>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_scratch.h"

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
    // The fused Gated DeltaNet path (gdn_conv_prep, gated_delta_rows): the rows of the sequence's previous step that
    // its state does not hold yet (`pending` of them, kept in `log` as keep[] kept them), run first; with `hold` the
    // state after them alone goes to `out`, the step's own rows waiting for the next step in turn (GdnLog).
    const float* log[4] = {};
    int64_t pending = 0;
    bool hold = false;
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

// ---- The fused Gated DeltaNet path (the session's plan_gdn): the layer's causal conv, its SiLU, the q / k l2 norms
// and q's scale in one launch over the conv's own output (gdn_conv_prep), the gated delta rule over that output with
// its gates formed in place from the raw projections (gated_delta_rows), and the gated RMSNorm in one pass
// (rms_norm_gated, sycl_residual.h).

// A Gated DeltaNet layer's shape: Hk key heads of Dk, Hv value heads of Dv; the conv runs over C = 2 Hk Dk + Hv Dv
// channels (q | k | v) with `kernel` taps.
// `tiled`: the conv's v channels and the raw gates in a GGUF checkpoint's tiled head order, the recurrence in the
// grouped one: its value head h (key head h / r, r = Hv / Hk) reads v, a, b and the gates' leaves at (h % r) Hk + h / r
// (the decoder's swap_head_order between the slice and the recurrence), and writes its output at h.
struct GdnShape {
    int64_t k_heads = 0, v_heads = 0, dk = 0, dv = 0, kernel = 0;
    bool tiled = false;
    int64_t channels() const { return 2 * k_heads * dk + v_heads * dv; }
};
// Whether the fused path takes a shape: Dk 32, 64 or 128 (the lanes kernel's), Dv = Dk, 4 taps.
bool gdn_fused_fits(const GdnShape& s);

// Where a step's rows of the conv and of the recurrence come from and go (one sequence; gdn_*_segments take them per
// segment from StateSegment). `pending` rows of the previous step that the state does not hold yet come first, from
// `log` (the conv: its input rows [pending, C]; the recurrence: the conv's output rows [pending, C] and the raw
// gates [pending, Hv] each); then the step's own rows. The state after all of them goes to the out buffer, or with
// `hold` the state after the pending rows alone: the step's own rows then wait in `keep`, where the launch writes
// them, for the next step to run first (the pending log of Xenithium's GDN decode core). keep may be null.
struct GdnLog {
    const float* log[3] = {};
    int64_t pending = 0;
    bool hold = false;
    float* keep[3] = {};
};

// The conv of a Gated DeltaNet layer with its SiLU over x [T, C] (the in_proj_qkv rows) and the window state_in
// [kernel - 1, C], into y [T, C]: q (l2-normed with `eps`, times q_scale), k (l2-normed), v; the window after every
// row (with log.hold: after the pending ones) to state_out. graph.h CausalConv, Silu, and GatedDelta's norms.
void gdn_conv_prep(sycl::queue& q, const GdnShape& s, const float* x, const float* w, const float* state_in,
                   float* state_out, float* y, int64_t tokens, float q_scale, float eps, const GdnLog& log);
void gdn_conv_prep_segments(sycl::queue& q, const GdnShape& s, const float* x, const float* w,
                            const StateSegment* segs, int64_t count, int64_t max_tokens, float* y, float q_scale,
                            float eps);

// The gates of the fused path, formed per row: decay = neg_a * softplus(a + dt_bias) (the log of the state's decay),
// beta = sigmoid(b); a and b [T, Hv] at row stride ld.
struct GdnGates {
    const float* a = nullptr;
    const float* b = nullptr;
    int64_t ld = 0;
    const float* dt_bias = nullptr;  // [Hv]
    const float* neg_a = nullptr;    // [Hv]
};
// The gated delta rule over the rows gdn_conv_prep wrote (y: q | k | v rows of C, q and k normed), from state_in to
// state_out [Hv, Dk, Dv]; out [T, Hv, Dv]. log.log: y's rows and a, b of the pending rows; keep the same of the step's.
void gated_delta_rows(sycl::queue& q, const GdnShape& s, const float* y, const GdnGates& gates, const float* state_in,
                      float* state_out, float* out, int64_t tokens, const GdnLog& log);
void gated_delta_rows_segments(sycl::queue& q, const GdnShape& s, const float* y, const GdnGates& gates,
                               const StateSegment* segs, int64_t count, int64_t max_tokens, float* out);

// The fused path's short steps in one launch (sycl_gdn_core.cpp, from Xenithium's GDN decode core): the conv with its
// SiLU, q's and k's l2 norms and q's scale, the gates, the gated delta rule and the gated RMSNorm, out = act(z) *
// rms_norm(o, norm_w), as gdn_conv_prep, gated_delta_rows and rms_norm_gated compute them, for a step of up to
// kGdnCoreRows rows after up to kGdnCorePending pending ones. One sequence; the logs as those launches read and write
// them, so a step may take either path after a step of the other.
constexpr int64_t kGdnCoreRows = 8;
constexpr int64_t kGdnCorePending = 16;
struct GdnCoreArgs {
    const float* x = nullptr;  // the conv's input rows [T, C]
    const float* w = nullptr;  // the conv's taps [C, kernel]
    const float* window_in = nullptr;
    float* window_out = nullptr;  // [kernel - 1, C]
    GdnLog conv_log;              // log[0] / keep[0]: the conv's input rows
    const float* state_in = nullptr;
    float* state_out = nullptr;  // [Hv, Dk, Dv]
    GdnLog log;                  // log[0..2] / keep[0..2]: the conv's output rows (q, k normed), the raw a and b
    GdnGates gates;  // a and b: the raw gates' rows, or null with wa and wb: their projections made here
    const float* ab_x = nullptr;  // [T, hidden]: the rows a and b project, a . wa and b . wb (f16 [Hv, hidden])
    const half* wa = nullptr;
    const half* wb = nullptr;
    int64_t hidden = 0;
    const float* z = nullptr;       // [T, Hv, Dv], at a tiled checkpoint's head order where the shape is tiled
    const float* norm_w = nullptr;  // [Dv]
    float norm_eps = 0.0f, q_scale = 1.0f, eps = 0.0f;  // the gated norm's, q's scale, the l2 norms'
    int64_t tokens = 0;
    int64_t device_threads = 0;  // the threads the device runs at once at 128 registers (0: as many as it takes)
};
// The most rows of a step the core takes for a shape on a device, and whether it takes a step.
int64_t gdn_core_rows(const GdnShape& s, int64_t device_threads);
bool gdn_core_fits(const GdnShape& s, int64_t tokens, int64_t pending, int64_t device_threads);
// out [T, Hv, Dv] (the output's head order as z's); act Silu or Sigmoid.
template <typename Y>
void gdn_decode_core(sycl::queue& q, const GdnShape& s, const GdnCoreArgs& args, UnaryOp act, Y* out);

// The chunked form of the gated delta rule over whole 64-row chunks (sycl_gdn_scan.cpp, from Xenithium's gdn_scan):
// f16 sessions on the matrix engines, Dk = Dv = 128. gdn_scan_split: of a step of `tokens` rows whose first sits at
// position `position`, the rows before the first multiple of 64 (`lead`, on the lanes kernel) and the whole chunks
// after them (the rest, fewer than 64, on the lanes kernel too).
bool gdn_scan_fits(const GdnShape& s);
void gdn_scan_split(int64_t position, int64_t tokens, int64_t& lead, int64_t& chunks);
// The scratch gdn_scan takes for `chunks` chunks: per (chunk, value head) its operands, 104 KB.
size_t gdn_scan_scratch_bytes(const GdnShape& s, int64_t chunks);
// `chunks` chunks of gdn_conv_prep's rows y from row `first` (and their gates), from state_in to state_out (either may
// be the other); out [T, Hv, Dv] of the step's rows (its chunks' rows written).
void gdn_scan(sycl::queue& q, Scratch& scratch, const GdnShape& s, const float* y, const GdnGates& gates,
              int64_t first, int64_t chunks, const float* state_in, float* state_out, float* out);

}  // namespace xs::sycl_be

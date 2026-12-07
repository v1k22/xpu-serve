#pragma once

// The residual family of the SYCL backend's kernels: the norms (RMSNorm by rows or along a strided axis, LayerNorm,
// L2 clipping) and the hyper-connections that keep several residual streams (MhcRoute, StreamMix, GatedStreamRead,
// GatedStreamWrite).

#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

// Rows of `width`: x / rms(x) [* w] [+ bias]; w and bias may be null. w holds w_rows rows of `width`: row r of x
// reads row r % w_rows.
template <typename Y>
void rms_norm(sycl::queue& q, const float* x, const float* w, const float* bias, Y* y, int64_t rows, int64_t width,
              float eps, int64_t w_rows = 1);

// x [outer, width, inner]: each vector along `width` (at stride inner) / rms [* w] (a map's channels at each pixel).
template <typename Y>
void rms_norm_strided(sycl::queue& q, const float* x, const float* w, Y* y, int64_t outer, int64_t width,
                      int64_t inner, float eps);
// Rows of `width`: (x - mean) / sqrt(var + eps) * w + b; with `shift` (a row, or null), of x + shift.
template <typename Y>
void layer_norm(sycl::queue& q, const float* x, const float* shift, const float* w, const float* b, Y* y, int64_t rows,
                int64_t width, float eps);

// y = x * min(1, threshold / (|x| + eps)), |x| the L2 norm of each row of `width` values (graph.h L2Clip).
void l2_clip(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, float threshold, float eps);

// MhcRoute (graph.h) of `rows` router outputs z [rows, 2 s + s^2] (+ bias [2 s + s^2] when not null): pre and post
// [rows, s], mix [rows, s, s]. s is 2 or 4.
void mhc_route(sycl::queue& q, const float* z, const float* bias, float* pre, float* post, float* mix, int64_t rows,
               int64_t s, int iterations);
// out [lead, p, d] = m [lead, p, s] @ x [lead, s, d] per leading index, plus a [lead, p] (outer) y [lead, d] when a is
// not null.
void stream_mix(sycl::queue& q, const float* m, const float* x, const float* a, const float* y, float* out,
                int64_t lead, int64_t p, int64_t s, int64_t d);
// GatedStreamRead (graph.h): out [lead, d] = scale * sum_s sigmoid(u) x over u, x [lead, s, d].
void gated_stream_read(sycl::queue& q, const float* u, const float* x, float* out, int64_t lead, int64_t s,
                       int64_t d, float scale);
// GatedStreamWrite (graph.h): out [lead, s, d] = r + gain * sigmoid(scale * v [lead, s]) * y [lead, d].
void gated_stream_write(sycl::queue& q, const float* r, const float* v, const float* y, float* out, int64_t lead,
                        int64_t s, int64_t d, float scale, float gain);

}  // namespace xs::sycl_be

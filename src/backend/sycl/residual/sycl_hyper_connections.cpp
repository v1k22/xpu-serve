// Hyper-connections: the router of a branch (MhcRoute: sigmoid gates and a mix of the streams made doubly
// stochastic by Sinkhorn iterations), the streams mixed (StreamMix), and a gated residual's read and write of its
// streams (GatedStreamRead, GatedStreamWrite: Qwen4's).

#include "backend/sycl/residual/sycl_residual.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

// A work-item per row; S fixed, so the matrix stays in registers.
template <int S>
void mhc_route_rows(sycl::queue& q, const float* z, const float* bias, float* pre, float* post, float* mix,
                    int64_t rows, int iterations) {
    constexpr int kWidth = 2 * S + S * S;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) {
        const auto r = static_cast<int64_t>(id[0]);
        float v[kWidth];
#pragma unroll
        for (int i = 0; i < kWidth; ++i)
            v[i] = z[r * kWidth + i] + (bias != nullptr ? bias[i] : 0.0f);
#pragma unroll
        for (int i = 0; i < S; ++i) {
            pre[r * S + i] = 1.0f / (1.0f + sycl::exp(-v[i]));
            post[r * S + i] = 2.0f / (1.0f + sycl::exp(-v[S + i]));
        }
        float* m = v + 2 * S;
        for (int it = 0; it < iterations; ++it) {
#pragma unroll
            for (int row = 0; row < S; ++row) {
                float peak = m[row * S];
#pragma unroll
                for (int c = 1; c < S; ++c)
                    peak = sycl::fmax(peak, m[row * S + c]);
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < S; ++c)
                    sum += sycl::exp(m[row * S + c] - peak);
                const float l = peak + sycl::log(sum);
#pragma unroll
                for (int c = 0; c < S; ++c)
                    m[row * S + c] -= l;
            }
#pragma unroll
            for (int c = 0; c < S; ++c) {
                float peak = m[c];
#pragma unroll
                for (int row = 1; row < S; ++row)
                    peak = sycl::fmax(peak, m[row * S + c]);
                float sum = 0.0f;
#pragma unroll
                for (int row = 0; row < S; ++row)
                    sum += sycl::exp(m[row * S + c] - peak);
                const float l = peak + sycl::log(sum);
#pragma unroll
                for (int row = 0; row < S; ++row)
                    m[row * S + c] -= l;
            }
        }
#pragma unroll
        for (int i = 0; i < S * S; ++i)
            mix[r * S * S + i] = sycl::exp(m[i]);
    });
}

}  // namespace

void mhc_route(sycl::queue& q, const float* z, const float* bias, float* pre, float* post, float* mix, int64_t rows,
               int64_t s, int iterations) {
    if (s == 2) return mhc_route_rows<2>(q, z, bias, pre, post, mix, rows, iterations);
    if (s == 4) return mhc_route_rows<4>(q, z, bias, pre, post, mix, rows, iterations);
    fail("sycl: mhc_route of ", s, " streams (2 or 4)");
}

void stream_mix(sycl::queue& q, const float* m, const float* x, const float* a, const float* y, float* out,
                int64_t lead, int64_t p, int64_t s, int64_t d) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(lead * p * d)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t c = i % d;
        const int64_t row = i / d;  // t * p + r
        const int64_t t = row / p;
        float acc = a != nullptr ? a[row] * y[t * d + c] : 0.0f;
        for (int64_t j = 0; j < s; ++j)
            acc += m[row * s + j] * x[(t * s + j) * d + c];
        out[i] = acc;
    });
}

// Four channels a work-item where d allows it (the arena's and a weight's memory align 16 bytes), one otherwise.
void gated_stream_read(sycl::queue& q, const float* u, const float* x, float* out, int64_t lead, int64_t s,
                       int64_t d, float scale) {
    const int64_t vec = d % 4 == 0 ? 4 : 1, lanes = d / vec;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(lead * lanes)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / lanes, c = i % lanes * vec;
        for (int64_t k = 0; k < vec; ++k) {
            float acc = 0.0f;
            for (int64_t j = 0; j < s; ++j) {
                const int64_t at = (t * s + j) * d + c + k;
                acc += x[at] / (1.0f + sycl::exp(-u[at]));
            }
            out[t * d + c + k] = acc * scale;
        }
    });
}

void gated_stream_write(sycl::queue& q, const float* r, const float* v, const float* y, float* out, int64_t lead,
                        int64_t s, int64_t d, float scale, float gain) {
    const int64_t vec = d % 4 == 0 ? 4 : 1, lanes = d / vec;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(lead * s * lanes)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t row = i / lanes, c = i % lanes * vec;  // row = t * s + j
        const float gate = gain / (1.0f + sycl::exp(-scale * v[row]));
        const float* yr = y + row / s * d + c;
        for (int64_t k = 0; k < vec; ++k)
            out[row * d + c + k] = r[row * d + c + k] + gate * yr[k];
    });
}

}  // namespace xs::sycl_be

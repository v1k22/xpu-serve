// Norms: RMSNorm by rows or along a strided axis (a map's channels at each pixel), LayerNorm, L2 clipping.

#include "backend/sycl/residual/sycl_residual.h"

#include <cstdint>

#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"

namespace xs::sycl_be {

template <typename Y>
void rms_norm(sycl::queue& q, const float* x, const float* w, const float* bias, Y* y, int64_t rows, int64_t width,
              float eps, int64_t w_rows) {
    // Rows a load divides, on memory that aligns one (the arena's, a weight's): a lane reads its elements in one
    // load and keeps them from the sum to the scaling, where a lane striding the row reads each twice, one after
    // another. A work-group is a row.
    constexpr int kLoad = 8;
    const auto aligned = [](const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    if (width % kLoad == 0 && width / kLoad <= 1024 && aligned(x, kLoad * sizeof(float)) &&
        aligned(y, kLoad * sizeof(Y)) && aligned(w, kLoad * sizeof(float)) && aligned(bias, kLoad * sizeof(float))) {
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes), [=](sycl::nd_item<1> it) {
            using Load = sycl::vec<float, kLoad>;
            const auto in_row = static_cast<int64_t>(it.get_local_id(0)) * kLoad;
            const auto at = static_cast<int64_t>(it.get_group(0)) * width + in_row;
            const Load v = *reinterpret_cast<const Load*>(x + at);
            const Load sq = v * v;
            const sycl::vec<float, 4> s4 = sq.lo() + sq.hi();
            const sycl::vec<float, 2> s2 = s4.lo() + s4.hi();
            const float sum = sycl::reduce_over_group(it.get_group(), s2[0] + s2[1], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            Load out = v * inv;
            if (w != nullptr) {
                const int64_t w_at = static_cast<int64_t>(it.get_group(0)) % w_rows * width + in_row;
                out *= *reinterpret_cast<const Load*>(w + w_at);
            }
            if (bias != nullptr) out += *reinterpret_cast<const Load*>(bias + in_row);
            *reinterpret_cast<sycl::vec<Y, kLoad>*>(y + at) = out.template convert<Y>();
        });
        return;
    }
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        const float* wr = w != nullptr ? w + r % w_rows * width : nullptr;
        Y* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = static_cast<Y>((wr != nullptr ? xr[i] * inv * wr[i] : xr[i] * inv) +
                                   (bias != nullptr ? bias[i] : 0.0f));
    });
}

// rms_norm's structure (a work-group a row, a lane's 8 values kept from the sum to the scaling) with the gate in the
// same pass: the bits of rms_norm into f32 and then act_mul. Xenithium's gated norm (gdn_rows.cpp, step 6) is one pass
// too.
template <UnaryOp Act, typename Y>
void rms_norm_gated_t(sycl::queue& q, const float* x, const float* w, const float* z, Y* y, int64_t rows, int64_t width,
                      float eps, int64_t swap_a, int64_t swap_b) {
    // row r of y (a token's head h of a b) reads x's row of the head before the swap: (h % a) b + h / a
    const int64_t heads = swap_a * swap_b;
    const auto x_row = [=](int64_t r) {
        if (heads == 0) return r;
        const int64_t h = r % heads;
        return r - h + (h % swap_a) * swap_b + h / swap_a;
    };
    constexpr int kLoad = 8;
    const auto aligned = [](const void* p, size_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    if (width % kLoad == 0 && width / kLoad <= 1024 && aligned(x, kLoad * sizeof(float)) &&
        aligned(z, kLoad * sizeof(float)) && aligned(y, kLoad * sizeof(Y)) && aligned(w, kLoad * sizeof(float))) {
        const auto lanes = static_cast<size_t>(width / kLoad);
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * lanes, lanes), [=](sycl::nd_item<1> it) {
            using Load = sycl::vec<float, kLoad>;
            const auto in_row = static_cast<int64_t>(it.get_local_id(0)) * kLoad;
            const auto at = static_cast<int64_t>(it.get_group(0)) * width + in_row;
            const int64_t row = x_row(static_cast<int64_t>(it.get_group(0)));
            const Load v = *reinterpret_cast<const Load*>(x + row * width + in_row);
            const Load sq = v * v;
            const sycl::vec<float, 4> s4 = sq.lo() + sq.hi();
            const sycl::vec<float, 2> s2 = s4.lo() + s4.hi();
            const float sum = sycl::reduce_over_group(it.get_group(), s2[0] + s2[1], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
            Load out = v * inv;
            out *= *reinterpret_cast<const Load*>(w + in_row);
            const Load g = *reinterpret_cast<const Load*>(z + at);
            Load gated;
            #pragma unroll
            for (int i = 0; i < kLoad; ++i) gated[i] = apply_unary<Act>(g[i], 0.0f, 0.0f) * out[i];
            *reinterpret_cast<sycl::vec<Y, kLoad>*>(y + at) = gated.template convert<Y>();
        });
        return;
    }
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + x_row(r) * width;
        const float* zr = z + r * width;
        Y* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = static_cast<Y>(apply_unary<Act>(zr[i], 0.0f, 0.0f) * (xr[i] * inv * w[i]));
    });
}

template <typename Y>
void rms_norm_gated(sycl::queue& q, const float* x, const float* w, const float* z, UnaryOp act, Y* y, int64_t rows,
                    int64_t width, float eps, int64_t swap_a, int64_t swap_b) {
    if (act == UnaryOp::Silu) return rms_norm_gated_t<UnaryOp::Silu>(q, x, w, z, y, rows, width, eps, swap_a, swap_b);
    rms_norm_gated_t<UnaryOp::Sigmoid>(q, x, w, z, y, rows, width, eps, swap_a, swap_b);
}

template <typename Y>
void layer_norm(sycl::queue& q, const float* x, const float* shift, const float* w, const float* b, Y* y, int64_t rows,
                int64_t width, float eps) {
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : 128);
    // no shift: a row that is always there (w), times zero
    const float* sp = shift != nullptr ? shift : w;
    const float on = shift != nullptr ? 1.0f : 0.0f;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        Y* yr = y + r * width;
        const auto lid = static_cast<int64_t>(it.get_local_id(0));
        float sum = 0.0f;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] + on * sp[i];
        const float mean =
            sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / static_cast<float>(width);
        float sq = 0.0f;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg)) {
            const float d = xr[i] + on * sp[i] - mean;
            sq += d * d;
        }
        const float var = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / static_cast<float>(width);
        const float inv = 1.0f / sycl::sqrt(var + eps);
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            yr[i] = static_cast<Y>((xr[i] + on * sp[i] - mean) * inv * w[i] + b[i]);
    });
}

template <typename Y>
void rms_norm_strided(sycl::queue& q, const float* x, const float* w, Y* y, int64_t outer, int64_t width,
                      int64_t inner, float eps) {
    // A work-item a vector, consecutive ones at consecutive inner positions: each step over the width reads and
    // writes a contiguous run across the work-items.
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(outer * inner)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t base = i / inner * width * inner + i % inner;
        const float* xv = x + base;
        float sum = 0.0f;
        for (int64_t c = 0; c < width; ++c) {
            const float v = xv[c * inner];
            sum += v * v;
        }
        const float inv = 1.0f / sycl::sqrt(sum / static_cast<float>(width) + eps);
        Y* yv = y + base;
        for (int64_t c = 0; c < width; ++c)
            yv[c * inner] = static_cast<Y>(w != nullptr ? xv[c * inner] * inv * w[c] : xv[c * inner] * inv);
    });
}

#define XS_INSTANTIATE_OUT(Y)                                                                                          \
    template void rms_norm<Y>(sycl::queue&, const float*, const float*, const float*, Y*, int64_t, int64_t, float,     \
                              int64_t);                                                                                \
    template void rms_norm_strided<Y>(sycl::queue&, const float*, const float*, Y*, int64_t, int64_t, int64_t, float); \
    template void rms_norm_gated<Y>(sycl::queue&, const float*, const float*, const float*, UnaryOp, Y*, int64_t,      \
                                    int64_t, float, int64_t, int64_t);                                                 \
    template void layer_norm<Y>(sycl::queue&, const float*, const float*, const float*, const float*, Y*, int64_t,     \
                                int64_t, float);
XS_INSTANTIATE_OUT(float)
XS_INSTANTIATE_OUT(half)
#undef XS_INSTANTIATE_OUT

void l2_clip(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width, float threshold, float eps) {
    const size_t wg = width >= 1024 ? 512 : (width >= 256 ? 256 : (width >= 128 ? 128 : (width >= 32 ? 32 : 16)));
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        float* yr = y + r * width;
        float sum = 0.0f;
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            sum += xr[i] * xr[i];
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float factor = sycl::fmin(1.0f, threshold / (sycl::sqrt(sum) + eps));
        for (int64_t i = static_cast<int64_t>(it.get_local_id(0)); i < width; i += static_cast<int64_t>(wg))
            yr[i] = xr[i] * factor;
    });
}

}  // namespace xs::sycl_be

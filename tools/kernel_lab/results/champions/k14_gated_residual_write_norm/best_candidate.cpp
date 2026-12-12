#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>

namespace {

template <int VEC, int WG, int MAXI>
void launch_impl(sycl::queue& q,
                 const float* r, const float* v, const float* y, const float* w,
                 float* r_out, sycl::half* normed,
                 int rows, int s, int d, int w_rows,
                 float scale, float gain, float eps)
{
    const size_t pairs = (size_t)rows * (size_t)s;
    const size_t nchunks = (size_t)(d / VEC);
    const int niter = (int)((nchunks + WG - 1) / WG);
    constexpr int NSG = WG / 16;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(NSG), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(pairs * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                using fvec = sycl::vec<float, VEC>;
                using hvec = sycl::vec<sycl::half, VEC>;

                const size_t g = it.get_group(0);
                const int lid = (int)it.get_local_id(0);
                const size_t t = g / (size_t)s;
                const size_t j = g % (size_t)s;

                const float vv = v[g];
                const float gate = gain / (1.0f + sycl::exp(-scale * vv));

                const float* rp = r + g * (size_t)d;
                const float* yp = y + t * (size_t)d;
                const float* wp = w + (j % (size_t)w_rows) * (size_t)d;
                float* op = r_out + g * (size_t)d;
                sycl::half* np = normed + g * (size_t)d;

                auto compute = [&](size_t c) -> fvec {
                    fvec rv = *reinterpret_cast<const fvec*>(rp + c * VEC);
                    fvec yv = *reinterpret_cast<const fvec*>(yp + c * VEC);
                    fvec x;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) x[k] = rv[k] + gate * yv[k];
                    return x;
                };

                fvec regs[MAXI];
                float sum = 0.0f;

                // Pass 1: compute, write r_out, accumulate
#pragma unroll
                for (int i = 0; i < MAXI; ++i) {
                    size_t c = (size_t)lid + (size_t)i * WG;
                    if (c < nchunks) {
                        fvec x = compute(c);
                        regs[i] = x;
                        *reinterpret_cast<fvec*>(op + c * VEC) = x;
#pragma unroll
                        for (int k = 0; k < VEC; ++k) sum += x[k] * x[k];
                    }
                }
                for (int i = MAXI; i < niter; ++i) {
                    size_t c = (size_t)lid + (size_t)i * WG;
                    if (c < nchunks) {
                        fvec x = compute(c);
                        *reinterpret_cast<fvec*>(op + c * VEC) = x;
#pragma unroll
                        for (int k = 0; k < VEC; ++k) sum += x[k] * x[k];
                    }
                }

                // Reduction
                auto sg = it.get_sub_group();
                float ssum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                if (sg.get_local_linear_id() == 0)
                    red[sg.get_group_linear_id()] = ssum;
                sycl::group_barrier(it.get_group());
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < NSG; ++i) total += red[i];

                const float inv_rms =
                    1.0f / sycl::sqrt((1.0f / (float)d) * total + eps);

                // Pass 2: normalize
#pragma unroll
                for (int i = 0; i < MAXI; ++i) {
                    size_t c = (size_t)lid + (size_t)i * WG;
                    if (c < nchunks) {
                        fvec x = regs[i];
                        fvec wv = *reinterpret_cast<const fvec*>(wp + c * VEC);
                        hvec o;
#pragma unroll
                        for (int k = 0; k < VEC; ++k)
                            o[k] = sycl::half(x[k] * inv_rms * wv[k]);
                        *reinterpret_cast<hvec*>(np + c * VEC) = o;
                    }
                }
                for (int i = MAXI; i < niter; ++i) {
                    size_t c = (size_t)lid + (size_t)i * WG;
                    if (c < nchunks) {
                        fvec x = compute(c);
                        fvec wv = *reinterpret_cast<const fvec*>(wp + c * VEC);
                        hvec o;
#pragma unroll
                        for (int k = 0; k < VEC; ++k)
                            o[k] = sycl::half(x[k] * inv_rms * wv[k]);
                        *reinterpret_cast<hvec*>(np + c * VEC) = o;
                    }
                }
            });
    });
}

template <int VEC, int MAXI>
void dispatch_wg(sycl::queue& q,
                 const float* r, const float* v, const float* y, const float* w,
                 float* ro, sycl::half* nm,
                 int rows, int s, int d, int w_rows,
                 float scale, float gain, float eps)
{
    size_t nchunks = (size_t)(d / VEC);
    if (nchunks <= 16)
        launch_impl<VEC, 16, MAXI>(q, r, v, y, w, ro, nm, rows, s, d, w_rows, scale, gain, eps);
    else if (nchunks <= 32)
        launch_impl<VEC, 32, MAXI>(q, r, v, y, w, ro, nm, rows, s, d, w_rows, scale, gain, eps);
    else if (nchunks <= 64)
        launch_impl<VEC, 64, MAXI>(q, r, v, y, w, ro, nm, rows, s, d, w_rows, scale, gain, eps);
    else if (nchunks <= 128)
        launch_impl<VEC, 128, MAXI>(q, r, v, y, w, ro, nm, rows, s, d, w_rows, scale, gain, eps);
    else
        launch_impl<VEC, 256, MAXI>(q, r, v, y, w, ro, nm, rows, s, d, w_rows, scale, gain, eps);
}

} // namespace

void launch_gated_write_norm(
    sycl::queue& q,
    const float* r,
    const float* v,
    const float* y,
    const float* w,
    float* r_out,
    sycl::half* normed,
    int rows,
    int s,
    int d,
    int w_rows,
    float scale,
    float gain,
    float eps)
{
    if (rows <= 0 || s <= 0 || d <= 0) return;
    if (w_rows <= 0) w_rows = 1;

    bool vec_ok = (d % 4 == 0) &&
                  ((reinterpret_cast<std::uintptr_t>(r) & 15) == 0) &&
                  ((reinterpret_cast<std::uintptr_t>(y) & 15) == 0) &&
                  ((reinterpret_cast<std::uintptr_t>(w) & 15) == 0) &&
                  ((reinterpret_cast<std::uintptr_t>(r_out) & 15) == 0) &&
                  ((reinterpret_cast<std::uintptr_t>(normed) & 7) == 0);

    if (vec_ok)
        dispatch_wg<4, 4>(q, r, v, y, w, r_out, normed, rows, s, d, w_rows, scale, gain, eps);
    else
        dispatch_wg<1, 8>(q, r, v, y, w, r_out, normed, rows, s, d, w_rows, scale, gain, eps);
}

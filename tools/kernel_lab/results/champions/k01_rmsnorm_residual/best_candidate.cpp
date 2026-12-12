#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

namespace rmsnorm_detail {

template <int V>
struct KernelTag {};

template <int V>
inline sycl::vec<sycl::half, V> load_half_vec(const sycl::half* p) {
    return *reinterpret_cast<const sycl::vec<sycl::half, V>*>(p);
}

template <int V>
inline void store_half_vec(sycl::half* p, const sycl::vec<sycl::half, V>& v) {
    *reinterpret_cast<sycl::vec<sycl::half, V>*>(p) = v;
}

template <int VEC>
void submit_impl(sycl::queue& q,
                 const sycl::half* x,
                 const sycl::half* residual,
                 const sycl::half* weight,
                 sycl::half* out_norm,
                 sycl::half* out_resid,
                 int rows,
                 int hidden,
                 float eps,
                 int wg_size) {
    const int nvec = hidden / VEC;

    q.submit([&](sycl::handler& h) {
        using HalfVec = sycl::vec<sycl::half, VEC>;

        // Cached fused residual values for the row, stored in SLM.
        // At most hidden = 16384 halves -> 32 KiB, within Xe2 SLM limits.
        sycl::local_accessor<HalfVec, 1> hlocal(sycl::range<1>((std::size_t)nvec), h);

        // Reduction scratch. One entry per subgroup, but sized to handle all
        // possible subgroup sizes for our work-group sizes.
        sycl::local_accessor<float, 1> red(sycl::range<1>(256), h);

        sycl::nd_range<1> ndr(
            sycl::range<1>((std::size_t)rows * (std::size_t)wg_size),
            sycl::range<1>((std::size_t)wg_size));

        h.parallel_for<KernelTag<VEC>>(ndr, [=](sycl::nd_item<1> item) {
            sycl::sub_group sg = item.get_sub_group();

            const int lid     = static_cast<int>(item.get_local_id(0));
            const int lsize   = static_cast<int>(item.get_local_range(0));
            const int row     = static_cast<int>(item.get_group(0));

            const std::size_t row_off = static_cast<std::size_t>(row) *
                                        static_cast<std::size_t>(hidden);

            const sycl::half* xr        = x        + row_off;
            const sycl::half* rr        = residual + row_off;
            sycl::half*       onr       = out_norm + row_off;
            sycl::half*       orr       = out_resid + row_off;

            float acc = 0.0f;

            // Pass 1: h = x + residual in FP32, write out_resid, accumulate h^2.
            for (int j = lid; j < nvec; j += lsize) {
                const int base = j * VEC;

                HalfVec xv = load_half_vec<VEC>(xr + base);
                HalfVec rv = load_half_vec<VEC>(rr + base);

                HalfVec hv;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const float f = static_cast<float>(xv[k]) +
                                    static_cast<float>(rv[k]);
                    hv[k] = static_cast<sycl::half>(f);
                    acc += f * f;
                }

                store_half_vec<VEC>(orr + base, hv);
                hlocal[j] = hv;
            }

            // Reduce sum(h^2) over the work-group.
            const int sg_size = static_cast<int>(sg.get_local_range()[0]);
            const int sg_lid  = lid % sg_size;
            const int sg_id   = lid / sg_size;
            const int num_sg  = lsize / sg_size;

            float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (sg_lid == 0) {
                red[sg_id] = sg_sum;
            }
            sycl::group_barrier(item.get_group());

            if (sg_id == 0) {
                float v = 0.0f;
                for (int k = sg_lid; k < num_sg; k += sg_size) {
                    v += red[k];
                }
                v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (sg_lid == 0) {
                    red[0] = v;
                }
            }
            sycl::group_barrier(item.get_group());

            const float row_sum = red[0];
            const float inv_rms =
                1.0f / sycl::sqrt(row_sum * (1.0f / static_cast<float>(hidden)) + eps);

            // Pass 2: out_norm = (h / rms) * weight, in FP32 then stored as FP16.
            for (int j = lid; j < nvec; j += lsize) {
                const int base = j * VEC;

                HalfVec hv = hlocal[j];
                HalfVec wv = load_half_vec<VEC>(weight + base);

                HalfVec ov;
                #pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const float f = static_cast<float>(hv[k]) *
                                    inv_rms *
                                    static_cast<float>(wv[k]);
                    ov[k] = static_cast<sycl::half>(f);
                }

                store_half_vec<VEC>(onr + base, ov);
            }
        });
    });
}

inline bool aligned_to(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

} // namespace rmsnorm_detail

void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps) {

    if (rows <= 0 || hidden <= 0) {
        return;
    }

    using namespace rmsnorm_detail;

    const bool a16 =
        aligned_to(x, 16) &&
        aligned_to(residual, 16) &&
        aligned_to(weight, 16) &&
        aligned_to(out_norm, 16) &&
        aligned_to(out_resid, 16);

    const bool a8 =
        aligned_to(x, 8) &&
        aligned_to(residual, 8) &&
        aligned_to(weight, 8) &&
        aligned_to(out_norm, 8) &&
        aligned_to(out_resid, 8);

    const bool a4 =
        aligned_to(x, 4) &&
        aligned_to(residual, 4) &&
        aligned_to(weight, 4) &&
        aligned_to(out_norm, 4) &&
        aligned_to(out_resid, 4);

    int vec = 1;

    // Use the widest legal vector width. Requiring at least 64 vector chunks
    // keeps very small hidden sizes from under-utilizing the work-group.
    if (a16 && (hidden % 8) == 0 && (hidden / 8) >= 64) {
        vec = 8;
    } else if (a8 && (hidden % 4) == 0 && (hidden / 4) >= 64) {
        vec = 4;
    } else if (a4 && (hidden % 2) == 0 && (hidden / 2) >= 64) {
        vec = 2;
    }

    const int nvec = hidden / vec;

    // Choose a work-group size that is a multiple of 32 (safe for native
    // Xe2 subgroup sizes 16 and 32) and covers the row in one pass when
    // possible.
    int wg_size = ((nvec + 31) / 32) * 32;
    if (wg_size < 64) {
        wg_size = 64;
    }
    if (wg_size > 256) {
        wg_size = 256;
    }

    switch (vec) {
        case 8:
            submit_impl<8>(q, x, residual, weight, out_norm, out_resid,
                           rows, hidden, eps, wg_size);
            break;
        case 4:
            submit_impl<4>(q, x, residual, weight, out_norm, out_resid,
                           rows, hidden, eps, wg_size);
            break;
        case 2:
            submit_impl<2>(q, x, residual, weight, out_norm, out_resid,
                           rows, hidden, eps, wg_size);
            break;
        default:
            submit_impl<1>(q, x, residual, weight, out_norm, out_resid,
                           rows, hidden, eps, wg_size);
            break;
    }
}

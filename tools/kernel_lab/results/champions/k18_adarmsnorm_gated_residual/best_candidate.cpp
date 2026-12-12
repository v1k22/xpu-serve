#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>

namespace {

template <int VEC>
struct alignas(4 * VEC) FV {
    float v[VEC];
};

template <int VEC>
struct alignas(2 * VEC) HV {
    sycl::half v[VEC];
};

constexpr int SG = 16;

template <int VEC, int K>
struct AdaRmsKernel {
    const float* h;
    const float* o;
    const float* gate;
    const float* scale;
    const float* shift;
    float* h_out;
    sycl::half* y;
    int width;
    float eps;
    sycl::local_accessor<float, 1> slm;

    static constexpr bool PRE = (K <= 4);

    inline void compute(int64_t base, int idx, float (&v)[VEC], bool store) const {
        const int64_t off = base + (int64_t)idx * VEC;
        const int c = idx * VEC;
        FV<VEC> hv = *reinterpret_cast<const FV<VEC>*>(h + off);
        FV<VEC> ov = *reinterpret_cast<const FV<VEC>*>(o + off);
        FV<VEC> gv = *reinterpret_cast<const FV<VEC>*>(gate + c);
        FV<VEC> r;
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            r.v[j] = hv.v[j] + ov.v[j] * gv.v[j];
            v[j] = r.v[j];
        }
        if (store) *reinterpret_cast<FV<VEC>*>(h_out + off) = r;
    }

    inline void finish_regs(int64_t base, int idx, const float (&v)[VEC],
                            const float (&sc)[VEC], const float (&sh)[VEC],
                            float rstd) const {
        const int64_t off = base + (int64_t)idx * VEC;
        HV<VEC> out;
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            float r = (v[j] * rstd) * (1.0f + sc[j]) + sh[j];
            out.v[j] = sycl::half(r);
        }
        *reinterpret_cast<HV<VEC>*>(y + off) = out;
    }

    inline void finish(int64_t base, int idx, const float (&v)[VEC], float rstd) const {
        const int c = idx * VEC;
        FV<VEC> sc = *reinterpret_cast<const FV<VEC>*>(scale + c);
        FV<VEC> sh = *reinterpret_cast<const FV<VEC>*>(shift + c);
        finish_regs(base, idx, v, sc.v, sh.v, rstd);
    }

    [[sycl::reqd_sub_group_size(SG)]]
    void operator()(sycl::nd_item<1> it) const {
        const int row = (int)it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        const int wg = (int)it.get_local_range(0);
        const int nvec = width / VEC;
        const int64_t base = (int64_t)row * width;

        float cache[K][VEC];
        float scr[PRE ? K : 1][VEC];
        float shr[PRE ? K : 1][VEC];
        float ss = 0.f;

#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int idx = lid + k * wg;
            if (idx < nvec) {
                compute(base, idx, cache[k], true);
                if constexpr (PRE) {
                    const int c = idx * VEC;
                    FV<VEC> sc = *reinterpret_cast<const FV<VEC>*>(scale + c);
                    FV<VEC> sh = *reinterpret_cast<const FV<VEC>*>(shift + c);
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        scr[k][j] = sc.v[j];
                        shr[k][j] = sh.v[j];
                    }
                }
#pragma unroll
                for (int j = 0; j < VEC; ++j) ss += cache[k][j] * cache[k][j];
            } else {
#pragma unroll
                for (int j = 0; j < VEC; ++j) cache[k][j] = 0.f;
                if constexpr (PRE) {
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        scr[k][j] = 0.f;
                        shr[k][j] = 0.f;
                    }
                }
            }
        }
        for (int idx = lid + K * wg; idx < nvec; idx += wg) {
            float v[VEC];
            compute(base, idx, v, true);
#pragma unroll
            for (int j = 0; j < VEC; ++j) ss += v[j] * v[j];
        }

        auto sg = it.get_sub_group();
        float s = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
        const int sgid = (int)sg.get_group_linear_id();
        const int nsg = (int)sg.get_group_linear_range();
        if (sg.get_local_linear_id() == 0) slm[sgid] = s;
        sycl::group_barrier(it.get_group());
        float total = 0.f;
        for (int i = 0; i < nsg; ++i) total += slm[i];

        float rstd = 1.0f / sycl::sqrt(total / (float)width + eps);

#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int idx = lid + k * wg;
            if (idx < nvec) {
                if constexpr (PRE)
                    finish_regs(base, idx, cache[k], scr[k], shr[k], rstd);
                else
                    finish(base, idx, cache[k], rstd);
            }
        }
        for (int idx = lid + K * wg; idx < nvec; idx += wg) {
            float v[VEC];
            compute(base, idx, v, false);
            finish(base, idx, v, rstd);
        }
    }
};

inline bool aligned(const void* p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) % a) == 0;
}

template <int VEC, int K>
void launch_k(sycl::queue& q, const float* h, const float* o, const float* gate,
              const float* scale, const float* shift, float* h_out, sycl::half* y,
              int rows, int width, float eps, int wg) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(32), cgh);
        AdaRmsKernel<VEC, K> k{h, o, gate, scale, shift, h_out, y, width, eps, slm};
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)rows * wg), sycl::range<1>(wg)), k);
    });
}

template <int VEC>
void run(sycl::queue& q, const float* h, const float* o, const float* gate,
         const float* scale, const float* shift, float* h_out, sycl::half* y,
         int rows, int width, float eps) {
    const int nvec = width / VEC;
    // Target ~4 vectors per work-item, rounded to a multiple of the sub-group size.
    int wg = ((nvec + 3) / 4 + SG - 1) / SG * SG;
    if (wg > 256) wg = 256;
    if (wg < SG) wg = SG;
    const int need = (nvec + wg - 1) / wg;
    if (need <= 1)
        launch_k<VEC, 1>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, wg);
    else if (need <= 2)
        launch_k<VEC, 2>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, wg);
    else if (need <= 4)
        launch_k<VEC, 4>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, wg);
    else if (need <= 8)
        launch_k<VEC, 8>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, wg);
    else
        launch_k<VEC, 12>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps, wg);
}

}  // namespace

void launch_adarmsnorm_gated_residual(
    sycl::queue& q,
    const float* h,
    const float* o,
    const float* gate,
    const float* scale,
    const float* shift,
    float* h_out,
    sycl::half* y,
    int rows,
    int width,
    float eps) {
    if (rows <= 0 || width <= 0) return;
    bool v4 = (width % 4 == 0) && aligned(h, 16) && aligned(o, 16) &&
              aligned(gate, 16) && aligned(scale, 16) && aligned(shift, 16) &&
              aligned(h_out, 16) && aligned(y, 8);
    bool v2 = (width % 2 == 0) && aligned(h, 8) && aligned(o, 8) &&
              aligned(gate, 8) && aligned(scale, 8) && aligned(shift, 8) &&
              aligned(h_out, 8) && aligned(y, 4);
    if (v4)
        run<4>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps);
    else if (v2)
        run<2>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps);
    else
        run<1>(q, h, o, gate, scale, shift, h_out, y, rows, width, eps);
}

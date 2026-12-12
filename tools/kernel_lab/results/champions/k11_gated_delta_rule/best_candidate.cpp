#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

void launch_gated_delta(
    sycl::queue& q,
    const float* qp,
    const float* kp,
    const float* vp,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    float* out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float qk_l2norm_eps) {
    constexpr int R = 16;   // rows per work-item
    constexpr int C = 16;   // columns per work-group (sub-group size)
    const int P = (Dk + R - 1) / R;
    const int nCB = (Dv + C - 1) / C;
    const int grp = Hv / Hk;
    const int WG = C * P;
    const size_t nwg = (size_t)Hv * nCB;
    const bool l2 = qk_l2norm_eps > 0.0f;
    const float eps = qk_l2norm_eps;
    const float qscale = 1.0f / std::sqrt((float)Dk);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kvb(sycl::range<1>(C * 16), h);
        sycl::local_accessor<float, 1> ob(sycl::range<1>(C * 16), h);
        sycl::local_accessor<float, 1> nb(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(nwg * (size_t)WG, (size_t)WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = (int)it.get_local_id(0);
                const int lane = lid & 15;
                const int p = lid >> 4;
                const int wg = (int)it.get_group(0);
                const int hv = wg / nCB;
                const int cb = wg % nCB;
                const int kh = hv / grp;
                const int j = cb * C + lane;
                const bool jv = j < Dv;
                const int row0 = p * R;

                float S[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int i = row0 + r;
                    S[r] = (i < Dk && jv)
                               ? state_in[((int64_t)hv * Dk + i) * Dv + j]
                               : 0.0f;
                }

                for (int t = 0; t < T; ++t) {
                    const float* kt = kp + ((int64_t)t * Hk + kh) * Dk;
                    const float* qt = qp + ((int64_t)t * Hk + kh) * Dk;
                    float kr[R], qr[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int i = row0 + r;
                        kr[r] = (i < Dk) ? kt[i] : 0.0f;
                        qr[r] = (i < Dk) ? qt[i] : 0.0f;
                    }
                    const float decay = sycl::exp(g[(int64_t)t * Hv + hv]);
                    const float b = beta[(int64_t)t * Hv + hv];
                    const float vj =
                        jv ? vp[((int64_t)t * Hv + hv) * Dv + j] : 0.0f;

                    float kvp = 0.f, ksq = 0.f, qsq = 0.f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        S[r] *= decay;
                        kvp += S[r] * kr[r];
                        ksq += kr[r] * kr[r];
                        qsq += qr[r] * qr[r];
                    }
                    float kv = kvp;
                    if (P > 1) {
                        kvb[lid] = kvp;
                        if (lane == 0) {
                            nb[p * 2] = ksq;
                            nb[p * 2 + 1] = qsq;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        kv = 0.f;
                        ksq = 0.f;
                        qsq = 0.f;
                        for (int pp = 0; pp < P; ++pp) {
                            kv += kvb[pp * 16 + lane];
                            ksq += nb[pp * 2];
                            qsq += nb[pp * 2 + 1];
                        }
                    }
                    float invk = 1.0f, invq = qscale;
                    if (l2) {
                        invk = 1.0f / sycl::sqrt(ksq + eps);
                        invq = qscale / sycl::sqrt(qsq + eps);
                    }
                    const float delta = b * (vj - kv * invk);
                    float op = 0.f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        S[r] += (kr[r] * invk) * delta;
                        op += S[r] * qr[r];
                    }
                    float o = op;
                    if (P > 1) {
                        ob[lid] = op;
                        it.barrier(sycl::access::fence_space::local_space);
                        if (p == 0) {
                            o = 0.f;
                            for (int pp = 0; pp < P; ++pp) o += ob[pp * 16 + lane];
                        }
                    }
                    if (p == 0 && jv) {
                        out[((int64_t)t * Hv + hv) * Dv + j] = o * invq;
                    }
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int i = row0 + r;
                    if (i < Dk && jv)
                        state_out[((int64_t)hv * Dk + i) * Dv + j] = S[r];
                }
            });
    });
}

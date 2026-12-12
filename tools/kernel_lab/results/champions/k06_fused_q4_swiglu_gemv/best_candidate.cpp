#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {

template <int M, bool AFF>
void run_kernel(sycl::queue& q,
                const float* x,
                const uint8_t* g_codes, const sycl::half* g_scales, const sycl::half* g_biases,
                const uint8_t* u_codes, const sycl::half* u_scales, const sycl::half* u_biases,
                float* y, int N, int K, int group) {
    constexpr int SG = 16;
    constexpr int WG_SG = 8;
    constexpr int WG = SG * WG_SG;
    const int nsg = (N + 1) / 2;
    const int nwg = (nsg + WG_SG - 1) / WG_SG;
    const size_t global = (size_t)nwg * WG;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                sycl::sub_group sg = it.get_sub_group();
                const int lane = (int)sg.get_local_id()[0];
                const int sgid = (int)(it.get_global_id(0) / SG);
                if (sgid >= nsg) return;  // uniform per sub-group

                const int n0 = sgid * 2;
                const int n1 = n0 + 1;
                const bool v1 = n1 < N;
                const int rows[2] = {n0, v1 ? n1 : n0};

                const int nchunks = K / 32;
                const size_t kb = (size_t)K / 2;      // bytes per row
                const size_t kg = (size_t)K / group;  // groups per row

                const sycl::uint4* cp[4];
                const sycl::half* sp[4];
                const sycl::half* bp[4];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const size_t row = (size_t)rows[r];
                    cp[r * 2 + 0] = reinterpret_cast<const sycl::uint4*>(g_codes + row * kb);
                    cp[r * 2 + 1] = reinterpret_cast<const sycl::uint4*>(u_codes + row * kb);
                    sp[r * 2 + 0] = g_scales + row * kg;
                    sp[r * 2 + 1] = u_scales + row * kg;
                    if constexpr (AFF) {
                        bp[r * 2 + 0] = g_biases + row * kg;
                        bp[r * 2 + 1] = u_biases + row * kg;
                    } else {
                        bp[r * 2 + 0] = nullptr;
                        bp[r * 2 + 1] = nullptr;
                    }
                }

                float acc[M][4];
                #pragma unroll
                for (int m = 0; m < M; ++m)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[m][j] = 0.f;

                for (int c = lane; c < nchunks; c += SG) {
                    const int gi = (c * 32) / group;
                    uint32_t w[4][4];
                    float s[4], b[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sycl::uint4 v = cp[j][c];
                        w[j][0] = v.x(); w[j][1] = v.y(); w[j][2] = v.z(); w[j][3] = v.w();
                        s[j] = (float)sp[j][gi];
                        if constexpr (AFF) b[j] = (float)bp[j][gi];
                        else b[j] = -8.0f * s[j];
                    }

                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const sycl::float4* xp =
                            reinterpret_cast<const sycl::float4*>(x + (size_t)m * K + (size_t)c * 32);
                        float xv[32];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            sycl::float4 t = xp[i];
                            xv[4 * i + 0] = t.x();
                            xv[4 * i + 1] = t.y();
                            xv[4 * i + 2] = t.z();
                            xv[4 * i + 3] = t.w();
                        }
                        float sx = 0.f;
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) sx += xv[i];

                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float d = 0.f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t wd = w[j][i];
                                #pragma unroll
                                for (int t = 0; t < 8; ++t) {
                                    float q4 = (float)((wd >> (4 * t)) & 0xFu);
                                    d += q4 * xv[8 * i + t];
                                }
                            }
                            acc[m][j] += s[j] * d + b[j] * sx;
                        }
                    }
                }

                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    float r[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        r[j] = sycl::reduce_over_group(sg, acc[m][j], sycl::plus<float>());
                    if (lane == 0) {
                        {
                            float g = r[0], u = r[1];
                            y[(size_t)m * N + n0] = g / (1.0f + sycl::exp(-g)) * u;
                        }
                        if (v1) {
                            float g = r[2], u = r[3];
                            y[(size_t)m * N + n1] = g / (1.0f + sycl::exp(-g)) * u;
                        }
                    }
                }
            });
    });
}

template <bool AFF>
void dispatch_m(sycl::queue& q, const float* x,
                const uint8_t* gc, const sycl::half* gs, const sycl::half* gb,
                const uint8_t* uc, const sycl::half* us, const sycl::half* ub,
                float* y, int M, int N, int K, int group) {
    switch (M) {
        case 1: run_kernel<1, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 2: run_kernel<2, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 3: run_kernel<3, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 4: run_kernel<4, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 5: run_kernel<5, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 6: run_kernel<6, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        case 7: run_kernel<7, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
        default: run_kernel<8, AFF>(q, x, gc, gs, gb, uc, us, ub, y, N, K, group); break;
    }
}

}  // namespace

void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    if (M < 1 || N < 1 || K < 1) return;
    const bool aff = (g_biases != nullptr) && (u_biases != nullptr);
    if (aff)
        dispatch_m<true>(q, x, g_codes, g_scales, g_biases, u_codes, u_scales, u_biases, y, M, N, K, group);
    else
        dispatch_m<false>(q, x, g_codes, g_scales, g_biases, u_codes, u_scales, u_biases, y, M, N, K, group);
}

#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {

template <int DL>
void run_fa(sycl::queue& q, const sycl::half* Q, const sycl::half* K,
            const sycl::half* V, float* Out, int T, int N, int Hq, int Hkv,
            int D, float scale, bool causal) {
    constexpr int DP = DL * 4;      // padded head dim
    constexpr int BQ = 32;          // query rows per work-group
    constexpr int BK = 32;          // keys per tile
    constexpr int WG = BQ * 4;      // 4 lanes per row
    constexpr int JB = 16;          // keys per inner chunk
    constexpr int NC = DL / 4;      // float4 chunks per lane

    const int nqb = (T + BQ - 1) / BQ;
    const int group = Hq / Hkv;
    const float qscale = scale * 1.44269504088896340736f;
    const size_t total = (size_t)nqb * (size_t)Hq * WG;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> Ks(sycl::range<1>(BK * DP), cgh);
        sycl::local_accessor<float, 1> Vs(sycl::range<1>(BK * DP), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int lid = (int)it.get_local_id(0);
                const int g = (int)it.get_group(0);
                const int row = lid >> 2;
                const int lane = lid & 3;
                const int qb = nqb - 1 - g / Hq;
                const int hh = g % Hq;
                const int kh = hh / group;
                const int t = qb * BQ + row;
                const bool valid = t < T;
                const int k_end = valid ? (causal ? (N - T + t + 1) : N) : 0;
                int kmax;
                if (causal) {
                    int lastq = std::min(qb * BQ + BQ, T);
                    kmax = std::min(N, N - T + lastq);
                } else {
                    kmax = N;
                }
                const int sg_kend =
                    sycl::reduce_over_group(sg, k_end, sycl::maximum<int>());

                float qv[DL];
                float acc[DL];
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = c * 16 + lane * 4 + i;
                        float v = 0.f;
                        if (valid && d < D)
                            v = (float)Q[((size_t)t * Hq + hh) * D + d] * qscale;
                        qv[c * 4 + i] = v;
                        acc[c * 4 + i] = 0.f;
                    }
                }
                float m = -1e30f;
                float l = 0.f;

                float* Kp = Ks.get_multi_ptr<sycl::access::decorated::no>().get_raw();
                float* Vp = Vs.get_multi_ptr<sycl::access::decorated::no>().get_raw();
                const sycl::float4* K4 = reinterpret_cast<const sycl::float4*>(Kp);
                const sycl::float4* V4 = reinterpret_cast<const sycl::float4*>(Vp);

                for (int kb = 0; kb < kmax; kb += BK) {
                    // cooperative load
                    for (int idx = lid; idx < BK * (DP / 4); idx += WG) {
                        int kr = idx / (DP / 4);
                        int d0 = (idx % (DP / 4)) * 4;
                        int key = kb + kr;
                        float kk[4] = {0.f, 0.f, 0.f, 0.f};
                        float vv[4] = {0.f, 0.f, 0.f, 0.f};
                        if (key < N) {
                            size_t base = ((size_t)key * Hkv + kh) * D;
                            if ((D & 3) == 0) {
                                if (d0 < D) {
                                    sycl::vec<sycl::half, 4> kh4 =
                                        *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(K + base + d0);
                                    sycl::vec<sycl::half, 4> vh4 =
                                        *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(V + base + d0);
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        kk[i] = (float)kh4[i];
                                        vv[i] = (float)vh4[i];
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (d0 + i < D) {
                                        kk[i] = (float)K[base + d0 + i];
                                        vv[i] = (float)V[base + d0 + i];
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            Kp[kr * DP + d0 + i] = kk[i];
                            Vp[kr * DP + d0 + i] = vv[i];
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int jb = 0; jb < BK; jb += JB) {
                        if (kb + jb >= sg_kend) break;  // sub-group uniform
                        float s[JB];
                        #pragma unroll
                        for (int j = 0; j < JB; ++j) {
                            float a = 0.f;
                            #pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                sycl::float4 kv = K4[((jb + j) * DP + c * 16 + lane * 4) >> 2];
                                a += qv[c * 4 + 0] * kv.x();
                                a += qv[c * 4 + 1] * kv.y();
                                a += qv[c * 4 + 2] * kv.z();
                                a += qv[c * 4 + 3] * kv.w();
                            }
                            s[j] = a;
                        }
                        #pragma unroll
                        for (int j = 0; j < JB; ++j) {
                            s[j] += sycl::permute_group_by_xor(sg, s[j], 1);
                            s[j] += sycl::permute_group_by_xor(sg, s[j], 2);
                        }
                        float bmax = -1e30f;
                        #pragma unroll
                        for (int j = 0; j < JB; ++j) {
                            bool ok = (kb + jb + j) < k_end;
                            s[j] = ok ? s[j] : -1e30f;
                            bmax = sycl::fmax(bmax, s[j]);
                        }
                        float mn = sycl::fmax(m, bmax);
                        float alpha = sycl::native::exp2(m - mn);
                        m = mn;
                        l *= alpha;
                        #pragma unroll
                        for (int i = 0; i < DL; ++i) acc[i] *= alpha;
                        #pragma unroll
                        for (int j = 0; j < JB; ++j) {
                            bool ok = (kb + jb + j) < k_end;
                            float p = ok ? sycl::native::exp2(s[j] - mn) : 0.f;
                            l += p;
                            #pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                sycl::float4 vv = V4[((jb + j) * DP + c * 16 + lane * 4) >> 2];
                                acc[c * 4 + 0] += p * vv.x();
                                acc[c * 4 + 1] += p * vv.y();
                                acc[c * 4 + 2] += p * vv.z();
                                acc[c * 4 + 3] += p * vv.w();
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (valid) {
                    float inv = (l > 0.f) ? 1.0f / l : 0.f;
                    float* o = Out + ((size_t)t * Hq + hh) * D;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int d = c * 16 + lane * 4 + i;
                            if (d < D) o[d] = acc[c * 4 + i] * inv;
                        }
                    }
                }
            });
    });
}

}  // namespace

void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal) {
    if (D <= 64) {
        run_fa<16>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    } else {
        run_fa<32>(q, Q, K, V, Out, T, N, Hq, Hkv, D, scale, causal);
    }
}

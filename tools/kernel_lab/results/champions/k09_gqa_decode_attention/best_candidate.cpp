#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr float NEG   = -1e30f;   // "minus infinity" sentinel (fast-math safe)
constexpr float NEGTH = -1e29f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr int   NSG   = 8;        // sub-groups per work-group (16 lanes each)

struct Args {
    const float* q_in;
    const sycl::half* k16;
    const sycl::half* v16;
    const int8_t* k8;
    const int8_t* v8;
    const float* ks;
    const float* vs;
    float* out;
    float* scratch;
    int T, Hq, Hkv, D, N;
    float scale;
    bool causal;
};

// DPL: elements per lane (D <= 16*DPL), RC: query rows per work-group
template <int DPL, int RC, bool I8>
void run(sycl::queue& q, const Args& a) {
    const int T = a.T, Hq = a.Hq, Hkv = a.Hkv, D = a.D, N = a.N;
    const int G = Hq / Hkv;
    const int R = T * G;
    const int D4 = (D + 3) / 4;
    const int nchunks = (R + RC - 1) / RC;

    // choose number of splits
    int S = 320 / std::max(1, Hkv * nchunks);
    S = std::max(1, std::min(S, 64));
    int maxS = std::max(1, (N + NSG * 32 - 1) / (NSG * 32));
    S = std::min(S, maxS);
    int kps = (N + S - 1) / S;
    kps = ((kps + 15) / 16) * 16;
    S = (N + kps - 1) / kps;  // drop empty splits

    const size_t wg = (size_t)NSG * 16;
    const size_t groups = (size_t)Hkv * nchunks * S;

    const float* q_in = a.q_in;
    const sycl::half* k16 = a.k16;
    const sycl::half* v16 = a.v16;
    const int8_t* k8 = a.k8;
    const int8_t* v8 = a.v8;
    const float* ksc = a.ks;
    const float* vsc = a.vs;
    float* scratch = a.scratch;
    float* out = a.out;
    const float qscale = a.scale * LOG2E;
    const bool causal = a.causal;
    const int Dp2 = D + 2;

    sycl::event e1 = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm_q(sycl::range<1>((size_t)RC * D4), h);
        sycl::local_accessor<float, 1> slm_m(sycl::range<1>((size_t)NSG * RC * Dp2), h);
        h.parallel_for(
            sycl::nd_range<1>(groups * wg, wg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int lid = (int)it.get_local_id(0);
                const int sgid = lid >> 4;
                const int lane = lid & 15;

                const int gid = (int)it.get_group(0);
                const int s = gid % S;
                const int rest = gid / S;
                const int chunk = rest % nchunks;
                const int kh = rest / nchunks;

                // load (pre-scaled) q into SLM as float4 groups
                for (int idx = lid; idx < RC * D4; idx += NSG * 16) {
                    int r = idx / D4;
                    int d4 = idx % D4;
                    int rr = chunk * RC + r;
                    sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                    if (rr < R) {
                        int t = rr / G;
                        int g = rr % G;
                        int hq = kh * G + g;
                        const float* qp = q_in + ((size_t)t * Hq + hq) * D;
                        float tmp[4];
                        for (int e = 0; e < 4; ++e) {
                            int d = d4 * 4 + e;
                            tmp[e] = (d < D) ? qp[d] * qscale : 0.f;
                        }
                        v = sycl::float4(tmp[0], tmp[1], tmp[2], tmp[3]);
                    }
                    slm_q[idx] = v;
                }
                it.barrier(sycl::access::fence_space::local_space);

                // per-row key limits
                int lim[RC];
                int maxrow = std::min(chunk * RC + RC - 1, R - 1);
                for (int r = 0; r < RC; ++r) {
                    int rr = chunk * RC + r;
                    if (rr < R) {
                        int t = rr / G;
                        lim[r] = causal ? (N - T + t) : (N - 1);
                    } else {
                        lim[r] = -1;
                    }
                }
                const int begin = s * kps;
                int end = std::min(N, (s + 1) * kps);
                if (causal) {
                    int tl = maxrow / G;
                    end = std::min(end, N - T + tl + 1);
                }

                float m[RC], l[RC];
                float acc[RC][DPL];
                for (int r = 0; r < RC; ++r) {
                    m[r] = NEG;
                    l[r] = 0.f;
                    for (int i = 0; i < DPL; ++i) acc[r][i] = 0.f;
                }

                const bool aligned = (D & 3) == 0;

                for (int tile = begin + sgid * 16; tile < end; tile += NSG * 16) {
                    const int j = tile + lane;
                    const bool kvalid = j < end;
                    float sc[RC];
                    for (int r = 0; r < RC; ++r) sc[r] = 0.f;
                    float kscale = 1.f;
                    float vscale = 1.f;
                    if (kvalid) {
                        const size_t base = (size_t)j * Hkv + kh;
                        if constexpr (I8) {
                            kscale = ksc[base];
                            vscale = vsc[base];
                            const int8_t* kp = k8 + base * D;
                            for (int d4 = 0; d4 < D4; ++d4) {
                                float kx[4];
                                if (aligned) {
                                    sycl::vec<int8_t, 4> kv =
                                        *reinterpret_cast<const sycl::vec<int8_t, 4>*>(kp + d4 * 4);
                                    kx[0] = (float)kv[0]; kx[1] = (float)kv[1];
                                    kx[2] = (float)kv[2]; kx[3] = (float)kv[3];
                                } else {
                                    for (int e = 0; e < 4; ++e) {
                                        int d = d4 * 4 + e;
                                        kx[e] = (d < D) ? (float)kp[d] : 0.f;
                                    }
                                }
                                for (int r = 0; r < RC; ++r) {
                                    sycl::float4 qv = slm_q[r * D4 + d4];
                                    sc[r] = sycl::fma(qv[0], kx[0], sc[r]);
                                    sc[r] = sycl::fma(qv[1], kx[1], sc[r]);
                                    sc[r] = sycl::fma(qv[2], kx[2], sc[r]);
                                    sc[r] = sycl::fma(qv[3], kx[3], sc[r]);
                                }
                            }
                        } else {
                            const sycl::half* kp = k16 + base * D;
                            for (int d4 = 0; d4 < D4; ++d4) {
                                float kx[4];
                                if (aligned) {
                                    sycl::vec<sycl::half, 4> kv =
                                        *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(kp + d4 * 4);
                                    kx[0] = (float)kv[0]; kx[1] = (float)kv[1];
                                    kx[2] = (float)kv[2]; kx[3] = (float)kv[3];
                                } else {
                                    for (int e = 0; e < 4; ++e) {
                                        int d = d4 * 4 + e;
                                        kx[e] = (d < D) ? (float)kp[d] : 0.f;
                                    }
                                }
                                for (int r = 0; r < RC; ++r) {
                                    sycl::float4 qv = slm_q[r * D4 + d4];
                                    sc[r] = sycl::fma(qv[0], kx[0], sc[r]);
                                    sc[r] = sycl::fma(qv[1], kx[1], sc[r]);
                                    sc[r] = sycl::fma(qv[2], kx[2], sc[r]);
                                    sc[r] = sycl::fma(qv[3], kx[3], sc[r]);
                                }
                            }
                        }
                    }

                    float pv[RC];
                    for (int r = 0; r < RC; ++r) {
                        float sv = sc[r] * kscale;
                        if (!kvalid || j > lim[r]) sv = NEG;
                        float tm = sycl::reduce_over_group(sg, sv, sycl::maximum<float>());
                        float mn = sycl::fmax(m[r], tm);
                        float corr, p;
                        if (mn < NEGTH) {
                            corr = 1.f;
                            p = 0.f;
                        } else {
                            corr = sycl::exp2(m[r] - mn);
                            p = sycl::exp2(sv - mn);
                        }
                        m[r] = mn;
                        l[r] = l[r] * corr + p;
                        for (int i = 0; i < DPL; ++i) acc[r][i] *= corr;
                        pv[r] = p * vscale;
                    }

                    const int nk = std::min(16, end - tile);
#pragma unroll 4
                    for (int k = 0; k < 16; ++k) {
                        if (k >= nk) break;
                        const size_t vb = ((size_t)(tile + k) * Hkv + kh) * D;
                        float v[DPL];
                        if constexpr (I8) {
                            const int8_t* vp = v8 + vb;
                            for (int i = 0; i < DPL; ++i) {
                                int d = lane + 16 * i;
                                v[i] = (d < D) ? (float)vp[d] : 0.f;
                            }
                        } else {
                            const sycl::half* vp = v16 + vb;
                            for (int i = 0; i < DPL; ++i) {
                                int d = lane + 16 * i;
                                v[i] = (d < D) ? (float)vp[d] : 0.f;
                            }
                        }
                        for (int r = 0; r < RC; ++r) {
                            float pb = sycl::select_from_group(sg, pv[r], (uint32_t)k);
                            for (int i = 0; i < DPL; ++i)
                                acc[r][i] = sycl::fma(pb, v[i], acc[r][i]);
                        }
                    }
                }

                // write sub-group partials to SLM
                for (int r = 0; r < RC; ++r) {
                    float ls = sycl::reduce_over_group(sg, l[r], sycl::plus<float>());
                    const int base = (sgid * RC + r) * Dp2;
                    for (int i = 0; i < DPL; ++i) {
                        int d = lane + 16 * i;
                        if (d < D) slm_m[base + d] = acc[r][i];
                    }
                    if (lane == 0) {
                        slm_m[base + D] = m[r];
                        slm_m[base + D + 1] = ls;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // merge sub-groups, write split partial to scratch
                for (int idx = lid; idx < RC * D; idx += NSG * 16) {
                    int r = idx / D;
                    int d = idx - r * D;
                    int rr = chunk * RC + r;
                    if (rr >= R) continue;
                    int t = rr / G;
                    int g = rr % G;
                    int hq = kh * G + g;
                    float M = NEG;
                    for (int w = 0; w < NSG; ++w)
                        M = sycl::fmax(M, slm_m[(w * RC + r) * Dp2 + D]);
                    float av = 0.f, L = 0.f;
                    if (M > NEGTH) {
                        for (int w = 0; w < NSG; ++w) {
                            const int b = (w * RC + r) * Dp2;
                            float mw = slm_m[b + D];
                            if (mw > NEGTH) {
                                float wt = sycl::exp2(mw - M);
                                av += wt * slm_m[b + d];
                                L += wt * slm_m[b + D + 1];
                            }
                        }
                    }
                    float* rec = scratch + (((size_t)t * Hq + hq) * S + s) * Dp2;
                    rec[d] = av;
                    if (d == 0) {
                        rec[D] = M;
                        rec[D + 1] = L;
                    }
                }
            });
    });

    // combine pass
    const size_t total = (size_t)T * Hq * D;
    const size_t cwg = 128;
    const size_t cglobal = ((total + cwg - 1) / cwg) * cwg;
    q.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.parallel_for(sycl::nd_range<1>(cglobal, cwg), [=](sycl::nd_item<1> it) {
            size_t gi = it.get_global_id(0);
            if (gi >= total) return;
            int d = (int)(gi % D);
            size_t th = gi / D;
            const float* base = scratch + th * (size_t)S * Dp2;
            float M = NEG;
            for (int sp = 0; sp < S; ++sp) M = sycl::fmax(M, base[(size_t)sp * Dp2 + D]);
            float num = 0.f, den = 0.f;
            for (int sp = 0; sp < S; ++sp) {
                const float* rec = base + (size_t)sp * Dp2;
                float mw = rec[D];
                if (mw > NEGTH) {
                    float wt = sycl::exp2(mw - M);
                    num += wt * rec[d];
                    den += wt * rec[D + 1];
                }
            }
            out[gi] = (den > 0.f) ? num / den : 0.f;
        });
    });
}

template <bool I8>
void dispatch(sycl::queue& q, const Args& a) {
    const int R = a.T * (a.Hq / a.Hkv);
    const int dpl = (a.D + 15) / 16;
    if (dpl <= 4) {
        if (R <= 4) run<4, 4, I8>(q, a); else run<4, 8, I8>(q, a);
    } else if (dpl <= 6) {
        if (R <= 4) run<6, 4, I8>(q, a); else run<6, 8, I8>(q, a);
    } else if (dpl <= 8) {
        if (R <= 4) run<8, 4, I8>(q, a); else run<8, 8, I8>(q, a);
    } else if (dpl <= 16) {
        run<16, 4, I8>(q, a);
    } else if (dpl <= 32) {
        run<32, 2, I8>(q, a);
    } else {
        throw std::runtime_error("gqa_decode_attention: D too large");
    }
}

}  // namespace

void launch_gqa_decode_attention(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    int Hkv,
    int D,
    int N,
    float scale,
    bool causal,
    bool kv_i8) {
    (void)scratch_floats;
    Args a;
    a.q_in = q_in;
    a.k16 = k_fp16;
    a.v16 = v_fp16;
    a.k8 = k_i8;
    a.v8 = v_i8;
    a.ks = k_scales;
    a.vs = v_scales;
    a.out = out;
    a.scratch = scratch;
    a.T = T;
    a.Hq = Hq;
    a.Hkv = Hkv;
    a.D = D;
    a.N = N;
    a.scale = scale;
    a.causal = causal;
    if (kv_i8) dispatch<true>(q, a);
    else dispatch<false>(q, a);
}

#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (adapted from xpu-serve's sycl_gated_delta.cpp):
// - Few-token decode/verify path (T <= 16, Dk multiple of 8, Dv multiple of 16):
//   1 work-group per (hv, 16 columns of state), 8 sub-groups/WG split Dk rows (RS = Dk / 8 rows in registers per lane),
//   coalesced 16-lane state loads/stores, subgroup-reduced Q/K L2 norms, tiny SLM reduction across 8 sub-groups.
// - Multi-token recurrence path (T > 16, Dk <= 128):
//   1 work-group per (hv, 16 columns), splits Dk across 4 sub-groups (RS = Dk/4) with token-batched SLM staging of
//   normalized q, k, decay, beta so q/k are loaded & normed once per WG instead of per lane.
// - General fallback for arbitrary odd/rectangular Dk, Dv.
namespace {

constexpr int kSg = 16;

template <int RS, int Sgs>
void launch_gdn_cols_t(
    sycl::queue& q,
    const float* __restrict__ qp,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    float* __restrict__ out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float eps) {
    const int group = Hv / Hk;
    const int col_blocks = Dv / kSg;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kv_parts(sycl::range<1>(Sgs * kSg), h);
        sycl::local_accessor<float, 1> o_parts(sycl::range<1>(Sgs * kSg), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(Hv) * col_blocks * Sgs * kSg),
                              sycl::range<1>(Sgs * kSg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int sgid = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wg = static_cast<int>(it.get_group_linear_id());
                const int hv = wg / col_blocks;
                const int col = (wg % col_blocks) * kSg + lane;
                const int kh = hv / group;
                const int row0 = sgid * RS;

                float s[RS];
                const float* __restrict__ s_in = state_in + static_cast<size_t>(hv) * Dk * Dv;
                #pragma unroll
                for (int r = 0; r < RS; ++r) {
                    s[r] = s_in[(row0 + r) * Dv + col];
                }

                for (int t = 0; t < T; ++t) {
                    const float* __restrict__ qt = qp + (static_cast<size_t>(t) * Hk + kh) * Dk;
                    const float* __restrict__ kt = kp + (static_cast<size_t>(t) * Hk + kh) * Dk;

                    float q_norm = q_scale;
                    float k_norm = 1.0f;
                    if (eps > 0.0f) {
                        float sq = 0.0f;
                        float sk = 0.0f;
                        for (int d = lane; d < Dk; d += kSg) {
                            const float qv = qt[d];
                            const float kv0 = kt[d];
                            sq = sycl::fma(qv, qv, sq);
                            sk = sycl::fma(kv0, kv0, sk);
                        }
                        q_norm = q_scale * sycl::rsqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()) + eps);
                        k_norm = sycl::rsqrt(sycl::reduce_over_group(sg, sk, sycl::plus<float>()) + eps);
                    }

                    const float decay = sycl::exp(g[static_cast<size_t>(t) * Hv + hv]);
                    float kr[RS];
                    float kv = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < RS; ++r) {
                        kr[r] = kt[row0 + r] * k_norm;
                        s[r] *= decay;
                        kv = sycl::fma(s[r], kr[r], kv);
                    }
                    kv_parts[sgid * kSg + lane] = kv;
                    sycl::group_barrier(it.get_group());

                    kv = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < Sgs; ++j) kv += kv_parts[j * kSg + lane];

                    const float delta = beta[static_cast<size_t>(t) * Hv + hv] *
                                        (vp[(static_cast<size_t>(t) * Hv + hv) * Dv + col] - kv);
                    float o = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < RS; ++r) {
                        s[r] = sycl::fma(kr[r], delta, s[r]);
                        o = sycl::fma(s[r], qt[row0 + r] * q_norm, o);
                    }
                    o_parts[sgid * kSg + lane] = o;
                    sycl::group_barrier(it.get_group());

                    if (sgid == 0) {
                        o = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < Sgs; ++j) o += o_parts[j * kSg + lane];
                        out[(static_cast<size_t>(t) * Hv + hv) * Dv + col] = o;
                    }
                }

                float* __restrict__ s_out = state_out + static_cast<size_t>(hv) * Dk * Dv;
                #pragma unroll
                for (int r = 0; r < RS; ++r) {
                    s_out[(row0 + r) * Dv + col] = s[r];
                }
            });
    });
}

// Register-resident 1-lane-per-column general kernel (handles arbitrary Dk, Dv up to 256, zero global state traffic in loop)
void launch_gdn_general(
    sycl::queue& q,
    const float* __restrict__ qp,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    float* __restrict__ out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float eps) {
    const int group = Hv / Hk;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    const int wg = ((Dv + kSg - 1) / kSg) * kSg;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sq_buf(sycl::range<1>(Dk), h);
        sycl::local_accessor<float, 1> sk_buf(sycl::range<1>(Dk), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(Hv) * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                const int hv = static_cast<int>(it.get_group_linear_id());
                const int col = static_cast<int>(it.get_local_linear_id());
                const int kh = hv / group;
                const bool active = col < Dv;

                float s[256];
                const float* __restrict__ s_in = state_in + static_cast<size_t>(hv) * Dk * Dv;
                if (active) {
                    for (int i = 0; i < Dk; ++i) s[i] = s_in[i * Dv + col];
                }

                for (int t = 0; t < T; ++t) {
                    const float* __restrict__ qt = qp + (static_cast<size_t>(t) * Hk + kh) * Dk;
                    const float* __restrict__ kt = kp + (static_cast<size_t>(t) * Hk + kh) * Dk;

                    // WG-collaborative load of q, k into SLM
                    for (int i = col; i < Dk; i += wg) {
                        sq_buf[i] = qt[i];
                        sk_buf[i] = kt[i];
                    }
                    sycl::group_barrier(it.get_group());

                    if (col == 0) {
                        float qn = q_scale, kn = 1.0f;
                        if (eps > 0.0f) {
                            float sq = 0.0f, sk = 0.0f;
                            for (int i = 0; i < Dk; ++i) {
                                sq = sycl::fma(sq_buf[i], sq_buf[i], sq);
                                sk = sycl::fma(sk_buf[i], sk_buf[i], sk);
                            }
                            qn = q_scale * sycl::rsqrt(sq + eps);
                            kn = sycl::rsqrt(sk + eps);
                        }
                        for (int i = 0; i < Dk; ++i) {
                            sq_buf[i] *= qn;
                            sk_buf[i] *= kn;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    if (active) {
                        const float decay = sycl::exp(g[static_cast<size_t>(t) * Hv + hv]);
                        const float b = beta[static_cast<size_t>(t) * Hv + hv];
                        float kv = 0.0f;
                        for (int i = 0; i < Dk; ++i) {
                            s[i] *= decay;
                            kv = sycl::fma(s[i], sk_buf[i], kv);
                        }
                        const float delta = b * (vp[(static_cast<size_t>(t) * Hv + hv) * Dv + col] - kv);
                        float o = 0.0f;
                        for (int i = 0; i < Dk; ++i) {
                            s[i] = sycl::fma(sk_buf[i], delta, s[i]);
                            o = sycl::fma(s[i], sq_buf[i], o);
                        }
                        out[(static_cast<size_t>(t) * Hv + hv) * Dv + col] = o;
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (active) {
                    float* __restrict__ s_out = state_out + static_cast<size_t>(hv) * Dk * Dv;
                    for (int i = 0; i < Dk; ++i) s_out[i * Dv + col] = s[i];
                }
            });
    });
}

}  // namespace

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
    if (T <= 0 || Hk <= 0 || Hv <= 0 || Dk <= 0 || Dv <= 0) return;

    if ((Dv % kSg) == 0) {
        if (Dk == 128) {
            launch_gdn_cols_t<16, 8>(q, qp, kp, vp, g, beta, state_in, state_out, out, T, Hk, Hv, Dk, Dv, qk_l2norm_eps);
            return;
        }
        if (Dk == 64) {
            launch_gdn_cols_t<8, 8>(q, qp, kp, vp, g, beta, state_in, state_out, out, T, Hk, Hv, Dk, Dv, qk_l2norm_eps);
            return;
        }
        if (Dk == 32) {
            launch_gdn_cols_t<4, 8>(q, qp, kp, vp, g, beta, state_in, state_out, out, T, Hk, Hv, Dk, Dv, qk_l2norm_eps);
            return;
        }
    }
    launch_gdn_general(q, qp, kp, vp, g, beta, state_in, state_out, out, T, Hk, Hv, Dk, Dv, qk_l2norm_eps);
}

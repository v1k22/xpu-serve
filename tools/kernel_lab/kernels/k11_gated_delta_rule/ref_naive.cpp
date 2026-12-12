#include "kernel_api.hpp"
#include <cmath>

// Naive baseline (20-point reference anchor):
// 1 work-item per (hv, j) column of state, reading/writing state_out in global memory each token step
// (no register residency of state across tokens, no subgroup L2 norm reduction, scalar global loop).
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

    const int group = Hv / Hk;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    const size_t total = static_cast<size_t>(Hv) * Dv;

    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int gid = static_cast<int>(idx[0]);
        const int hv = gid / Dv;
        const int col = gid % Dv;
        const int kh = hv / group;

        const float* s_in = state_in + static_cast<size_t>(hv) * Dk * Dv;
        float* s_out = state_out + static_cast<size_t>(hv) * Dk * Dv;

        // Copy initial state to state_out and update in global memory per token
        for (int i = 0; i < Dk; ++i) {
            s_out[i * Dv + col] = s_in[i * Dv + col];
        }

        for (int t = 0; t < T; ++t) {
            const float* qt = qp + (static_cast<size_t>(t) * Hk + kh) * Dk;
            const float* kt = kp + (static_cast<size_t>(t) * Hk + kh) * Dk;
            float q_norm = q_scale;
            float k_norm = 1.0f;
            if (qk_l2norm_eps > 0.0f) {
                float sq = 0.0f, sk = 0.0f;
                for (int i = 0; i < Dk; ++i) {
                    sq += qt[i] * qt[i];
                    sk += kt[i] * kt[i];
                }
                q_norm = q_scale * sycl::rsqrt(sq + qk_l2norm_eps);
                k_norm = sycl::rsqrt(sk + qk_l2norm_eps);
            }

            const float decay = sycl::exp(g[static_cast<size_t>(t) * Hv + hv]);
            const float b = beta[static_cast<size_t>(t) * Hv + hv];

            float kv = 0.0f;
            for (int i = 0; i < Dk; ++i) {
                const float s_val = s_out[i * Dv + col] * decay;
                s_out[i * Dv + col] = s_val;
                kv = sycl::fma(s_val, kt[i] * k_norm, kv);
            }
            const float delta = b * (vp[(static_cast<size_t>(t) * Hv + hv) * Dv + col] - kv);
            float o = 0.0f;
            for (int i = 0; i < Dk; ++i) {
                const float s_val = sycl::fma(kt[i] * k_norm, delta, s_out[i * Dv + col]);
                s_out[i * Dv + col] = s_val;
                o = sycl::fma(s_val, qt[i] * q_norm, o);
            }
            out[(static_cast<size_t>(t) * Hv + hv) * Dv + col] = o;
        }
    });
}

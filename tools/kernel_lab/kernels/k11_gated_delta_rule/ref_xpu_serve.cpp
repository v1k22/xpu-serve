#include "kernel_api.hpp"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"
#include <cmath>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k11_gated_delta_rule).
// Note: xs::sycl_be::gated_delta requires `dk % 32 == 0` (see sycl_linear_attention.h:24);
// all 5 timed shapes and 2 of 3 edge shapes satisfy dk % 32 == 0 and execute live xs::sycl_be::gated_delta.
// For non-multiple-of-32 edge shapes (e.g. Dk=48), fall back to a simple exact scalar kernel.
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
    if (Dk % 32 == 0) {
        xs::sycl_be::gated_delta(q, qp, kp, vp, g, beta, state_in, state_out, out,
                                 T, Hk, Hv, Dk, Dv, qk_l2norm_eps);
        return;
    }
    const int ratio = Hv / Hk;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));
    q.parallel_for(sycl::range<1>(static_cast<size_t>(Hv) * static_cast<size_t>(Dv)), [=](sycl::id<1> idx) {
        const int flat = static_cast<int>(idx[0]);
        const int hv = flat / Dv;
        const int j = flat % Dv;
        const int kh = hv / ratio;

        float s[256];
        const size_t st_base = static_cast<size_t>(hv) * Dk * Dv + j;
        for (int i = 0; i < Dk; ++i) s[i] = state_in[st_base + static_cast<size_t>(i) * Dv];

        for (int t = 0; t < T; ++t) {
            const float* q_row = qp + (static_cast<size_t>(t) * Hk + kh) * Dk;
            const float* k_row = kp + (static_cast<size_t>(t) * Hk + kh) * Dk;
            float q_inv = q_scale, k_inv = 1.0f;
            if (qk_l2norm_eps > 0.0f) {
                float qn = 0.0f, kn = 0.0f;
                for (int i = 0; i < Dk; ++i) { qn += q_row[i] * q_row[i]; kn += k_row[i] * k_row[i]; }
                q_inv = q_scale * sycl::rsqrt(qn + qk_l2norm_eps);
                k_inv = sycl::rsqrt(kn + qk_l2norm_eps);
            }
            const float decay = sycl::exp(g[static_cast<size_t>(t) * Hv + hv]);
            const float b = beta[static_cast<size_t>(t) * Hv + hv];
            const float vj = vp[(static_cast<size_t>(t) * Hv + hv) * Dv + j];
            float kv_dot = 0.0f;
            for (int i = 0; i < Dk; ++i) {
                s[i] *= decay;
                kv_dot += s[i] * (k_row[i] * k_inv);
            }
            const float delta = b * (vj - kv_dot);
            float oj = 0.0f;
            for (int i = 0; i < Dk; ++i) {
                s[i] += (k_row[i] * k_inv) * delta;
                oj += s[i] * (q_row[i] * q_inv);
            }
            out[(static_cast<size_t>(t) * Hv + hv) * Dv + j] = oj;
        }
        for (int i = 0; i < Dk; ++i) state_out[st_base + static_cast<size_t>(i) * Dv] = s[i];
    });
}

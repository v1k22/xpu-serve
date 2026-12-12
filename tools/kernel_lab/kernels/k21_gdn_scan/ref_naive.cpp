#include "kernel_api.hpp"
#include <cmath>

void launch_gdn_scan(
    sycl::queue& q,
    const float* y,
    const float* a,
    const float* b,
    const float* dt_bias,
    const float* neg_a,
    const float* state_in,
    float* state_out,
    float* out,
    void* /*scratch*/,
    size_t /*scratch_bytes*/,
    int T,
    int Hk,
    int Hv) {
    constexpr int kD = 128;
    const int ratio = Hv / Hk;
    const int C = (2 * Hk + Hv) * kD;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(Hv), kD), [=](sycl::id<2> idx) {
        const int hv = static_cast<int>(idx[0]);
        const int j = static_cast<int>(idx[1]);
        const int kh = hv / ratio;
        const int q_off = kh * kD;
        const int k_off = (Hk + kh) * kD;
        const int v_off = (2 * Hk + hv) * kD;

        float s[kD];
        const size_t st_base = static_cast<size_t>(hv) * kD * kD + j;
        for (int i = 0; i < kD; ++i) s[i] = state_in[st_base + static_cast<size_t>(i) * kD];

        const float dtb = dt_bias[hv];
        const float na = neg_a[hv];
        for (int t = 0; t < T; ++t) {
            const float* yrow = y + static_cast<size_t>(t) * C;
            const float av = a[static_cast<size_t>(t) * Hv + hv] + dtb;
            const float sp = (av > 20.0f) ? av : sycl::log1p(sycl::exp(av));
            const float dec = sycl::exp(na * sp);
            const float beta = 1.0f / (1.0f + sycl::exp(-b[static_cast<size_t>(t) * Hv + hv]));

            float kv = 0.0f;
            for (int i = 0; i < kD; ++i) {
                s[i] *= dec;
                kv += s[i] * yrow[k_off + i];
            }
            const float delta = beta * (yrow[v_off + j] - kv);
            float oj = 0.0f;
            for (int i = 0; i < kD; ++i) {
                s[i] += yrow[k_off + i] * delta;
                oj += s[i] * yrow[q_off + i];
            }
            out[(static_cast<size_t>(t) * Hv + hv) * kD + j] = oj;
        }
        for (int i = 0; i < kD; ++i) state_out[st_base + static_cast<size_t>(i) * kD] = s[i];
    });
}

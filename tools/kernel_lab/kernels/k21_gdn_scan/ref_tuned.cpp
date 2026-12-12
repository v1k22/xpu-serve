#include "kernel_api.hpp"
#include <cmath>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Tuned standalone SYCL 2020 baseline (no Xe2-private intrinsics):
// Work-group of 128 threads (8 sub-groups of 16) per value head; each thread holds one full column
// S[:, j] (128 floats in grf_size<256>) while collaboratively staging 8-token tiles of q and k into SLM.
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
    constexpr int kSg = 16;
    constexpr int kBlk = 8;
    const int ratio = Hv / Hk;
    const int C = (2 * Hk + Hv) * kD;

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    struct ScanKernel {
        const float* y;
        const float* a;
        const float* b;
        const float* dt_bias;
        const float* neg_a;
        const float* state_in;
        float* state_out;
        float* out;
        int T, Hk, Hv, ratio, C;
        sycl::local_accessor<float, 1> sQ;  // [kBlk * kD]
        sycl::local_accessor<float, 1> sK;  // [kBlk * kD]

        auto get(syclex::properties_tag) const {
            return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
        }

        void operator()(sycl::nd_item<1> it) const {
            const int hv = static_cast<int>(it.get_group_linear_id());
            const int j = static_cast<int>(it.get_local_linear_id());
            const int kh = hv / ratio;
            const int q_off = kh * kD;
            const int k_off = (Hk + kh) * kD;
            const int v_off = (2 * Hk + hv) * kD;

            float s[kD];
            const size_t st_base = static_cast<size_t>(hv) * kD * kD + j;
            #pragma unroll 4
            for (int i = 0; i < kD; ++i) s[i] = state_in[st_base + static_cast<size_t>(i) * kD];

            const float dtb = dt_bias[hv];
            const float na = neg_a[hv];

            for (int t0 = 0; t0 < T; t0 += kBlk) {
                #pragma unroll
                for (int r = 0; r < kBlk; ++r) {
                    const float* yrow = y + static_cast<size_t>(t0 + r) * C;
                    sQ[r * kD + j] = yrow[q_off + j];
                    sK[r * kD + j] = yrow[k_off + j];
                }
                sycl::group_barrier(it.get_group());

                for (int r = 0; r < kBlk; ++r) {
                    const int t = t0 + r;
                    const float av = a[static_cast<size_t>(t) * Hv + hv] + dtb;
                    const float sp = (av > 20.0f) ? av : sycl::log1p(sycl::native::exp(av));
                    const float dec = sycl::native::exp(na * sp);
                    const float beta = 1.0f / (1.0f + sycl::native::exp(-b[static_cast<size_t>(t) * Hv + hv]));
                    const float vj = y[static_cast<size_t>(t) * C + v_off + j];
                    const float* kp = &sK[r * kD];
                    const float* qp = &sQ[r * kD];

                    float kv = 0.0f;
                    #pragma unroll 4
                    for (int i = 0; i < kD; ++i) {
                        const float si = s[i] * dec;
                        s[i] = si;
                        kv = sycl::fma(si, kp[i], kv);
                    }
                    const float delta = beta * (vj - kv);
                    float oj = 0.0f;
                    #pragma unroll 4
                    for (int i = 0; i < kD; ++i) {
                        const float si = sycl::fma(kp[i], delta, s[i]);
                        s[i] = si;
                        oj = sycl::fma(si, qp[i], oj);
                    }
                    out[(static_cast<size_t>(t) * Hv + hv) * kD + j] = oj;
                }
                sycl::group_barrier(it.get_group());
            }

            #pragma unroll 4
            for (int i = 0; i < kD; ++i) state_out[st_base + static_cast<size_t>(i) * kD] = s[i];
        }
    };

    syclex::submit(q, [&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sQ(sycl::range<1>(kBlk * kD), hd);
        sycl::local_accessor<float, 1> sK(sycl::range<1>(kBlk * kD), hd);
        syclex::nd_launch(
            hd, sycl::nd_range<1>(static_cast<size_t>(Hv) * kD, kD),
            ScanKernel{y, a, b, dt_bias, neg_a, state_in, state_out, out, T, Hk, Hv, ratio, C, sQ, sK});
    });
}

#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>

namespace {

// Sub-group tile: (8*TMB) rows x 16 cols, both gate and up.
// Work-group tile: NS sub-groups along N x MS sub-groups along M.
template <int TMB, bool FAST>
struct GegluKernel {
    const sycl::half* X;
    const sycl::half* Wg;
    const sycl::half* Wu;
    sycl::half* Y;
    int M, N, K;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<2> it) const {
#ifdef __SYCL_DEVICE_ONLY__
        using namespace klab_xmx;
        const int lid0 = (int)it.get_local_id(0);
        const int lid1 = (int)it.get_local_id(1);
        const int nloc = (int)it.get_local_range(0);
        const int lane = lid1 & 15;
        const int sgid = lid1 >> 4;
        const int sgs = (int)it.get_local_range(1) >> 4;
        const int n0 = ((int)it.get_group(0) * nloc + lid0) * 16;
        const int mtile = (int)it.get_group(1) * sgs + sgid;
        const int m0 = mtile * (8 * TMB);
        if (m0 >= M || n0 >= N) return;

        float8_v accg[TMB], accu[TMB];
#pragma unroll
        for (int i = 0; i < TMB; ++i) {
#pragma unroll
            for (int r = 0; r < 8; ++r) { accg[i][r] = 0.f; accu[i][r] = 0.f; }
        }

        const int ncol = n0 + lane;

        if constexpr (FAST) {
            const int nrow = ncol < N ? ncol : (N - 1);
            const sycl::half* gp = Wg + (int64_t)nrow * K;
            const sycl::half* up = Wu + (int64_t)nrow * K;
            const long xbase = (long)(intptr_t)X;
            const int wbytes_m1 = K * 2 - 1;
            const int hm1 = M - 1;
            constexpr int UNR = (TMB >= 4) ? 2 : 4;
#pragma unroll UNR
            for (int k = 0; k < K; k += 16) {
                short8_v a[TMB];
#pragma unroll
                for (int i = 0; i < TMB; ++i) {
                    int2_v c;
                    c[0] = k;
                    c[1] = m0 + 8 * i;
                    ushort8_v v = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
                        xbase, wbytes_m1, hm1, wbytes_m1, c);
                    a[i] = __builtin_bit_cast(short8_v, v);
                }
                int8_v bg = *reinterpret_cast<const int8_v*>(gp + k);
                int8_v bu = *reinterpret_cast<const int8_v*>(up + k);
#pragma unroll
                for (int i = 0; i < TMB; ++i) {
                    accg[i] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(accg[i], a[i], bg);
                    accu[i] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(accu[i], a[i], bu);
                }
            }
        } else {
            const uint16_t* xs = reinterpret_cast<const uint16_t*>(X);
            const uint16_t* gs = reinterpret_cast<const uint16_t*>(Wg);
            const uint16_t* us = reinterpret_cast<const uint16_t*>(Wu);
            const bool nok = ncol < N;
            const int64_t wrow = (int64_t)(nok ? ncol : 0) * K;
            for (int k = 0; k < K; k += 16) {
                short8_v a[TMB];
                const int kk = k + lane;
#pragma unroll
                for (int i = 0; i < TMB; ++i) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        int m = m0 + 8 * i + r;
                        uint16_t v = (m < M && kk < K) ? xs[(int64_t)m * K + kk] : (uint16_t)0;
                        a[i][r] = (short)v;
                    }
                }
                int8_v bg, bu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int k0 = k + 2 * j, k1 = k0 + 1;
                    bool ok0 = nok && (k0 < K), ok1 = nok && (k1 < K);
                    uint32_t g0 = ok0 ? gs[wrow + k0] : 0u;
                    uint32_t g1 = ok1 ? gs[wrow + k1] : 0u;
                    uint32_t u0 = ok0 ? us[wrow + k0] : 0u;
                    uint32_t u1 = ok1 ? us[wrow + k1] : 0u;
                    bg[j] = (int)(g0 | (g1 << 16));
                    bu[j] = (int)(u0 | (u1 << 16));
                }
#pragma unroll
                for (int i = 0; i < TMB; ++i) {
                    accg[i] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(accg[i], a[i], bg);
                    accu[i] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(accu[i], a[i], bu);
                }
            }
        }

        const float c0 = 0.7978845608028654f;
        const float c1 = 0.044715f;
        if (ncol < N) {
#pragma unroll
            for (int i = 0; i < TMB; ++i) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int m = m0 + 8 * i + r;
                    if (m < M) {
                        float z = accg[i][r];
                        float t = sycl::tanh(c0 * (z + c1 * z * z * z));
                        float ge = 0.5f * z * (1.0f + t);
                        Y[(int64_t)m * N + ncol] = sycl::half(ge * accu[i][r]);
                    }
                }
            }
        }
#endif
    }
};

template <int TMB, bool FAST>
void run(sycl::queue& q, const sycl::half* X, const sycl::half* Wg,
         const sycl::half* Wu, sycl::half* Y, int M, int N, int K,
         int NS, int MS) {
    const int nT = (N + 15) / 16;
    const int mT = (M + 8 * TMB - 1) / (8 * TMB);
    const int sgs = mT < MS ? mT : MS;
    const int mChunks = (mT + sgs - 1) / sgs;
    const int nGroups = (nT + NS - 1) / NS;
    sycl::range<2> global((size_t)nGroups * NS, (size_t)mChunks * sgs * 16);
    sycl::range<2> local((size_t)NS, (size_t)sgs * 16);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(global, local),
                       GegluKernel<TMB, FAST>{X, Wg, Wu, Y, M, N, K});
    });
}

}  // namespace

void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* Wg,
    const sycl::half* Wu,
    sycl::half* Y,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        // all-zero accumulators -> gelu(0)*0 = 0
        q.memset(Y, 0, (size_t)M * N * sizeof(sycl::half));
        q.wait();
        return;
    }
    const bool fast = (K % 16) == 0;
    if (M <= 64) {
        // bandwidth-bound regime: 16-row sub-group tiles -> more sub-groups in flight
        if (fast) run<2, true>(q, X, Wg, Wu, Y, M, N, K, 1, 4);
        else      run<2, false>(q, X, Wg, Wu, Y, M, N, K, 1, 4);
    } else {
        // compute regime: 4x4 sub-group work-group (128 rows x 64 cols) for L1/L2 reuse
        if (fast) run<4, true>(q, X, Wg, Wu, Y, M, N, K, 4, 4);
        else      run<4, false>(q, X, Wg, Wu, Y, M, N, K, 4, 4);
    }
    q.wait();
}

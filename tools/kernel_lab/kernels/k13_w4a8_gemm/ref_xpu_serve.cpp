#include "kernel_api.hpp"
#include "backend/sycl/gemm/sycl_gemm.h"
#include <cmath>
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k13_w4a8_gemm).
// Uses live w4a8_gemm on all 5 timed shapes and M=1/M=37 edge shapes; falls back to an exact
// W4A8 scalar kernel only when N % 16 != 0 (edge_small_affine_g64 with N=72).
void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K,
    int group_size) {
    xs::sycl_be::QuantWeight w;
    w.q4 = true;
    w.codes = codes;
    w.scales = scales;
    w.biases = biases;
    w.group = group_size;

    if (xs::sycl_be::w4a8_gemm_fits(M, N, K, w) &&
        reinterpret_cast<uintptr_t>(scratch) % 64 == 0 &&
        scratch_bytes >= xs::sycl_be::w4a8_gemm_scratch(M, K, group_size)) {
        xs::sycl_be::w4a8_gemm<float, float>(q, x, w, y, M, N, K, scratch);
        return;
    }

    const int groups = K / group_size;
    const bool affine = (biases != nullptr);
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int r = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const float* xr = x + static_cast<size_t>(r) * K;
        const uint8_t* cr = codes + static_cast<size_t>(n) * (K / 2);
        const sycl::half* sr = scales + static_cast<size_t>(n) * groups;
        const sycl::half* br = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;
        float acc = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const int k0 = g * group_size;
            float amax = 0.0f;
            float xsum = 0.0f;
            for (int j = 0; j < group_size; ++j) {
                const float v = xr[k0 + j];
                amax = sycl::fmax(amax, sycl::fabs(v));
                xsum += v;
            }
            const float xsc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t idot = 0;
            for (int j = 0; j < group_size; j += 2) {
                const uint8_t b = cr[(k0 + j) >> 1];
                const int32_t q0 = static_cast<int32_t>(b & 0x0Fu) - 8;
                const int32_t q1 = static_cast<int32_t>(b >> 4) - 8;
                int32_t xq0 = static_cast<int32_t>(sycl::rint(xr[k0 + j] * inv));
                int32_t xq1 = static_cast<int32_t>(sycl::rint(xr[k0 + j + 1] * inv));
                xq0 = xq0 < -127 ? -127 : (xq0 > 127 ? 127 : xq0);
                xq1 = xq1 < -127 ? -127 : (xq1 > 127 ? 127 : xq1);
                idot += xq0 * q0 + xq1 * q1;
            }
            const float wsc = static_cast<float>(sr[g]);
            const float wbc = affine ? (static_cast<float>(br[g]) + 8.0f * wsc) : 0.0f;
            acc += (xsc * wsc) * static_cast<float>(idot) + xsum * wbc;
        }
        y[static_cast<size_t>(r) * N + n] = acc;
    });
}

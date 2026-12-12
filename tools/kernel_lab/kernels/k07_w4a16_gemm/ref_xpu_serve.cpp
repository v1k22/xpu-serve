#include "kernel_api.hpp"
#include "backend/sycl/gemm/sycl_gemm.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k07_w4a16_gemm).
// Uses live quant_gemm (M <= 64) and quant_gemm_tiled (M > 64) on all 5 timed shapes; falls back
// to an exact scalar kernel only for unaligned/odd edge shapes outside *_fits.
void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    xs::sycl_be::QuantWeight w;
    w.q4 = true;
    w.codes = codes;
    w.scales = scales;
    w.biases = biases;
    w.group = group;

    if (xs::sycl_be::block_load_aligned(x)) {
        if (M <= xs::sycl_be::kQuantGemmMaxRows && xs::sycl_be::quant_gemm_fits(M, N, K, w)) {
            const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
            const int64_t slices = xs::sycl_be::quant_gemm_slices(M, N, K, cu);
            xs::sycl_be::quant_gemm<float>(q, x, w, y, M, N, K, slices);
            return;
        }
        if (xs::sycl_be::quant_gemm_tiled_fits(M, N, K, w)) {
            xs::sycl_be::quant_gemm_tiled<float>(q, x, w, y, M, N, K);
            return;
        }
    }

    const int groups = K / group;
    const bool affine = (biases != nullptr);
    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int m = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const sycl::half* xr = x + static_cast<size_t>(m) * K;
        const uint8_t* cr = codes + static_cast<size_t>(n) * (K / 2);
        const sycl::half* sr = scales + static_cast<size_t>(n) * groups;
        const sycl::half* br = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;
        float acc = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float sc = static_cast<float>(sr[g]);
            const float bi = affine ? static_cast<float>(br[g]) : (-8.0f * sc);
            float gsum = 0.0f;
            float xsum = 0.0f;
            const int k0 = g * group;
            for (int j = 0; j < group; j += 2) {
                const uint8_t b = cr[(k0 + j) >> 1];
                const float x0 = static_cast<float>(xr[k0 + j]);
                const float x1 = static_cast<float>(xr[k0 + j + 1]);
                gsum += x0 * static_cast<float>(b & 0x0Fu) + x1 * static_cast<float>(b >> 4);
                xsum += x0 + x1;
            }
            acc += sc * gsum + bi * xsum;
        }
        y[static_cast<size_t>(m) * N + n] = acc;
    });
}

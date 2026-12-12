#include "kernel_api.hpp"
#include "backend/sycl/moe/sycl_moe.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k12_moe_grouped_gemm).
void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int tokens,
    int top_k,
    int E,
    int N,
    int K,
    int group_size) {
    xs::sycl_be::QuantWeight w;
    w.q4 = true;
    w.codes = codes;
    w.scales = scales;
    w.biases = biases;
    w.group = group_size;

    const int64_t pairs = int64_t{tokens} * top_k;
    if (xs::sycl_be::expert_gemm_quant_fits(w, pairs, E, N, K) &&
        reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(scratch) % 64 == 0 &&
        scratch_bytes >= xs::sycl_be::expert_gemm_quant_scratch(pairs, E, K, group_size)) {
        xs::sycl_be::expert_gemm_quant<int32_t>(q, x, false, w, expert_idx, out, tokens, top_k, E, N, K, scratch);
        return;
    }

    const int groups = K / group_size;
    const bool affine = (biases != nullptr);
    q.parallel_for(sycl::range<2>(static_cast<size_t>(pairs), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int p = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const int t = p / top_k;
        const int e = expert_idx[p];
        const float* xr = x + static_cast<size_t>(t) * K;
        const size_t row_idx = static_cast<size_t>(e) * N + n;
        const uint8_t* cr = codes + row_idx * (K / 2);
        const sycl::half* sr = scales + row_idx * groups;
        const sycl::half* br = affine ? (biases + row_idx * groups) : nullptr;
        float acc = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float sc = static_cast<float>(sr[g]);
            const float bi = affine ? static_cast<float>(br[g]) : (-8.0f * sc);
            float gsum = 0.0f;
            float xsum = 0.0f;
            const int k0 = g * group_size;
            for (int j = 0; j < group_size; j += 2) {
                const uint8_t b = cr[(k0 + j) >> 1];
                const float x0 = xr[k0 + j];
                const float x1 = xr[k0 + j + 1];
                gsum += x0 * static_cast<float>(b & 0x0Fu) + x1 * static_cast<float>(b >> 4);
                xsum += x0 + x1;
            }
            acc += sc * gsum + bi * xsum;
        }
        out[static_cast<size_t>(p) * N + n] = acc;
    });
}

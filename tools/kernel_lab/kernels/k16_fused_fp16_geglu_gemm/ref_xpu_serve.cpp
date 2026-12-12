#include "kernel_api.hpp"
#include "backend/sycl/gemm/sycl_gemm.h"
#include <cmath>
#include <cstdint>

namespace {

struct PackedCache {
    sycl::queue* q = nullptr;
    const sycl::half* wg = nullptr;
    const sycl::half* wu = nullptr;
    int n = 0;
    int k = 0;
    bool few = false;
    xs::sycl_be::FewLayout few_layout{};
    void* buf = nullptr;
    size_t cap = 0;

    void* ensure_packed(sycl::queue& queue, const sycl::half* g, const sycl::half* u, int N, int K, bool use_few) {
        if (q == &queue && wg == g && wu == u && n == N && k == K && few == use_few && buf != nullptr) {
            return buf;
        }
        size_t need = 0;
        xs::sycl_be::FewLayout fl{};
        if (use_few) {
            fl = xs::sycl_be::few_gemm_layout(2 * int64_t{N}, K, 2);
            need = xs::sycl_be::few_gemm_bytes(fl);
        } else {
            need = xs::sycl_be::geglu_packed_bytes(N, K);
        }
        if (q != &queue || need > cap) {
            if (buf && q) sycl::free(buf, *q);
            buf = sycl::aligned_alloc_device(64, need, queue);
            cap = need;
            q = &queue;
        }
        if (use_few) {
            xs::sycl_be::few_gemm_pack_geglu(queue, g, u, N, K, fl, buf);
        } else {
            xs::sycl_be::geglu_pack(queue, g, u, buf, N, K);
        }
        wg = g;
        wu = u;
        n = N;
        k = K;
        few = use_few;
        few_layout = fl;
        return buf;
    }
};

}  // namespace

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k16_fused_fp16_geglu_gemm).
// Mirrors sycl_backend.cpp for pi0.5: packs (Wg, Wu) once per weight tensor (as xpu-serve does at load time),
// then dispatches few_gemm_geglu for M <= 64 and geglu_gemm<half> for M > 64.
void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,
    const sycl::half* Wg,
    const sycl::half* Wu,
    sycl::half* Y,
    int M,
    int N,
    int K) {
    static PackedCache cache;
    const auto aligned64 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };

    if (aligned64(X) && aligned64(Y)) {
        if (M <= 64 && xs::sycl_be::few_gemm_fits(M, 2 * int64_t{N}, K, 2)) {
            void* packed = cache.ensure_packed(q, Wg, Wu, N, K, true);
            xs::sycl_be::few_gemm_geglu(q, X, M, K, packed, cache.few_layout, N, Y);
            return;
        }
        if (xs::sycl_be::geglu_gemm_fits(M, N, K)) {
            void* packed = cache.ensure_packed(q, Wg, Wu, N, K, false);
            xs::sycl_be::geglu_gemm<sycl::half>(q, X, packed, Y, M, N, K);
            return;
        }
    }

    q.parallel_for(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(N)), [=](sycl::id<2> idx) {
        const int m = static_cast<int>(idx[0]);
        const int n = static_cast<int>(idx[1]);
        const sycl::half* xr = X + static_cast<size_t>(m) * K;
        const sycl::half* gr = Wg + static_cast<size_t>(n) * K;
        const sycl::half* ur = Wu + static_cast<size_t>(n) * K;
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float xv = static_cast<float>(xr[k]);
            g += xv * static_cast<float>(gr[k]);
            u += xv * static_cast<float>(ur[k]);
        }
        constexpr float c = 0.7978845608028654f;
        const float gelu = 0.5f * g * (1.0f + sycl::tanh(c * (g + 0.044715f * g * g * g)));
        Y[static_cast<size_t>(m) * N + n] = static_cast<sycl::half>(gelu * u);
    });
}

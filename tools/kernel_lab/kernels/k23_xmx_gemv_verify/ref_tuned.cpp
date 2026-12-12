#include "kernel_api.hpp"

void launch_xmx_gemv_verify(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* /*scratch*/,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K,
    int group_size) {
    constexpr int kSg = 16;
    constexpr int kSgs = 8;
    const int groups = K / group_size;
    const bool affine = (biases != nullptr);
    const size_t wgs = (static_cast<size_t>(N) + kSgs - 1) / kSgs;
    q.parallel_for(
        sycl::nd_range<1>(wgs * kSgs * kSg, kSgs * kSg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int n = static_cast<int>(it.get_group(0)) * kSgs + static_cast<int>(sg.get_group_linear_id());
            if (n >= N) return;

            const uint8_t* cr = codes + static_cast<size_t>(n) * (K / 2);
            const sycl::half* sr = scales + static_cast<size_t>(n) * groups;
            const sycl::half* br = affine ? (biases + static_cast<size_t>(n) * groups) : nullptr;

            float acc[16] = {};
            const int m_lim = M < 16 ? M : 16;
            for (int g = 0; g < groups; ++g) {
                const float s = static_cast<float>(sr[g]);
                const float b = affine ? static_cast<float>(br[g]) : (-8.0f * s);
                const int k0 = g * group_size;
                for (int j = lane * 2; j < group_size; j += kSg * 2) {
                    const uint8_t byte = cr[(k0 + j) >> 1];
                    const float w0 = s * static_cast<float>(byte & 0x0Fu) + b;
                    const float w1 = s * static_cast<float>(byte >> 4) + b;
                    for (int m = 0; m < m_lim; ++m) {
                        const float* xr = x + static_cast<size_t>(m) * K + k0 + j;
                        acc[m] += xr[0] * w0 + xr[1] * w1;
                    }
                }
            }
            for (int m = 0; m < m_lim; ++m) {
                const float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) out[static_cast<size_t>(m) * N + n] = tot;
            }
        });
}

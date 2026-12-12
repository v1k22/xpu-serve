#include "kernel_api.hpp"
#include <cmath>

// Naive baseline (20-point reference anchor, mirrors basic 2D launch in xpu-serve):
// 1 work-item per (t, c), reading K input elements and K filter weights per output with no sliding-window reuse.
void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu) {
    if (tokens <= 0 || channels <= 0 || kernel <= 0) return;

    const int past = kernel - 1;
    q.parallel_for(
        sycl::range<2>(static_cast<size_t>(tokens + past), static_cast<size_t>(channels)),
        [=](sycl::id<2> id) {
            const int t = static_cast<int>(id[0]);
            const int c = static_cast<int>(id[1]);
            auto ext = [&](int r) -> float {
                return (r < past) ? state_in[static_cast<size_t>(r) * channels + c]
                                  : x[static_cast<size_t>(r - past) * channels + c];
            };
            if (t < tokens) {
                float acc = 0.0f;
                for (int j = 0; j < kernel; ++j) {
                    acc += w[static_cast<size_t>(c) * kernel + j] * ext(t + j);
                }
                y[static_cast<size_t>(t) * channels + c] =
                    silu ? (acc / (1.0f + sycl::exp(-acc))) : acc;
            } else {
                const int r = t - tokens;
                state_out[static_cast<size_t>(r) * channels + c] = ext(tokens + r);
            }
        });
}

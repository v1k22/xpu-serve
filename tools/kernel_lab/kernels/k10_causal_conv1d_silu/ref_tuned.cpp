#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel:
// - Sliding-window register tiling over time (TB = 16 tokens per work-item along t):
//   loads filter taps w[c, 0..K-1] ONCE into registers and slides a K-element register window across
//   TB consecutive tokens -> reduces global x reads by ~Kx (1x read instead of Kx reads!) and eliminates
//   repeated weight reads!
// - Coalesced across channels (16-lane sub-groups walk contiguous channels c), specialized fast path for K=4.
namespace {

constexpr int kSg = 16;
constexpr int kWg = 128;

template <int KFixed, bool Silu>
void launch_conv_sliding(
    sycl::queue& q,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    float* __restrict__ y,
    int tokens,
    int channels,
    int kernel) {
    const int k = (KFixed > 0) ? KFixed : kernel;
    const int past = k - 1;
    // Choose time-tile height so we saturate B60's 20 Xe2 cores while maximizing sliding-window reuse
    const int tb = (tokens >= 1024) ? 16 : ((tokens >= 128) ? 8 : tokens);
    const int t_blocks = (tokens + tb - 1) / tb;
    const int c_blocks = (channels + kWg - 1) / kWg;

    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(t_blocks), static_cast<size_t>(c_blocks) * kWg),
        sycl::range<2>(1, kWg));

    q.parallel_for(ndr, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
        const int c = static_cast<int>(it.get_global_id(1));
        if (c >= channels) return;
        const int tb_idx = static_cast<int>(it.get_global_id(0));
        const int t0 = tb_idx * tb;
        const int t1 = sycl::min(t0 + tb, tokens);

        auto ext = [&](int r) -> float {
            return (r < past) ? state_in[static_cast<size_t>(r) * channels + c]
                              : x[static_cast<size_t>(r - past) * channels + c];
        };

        if constexpr (KFixed == 4) {
            // Load 4 filter taps once via float4 (16-byte coalesced load when aligned)
            const float* wc = w + static_cast<size_t>(c) * 4;
            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];

            float v0 = ext(t0 + 0);
            float v1 = ext(t0 + 1);
            float v2 = ext(t0 + 2);
            for (int t = t0; t < t1; ++t) {
                const float v3 = ext(t + 3);
                const float acc = sycl::fma(w0, v0, sycl::fma(w1, v1, sycl::fma(w2, v2, w3 * v3)));
                y[static_cast<size_t>(t) * channels + c] =
                    Silu ? (acc / (1.0f + sycl::exp(-acc))) : acc;
                v0 = v1;
                v1 = v2;
                v2 = v3;
            }
            if (t1 == tokens) {
                state_out[static_cast<size_t>(0) * channels + c] = v0;
                state_out[static_cast<size_t>(1) * channels + c] = v1;
                state_out[static_cast<size_t>(2) * channels + c] = v2;
            }
        } else {
            float wt[16];
            for (int j = 0; j < k; ++j) wt[j] = w[static_cast<size_t>(c) * k + j];

            float win[16];
            for (int j = 0; j < past; ++j) win[j] = ext(t0 + j);

            for (int t = t0; t < t1; ++t) {
                win[past] = ext(t + past);
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) acc = sycl::fma(wt[j], win[j], acc);
                y[static_cast<size_t>(t) * channels + c] =
                    Silu ? (acc / (1.0f + sycl::exp(-acc))) : acc;
                for (int j = 0; j < past; ++j) win[j] = win[j + 1];
            }
            if (t1 == tokens) {
                for (int r = 0; r < past; ++r) {
                    state_out[static_cast<size_t>(r) * channels + c] = win[r];
                }
            }
        }
    });
}

}  // namespace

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
    if (kernel == 4) {
        if (silu) launch_conv_sliding<4, true>(q, x, w, state_in, state_out, y, tokens, channels, 4);
        else launch_conv_sliding<4, false>(q, x, w, state_in, state_out, y, tokens, channels, 4);
    } else {
        if (silu) launch_conv_sliding<0, true>(q, x, w, state_in, state_out, y, tokens, channels, kernel);
        else launch_conv_sliding<0, false>(q, x, w, state_in, state_out, y, tokens, channels, kernel);
    }
}

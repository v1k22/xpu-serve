#include "kernel_api.hpp"
#include <cmath>
#include <limits>

// Tuned standalone SYCL 2020 baseline (no Xe2-private intrinsics):
// One work-group of 8 sub-groups (128 threads) per (block, head) stages K and V into SLM
// in tiles of 32 keys, while each 16-lane sub-group computes its query tokens (5 dims/lane for D=72 -> padded 80)
// with log2 online softmax.
void launch_block_attention_d72(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int num_blocks,
    int block_size,
    int H,
    int D,
    float scale) {
    constexpr int kSg = 16;
    constexpr int kSgs = 8;
    constexpr int kWg = kSgs * kSg;  // 128
    constexpr int kBc = 32;
    constexpr int kDp = 80;
    constexpr int kPerLane = kDp / kSg;  // 5
    constexpr float kLog2e = 1.4426950408889634f;

    const int pairs = num_blocks * H;
    const float qk2 = scale * kLog2e;

    q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<sycl::half, 1> sK(sycl::range<1>(kBc * kDp), hd);
        sycl::local_accessor<sycl::half, 1> sV(sycl::range<1>(kBc * kDp), hd);

        hd.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(pairs) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int pair = static_cast<int>(it.get_group_linear_id());
                const int blk = pair / H;
                const int h = pair % H;
                const int sgid = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int tid = sgid * kSg + lane;
                const int k0 = blk * block_size;

                for (int q_off = sgid; q_off < block_size; q_off += kSgs) {
                    const int t = k0 + q_off;
                    const sycl::half* qrow = Q + (static_cast<size_t>(t) * H + h) * D;
                    float qv[kPerLane];
                    float acc[kPerLane];
                    #pragma unroll
                    for (int e = 0; e < kPerLane; ++e) {
                        const int d = e * kSg + lane;
                        qv[e] = (d < D) ? static_cast<float>(qrow[d]) : 0.0f;
                        acc[e] = 0.0f;
                    }
                    float m = -std::numeric_limits<float>::infinity();
                    float l = 0.0f;

                    for (int kb = 0; kb < block_size; kb += kBc) {
                        const int valid_k = sycl::min(kBc, block_size - kb);
                        for (int idx = tid; idx < kBc * kDp; idx += kWg) {
                            const int j = idx / kDp;
                            const int d = idx % kDp;
                            if (j < valid_k && d < D) {
                                const size_t off = (static_cast<size_t>(k0 + kb + j) * H + h) * D + d;
                                sK[idx] = K[off];
                                sV[idx] = V[off];
                            } else {
                                sK[idx] = sycl::half(0.0f);
                                sV[idx] = sycl::half(0.0f);
                            }
                        }
                        sycl::group_barrier(it.get_group());

                        for (int j = 0; j < valid_k; ++j) {
                            float pdot = 0.0f;
                            #pragma unroll
                            for (int e = 0; e < kPerLane; ++e) {
                                pdot = sycl::fma(qv[e], static_cast<float>(sK[j * kDp + e * kSg + lane]), pdot);
                            }
                            const float sc = sycl::reduce_over_group(sg, pdot, sycl::plus<float>{}) * qk2;
                            const float nm = sycl::fmax(m, sc);
                            const float alpha = (l == 0.0f) ? 0.0f : sycl::native::exp2(m - nm);
                            const float p = sycl::native::exp2(sc - nm);
                            #pragma unroll
                            for (int e = 0; e < kPerLane; ++e) {
                                acc[e] = sycl::fma(p, static_cast<float>(sV[j * kDp + e * kSg + lane]), acc[e] * alpha);
                            }
                            l = l * alpha + p;
                            m = nm;
                        }
                        sycl::group_barrier(it.get_group());
                    }

                    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    float* orow = Out + (static_cast<size_t>(t) * H + h) * D;
                    #pragma unroll
                    for (int e = 0; e < kPerLane; ++e) {
                        const int d = e * kSg + lane;
                        if (d < D) orow[d] = acc[e] * inv;
                    }
                }
            });
    });
}

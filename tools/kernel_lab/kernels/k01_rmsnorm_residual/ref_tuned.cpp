#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

// Benchmark 100 — Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel:
// - Adaptive work-group size (128 or 256) with reqd_sub_group_size(16) for optimal occupancy
// - 128-bit coalesced vector I/O (sycl::vec<sycl::half, 8>) with full scalar fallback for odd/unaligned dims
// - Compact half8 register caching (<= 4 vecs/thread -> 0 second global read, minimal GRF pressure)
// - Non-aliasing kernel arguments (__restrict__) to allow parallel load scheduling of x, residual, weight
// - Two-level subgroup reduce_over_group + tiny SLM reduction (8-16 floats)
namespace {

constexpr int kSgSize = 16;
constexpr int kMaxRegVecs = 4;

template <int WG>
void launch_vec8_regcache(
    sycl::queue& q,
    const sycl::half* __restrict__ x,
    const sycl::half* __restrict__ residual,
    const sycl::half* __restrict__ weight,
    sycl::half* __restrict__ out_norm,
    sycl::half* __restrict__ out_resid,
    int rows,
    int hidden,
    float eps) {
    using half8 = sycl::vec<sycl::half, 8>;
    constexpr int kNumSg = WG / kSgSize;
    const int nvec = hidden / 8;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(rows) * WG),
        sycl::range<1>(WG));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kNumSg), h);
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSgSize)]] {
            const size_t r = it.get_group_linear_id();
            const int tid = static_cast<int>(it.get_local_linear_id());
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const half8* __restrict__ x_row =
                reinterpret_cast<const half8*>(x + r * static_cast<size_t>(hidden));
            const half8* __restrict__ r_row =
                reinterpret_cast<const half8*>(residual + r * static_cast<size_t>(hidden));
            const half8* __restrict__ w_ptr = reinterpret_cast<const half8*>(weight);
            half8* __restrict__ on_row =
                reinterpret_cast<half8*>(out_norm + r * static_cast<size_t>(hidden));
            half8* __restrict__ or_row =
                reinterpret_cast<half8*>(out_resid + r * static_cast<size_t>(hidden));

            half8 cached[kMaxRegVecs];
            float sum_sq0 = 0.0f;
            float sum_sq1 = 0.0f;
            int cnt = 0;

            for (int v = tid; v < nvec; v += WG) {
                const half8 xv = x_row[v];
                const half8 rv = r_row[v];
                half8 hv;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float val = static_cast<float>(xv[k]) + static_cast<float>(rv[k]);
                    hv[k] = static_cast<sycl::half>(val);
                    sum_sq0 = sycl::fma(val, val, sum_sq0);
                }
                #pragma unroll
                for (int k = 4; k < 8; ++k) {
                    const float val = static_cast<float>(xv[k]) + static_cast<float>(rv[k]);
                    hv[k] = static_cast<sycl::half>(val);
                    sum_sq1 = sycl::fma(val, val, sum_sq1);
                }
                or_row[v] = hv;
                cached[cnt++] = hv;
            }

            const float sg_sum = sycl::reduce_over_group(sg, sum_sq0 + sum_sq1, sycl::plus<float>());
            if (lane == 0) smem[sg_id] = sg_sum;
            sycl::group_barrier(it.get_group());

            if (sg_id == 0) {
                const float v = (lane < kNumSg) ? smem[lane] : 0.0f;
                const float row_sum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (lane == 0) smem[0] = sycl::rsqrt(row_sum * inv_hidden + eps);
            }
            sycl::group_barrier(it.get_group());
            const float inv_rms = smem[0];

            int idx = 0;
            for (int v = tid; v < nvec; v += WG) {
                const half8 wv = w_ptr[v];
                const half8 hv = cached[idx++];
                half8 out_v;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    out_v[k] = static_cast<sycl::half>(
                        (static_cast<float>(hv[k]) * inv_rms) * static_cast<float>(wv[k]));
                }
                on_row[v] = out_v;
            }
        });
    });
}

void launch_vec8_wide(
    sycl::queue& q,
    const sycl::half* __restrict__ x,
    const sycl::half* __restrict__ residual,
    const sycl::half* __restrict__ weight,
    sycl::half* __restrict__ out_norm,
    sycl::half* __restrict__ out_resid,
    int rows,
    int hidden,
    float eps) {
    using half8 = sycl::vec<sycl::half, 8>;
    constexpr int WG = 256;
    constexpr int kNumSg = WG / kSgSize;
    const int nvec = hidden / 8;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(rows) * WG),
        sycl::range<1>(WG));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kNumSg), h);
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSgSize)]] {
            const size_t r = it.get_group_linear_id();
            const int tid = static_cast<int>(it.get_local_linear_id());
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const half8* __restrict__ x_row =
                reinterpret_cast<const half8*>(x + r * static_cast<size_t>(hidden));
            const half8* __restrict__ r_row =
                reinterpret_cast<const half8*>(residual + r * static_cast<size_t>(hidden));
            const half8* __restrict__ w_ptr = reinterpret_cast<const half8*>(weight);
            half8* __restrict__ on_row =
                reinterpret_cast<half8*>(out_norm + r * static_cast<size_t>(hidden));
            half8* __restrict__ or_row =
                reinterpret_cast<half8*>(out_resid + r * static_cast<size_t>(hidden));

            float sum_sq = 0.0f;
            for (int v = tid; v < nvec; v += WG) {
                const half8 xv = x_row[v];
                const half8 rv = r_row[v];
                half8 hv;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = static_cast<float>(xv[k]) + static_cast<float>(rv[k]);
                    hv[k] = static_cast<sycl::half>(val);
                    sum_sq = sycl::fma(val, val, sum_sq);
                }
                or_row[v] = hv;
            }

            const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (lane == 0) smem[sg_id] = sg_sum;
            sycl::group_barrier(it.get_group());

            if (sg_id == 0) {
                const float v = (lane < kNumSg) ? smem[lane] : 0.0f;
                const float row_sum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (lane == 0) smem[0] = sycl::rsqrt(row_sum * inv_hidden + eps);
            }
            sycl::group_barrier(it.get_group());
            const float inv_rms = smem[0];

            for (int v = tid; v < nvec; v += WG) {
                const half8 hv = or_row[v];
                const half8 wv = w_ptr[v];
                half8 out_v;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    out_v[k] = static_cast<sycl::half>(
                        (static_cast<float>(hv[k]) * inv_rms) * static_cast<float>(wv[k]));
                }
                on_row[v] = out_v;
            }
        });
    });
}

void launch_scalar_general(
    sycl::queue& q,
    const sycl::half* __restrict__ x,
    const sycl::half* __restrict__ residual,
    const sycl::half* __restrict__ weight,
    sycl::half* __restrict__ out_norm,
    sycl::half* __restrict__ out_resid,
    int rows,
    int hidden,
    float eps) {
    constexpr int WG = 256;
    constexpr int kNumSg = WG / kSgSize;
    const float inv_hidden = 1.0f / static_cast<float>(hidden);

    const sycl::nd_range<1> ndr(
        sycl::range<1>(static_cast<size_t>(rows) * WG),
        sycl::range<1>(WG));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kNumSg), h);
        h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSgSize)]] {
            const size_t r = it.get_group_linear_id();
            const int tid = static_cast<int>(it.get_local_linear_id());
            auto sg = it.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const size_t base = r * static_cast<size_t>(hidden);

            float sum_sq = 0.0f;
            for (int c = tid; c < hidden; c += WG) {
                const float val = static_cast<float>(x[base + c]) + static_cast<float>(residual[base + c]);
                out_resid[base + c] = static_cast<sycl::half>(val);
                sum_sq = sycl::fma(val, val, sum_sq);
            }

            const float sg_sum = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            if (lane == 0) smem[sg_id] = sg_sum;
            sycl::group_barrier(it.get_group());

            if (sg_id == 0) {
                const float v = (lane < kNumSg) ? smem[lane] : 0.0f;
                const float row_sum = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (lane == 0) smem[0] = sycl::rsqrt(row_sum * inv_hidden + eps);
            }
            sycl::group_barrier(it.get_group());
            const float inv_rms = smem[0];

            for (int c = tid; c < hidden; c += WG) {
                const float val = static_cast<float>(out_resid[base + c]);
                out_norm[base + c] = static_cast<sycl::half>(
                    (val * inv_rms) * static_cast<float>(weight[c]));
            }
        });
    });
}

}  // namespace

void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps) {
    if (rows <= 0 || hidden <= 0) return;

    const bool can_vec8 =
        (hidden % 8 == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_norm) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_resid) & 15u) == 0);

    if (can_vec8) {
        const int nvec = hidden / 8;
        if (nvec <= 128 * kMaxRegVecs) {
            // Up to hidden=4096: WG=128 gives high Xe-core occupancy with <= 4 half8 regs/thread
            launch_vec8_regcache<128>(q, x, residual, weight, out_norm, out_resid, rows, hidden, eps);
        } else if (nvec <= 256 * kMaxRegVecs) {
            // 4096 < hidden <= 8192: WG=256 caches up to 8192 elements cleanly in registers
            launch_vec8_regcache<256>(q, x, residual, weight, out_norm, out_resid, rows, hidden, eps);
        } else {
            launch_vec8_wide(q, x, residual, weight, out_norm, out_resid, rows, hidden, eps);
        }
    } else {
        launch_scalar_general(q, x, residual, weight, out_norm, out_resid, rows, hidden, eps);
    }
}

#include "kernel_api.hpp"
#include <cstdint>
#include <limits>

// Naive baseline: ignores the Q4 screening copy and evaluates the full Q8 lm_head
// (x @ dequant(w8)^T) across all N vocabulary rows, then takes argmax.
namespace {

constexpr int kGroup = 32;
constexpr int kSg = 16;
constexpr int kWgRows = 8;

inline uint64_t pick_key(float v, int32_t index) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    const uint32_t o = (v != v) ? 0u : ((u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u));
    return (static_cast<uint64_t>(o) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(index));
}

}  // namespace

void launch_two_stage_head_argmax(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* /*q4_codes*/,
    const sycl::half* /*q4_scales*/,
    const sycl::half* /*q4_biases*/,
    const uint8_t* /*err*/,
    const float* /*rows_info*/,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K) {
    auto* logits = static_cast<float*>(scratch);
    const int64_t groups = K / kGroup;
    const int64_t wgs = (N + kWgRows - 1) / kWgRows;

    q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(wgs * kWgRows * kSg)},
                          {1, static_cast<size_t>(kWgRows * kSg)}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int64_t j = static_cast<int64_t>(it.get_group(1)) * kWgRows + sg.get_group_linear_id();
            if (j >= N) return;

            const float* xr = x + mm * K;
            const int8_t* wr = w8_codes + j * K;
            const sycl::half* sr = w8_scales + j * groups;

            float acc = 0.0f;
            for (int64_t g = lane; g < groups; g += kSg) {
                const float s = static_cast<float>(sr[g]);
                float gdot = 0.0f;
                const int64_t base = g * kGroup;
                for (int c = 0; c < kGroup; ++c) {
                    gdot = sycl::fma(static_cast<float>(wr[base + c]), xr[base + c], gdot);
                }
                acc = sycl::fma(s, gdot, acc);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) logits[mm * N + j] = acc;
        });

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
        [=](sycl::nd_item<1> it) {
            const int64_t mm = static_cast<int64_t>(it.get_group(0));
            const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
            const float* row = logits + mm * N;
            uint64_t best = 0;
            for (int64_t j = lid; j < N; j += 256) {
                const uint64_t k = pick_key(row[j], static_cast<int32_t>(j));
                if (k > best) best = k;
            }
            best = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<uint64_t>());
            if (lid == 0) {
                const int32_t at = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
                const uint32_t o = static_cast<uint32_t>(best >> 32);
                const float val = sycl::bit_cast<float>((o & 0x80000000u) != 0 ? (o & 0x7FFFFFFFu) : ~o);
                values[mm] = val;
                indices[mm] = at;
                ok[mm] = 1;
            }
        });
}

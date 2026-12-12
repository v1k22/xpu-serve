#include "kernel_api.hpp"
#include <algorithm>
#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (mirrors xpu-serve expert_gemm_quant):
// 1. Single-WG GPU token-expert grouping in SLM (counts -> exclusive scan -> pass table of <=32 rows/expert -> order[]).
// 2. Coalesced vectorized gather of X[order[i]/top_k, :] -> FP16 xh[pairs, K] in scratch.
// 3. Grouped W4A16 XMX joint_matrix GEMM: each WG processes 1 pass (<=32 rows of ONE expert) x 128 output features,
//    dequantizing Q4 codes on-the-fly into VNNI-packed SLM (mat::layout::ext_intel_packed) and scattering results
//    directly to out[order[r]*N + c] with zero host sync and zero float atomics!
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace mat = sycl::ext::oneapi::experimental::matrix;

constexpr int kSg = 16;
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;

constexpr int kPassRows = 32;  // up to 32 tokens of one expert per pass
constexpr int kWm = 2;         // 2 sub-groups in M -> 2 * 2 * 8 = 32 rows
constexpr int kRm = 2;
constexpr int kWn = 4;         // 4 sub-groups in N -> 4 * 2 * 16 = 128 cols
constexpr int kRn = 2;
constexpr int kBm = kWm * kRm * kTm;   // 32
constexpr int kBn = kWn * kRn * kTn;   // 128
constexpr int kBk = 32;                // <= min group_size (32)
constexpr int kWgThreads = kWm * kWn * kSg;  // 128 (1 thread per row of B!)
constexpr int kScanItems = 512;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

int log2_pow2(int g) {
    int s = 0;
    while ((1 << s) < g) ++s;
    return s;
}

// Stage 1: Group (token, slot) pairs by expert in a single WG using SLM atomics & exclusive scan.
void launch_group_pairs(
    sycl::queue& q,
    const int32_t* __restrict__ expert_idx,
    int pairs,
    int E,
    int32_t* __restrict__ order,
    int32_t* __restrict__ passes) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> counts(sycl::range<1>(static_cast<size_t>(E)), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kScanItems), sycl::range<1>(kScanItems)),
            [=](sycl::nd_item<1> it) {
                auto g = it.get_group();
                const int lid = static_cast<int>(it.get_local_linear_id());
                using LocalAtomic = sycl::atomic_ref<int32_t,
                                                     sycl::memory_order::relaxed,
                                                     sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>;
                for (int e = lid; e < E; e += kScanItems) counts[e] = 0;
                sycl::group_barrier(g);

                for (int p = lid; p < pairs; p += kScanItems) {
                    LocalAtomic(counts[expert_idx[p]]).fetch_add(1);
                }
                sycl::group_barrier(g);

                int32_t row_base = 0;
                int32_t pass_base = 0;
                for (int e0 = 0; e0 < E; e0 += kScanItems) {
                    const int e = e0 + lid;
                    const int32_t c = (e < E) ? counts[e] : 0;
                    const int32_t np = (c + kPassRows - 1) / kPassRows;
                    const int32_t first = row_base + sycl::exclusive_scan_over_group(g, c, sycl::plus<int32_t>());
                    const int32_t p0 = pass_base + sycl::exclusive_scan_over_group(g, np, sycl::plus<int32_t>());
                    if (e < E) {
                        for (int32_t j = 0; j < np; ++j) {
                            int32_t* entry = passes + 1 + (p0 + j) * 3;
                            entry[0] = e;
                            entry[1] = first + j * kPassRows;
                            entry[2] = sycl::min<int32_t>(kPassRows, c - j * kPassRows);
                        }
                    }
                    row_base += sycl::reduce_over_group(g, c, sycl::plus<int32_t>());
                    pass_base += sycl::reduce_over_group(g, np, sycl::plus<int32_t>());
                    sycl::group_barrier(g);
                    if (e < E) counts[e] = first;
                }
                if (lid == 0) passes[0] = pass_base;
                sycl::group_barrier(g);

                for (int p = lid; p < pairs; p += kScanItems) {
                    const int32_t pos = LocalAtomic(counts[expert_idx[p]]).fetch_add(1);
                    order[pos] = p;
                }
            });
    });
}

// Stage 2: Coalesced vectorized gather of X[order[i]/top_k, :] -> FP16 xh[pairs, K].
void launch_gather_x_fp16(
    sycl::queue& q,
    const float* __restrict__ x,
    const int32_t* __restrict__ order,
    sycl::half* __restrict__ xh,
    int pairs,
    int top_k,
    int K) {
    using F4 = sycl::vec<float, 4>;
    using H4 = sycl::vec<sycl::half, 4>;
    const int k4 = K >> 2;
    constexpr int kWg = 256;
    const size_t total = static_cast<size_t>(pairs) * k4;
    const size_t wgs = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_linear_id();
            if (idx >= total) return;
            const int row = static_cast<int>(idx / k4);
            const int c4 = static_cast<int>(idx % k4);
            const int tok = order[row] / top_k;
            const F4 fv = *reinterpret_cast<const F4*>(x + static_cast<size_t>(tok) * K + (c4 << 2));
            *reinterpret_cast<H4*>(xh + static_cast<size_t>(row) * K + (c4 << 2)) = fv.template convert<sycl::half>();
        });
}

// Stage 3: Grouped W4A16 XMX GEMM with on-the-fly Q4->VNNI-FP16 SLM dequantization & direct scatter epilogue.
template <bool Affine>
struct GroupedMoeXmxKernel {
    const sycl::half* __restrict__ xh;
    const int32_t* __restrict__ order;
    const int32_t* __restrict__ passes;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ out;
    int N, K, groups, row_bytes, shift;
    sycl::local_accessor<sycl::half, 1> sA;  // [kBm, kBk] = 32 * 32 = 2 KB
    sycl::local_accessor<uint32_t, 1> sB;    // [kBk/2, kBn] = 16 * 128 = 8 KB (reused as sC in epilogue!)

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int pass_id = static_cast<int>(it.get_group(0));
        const int n_passes = passes[0];
        if (pass_id >= n_passes) return;

        const int32_t* pinfo = passes + 1 + pass_id * 3;
        const int expert = pinfo[0];
        const int first_row = pinfo[1];
        const int pass_rows = pinfo[2];  // 1..32

        const int wg_n = static_cast<int>(it.get_group(1));
        const int n0 = wg_n * kBn;

        auto sg = it.get_sub_group();
        const int sg_m = static_cast<int>(it.get_local_id(0));
        const int sg_n = static_cast<int>(it.get_local_id(1)) / kSg;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_m * (kWn * kSg) + static_cast<int>(it.get_local_id(1));  // 0..127

        mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, kTm, kTn> acc[kRm][kRn];
        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm)
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn)
                mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);

        auto sA_ptr = sA.get_multi_ptr<sycl::access::decorated::no>();
        auto sB_half_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(
            reinterpret_cast<sycl::half*>(&sB[0]));

        const size_t expert_row_base = static_cast<size_t>(expert) * N;
        const bool full_n = (n0 + kBn <= N);
        const bool full_m = (pass_rows == kBm);

        using half8 = sycl::vec<sycl::half, 8>;

        for (int k0 = 0; k0 < K; k0 += kBk) {
            const int g = k0 >> shift;

            // Load A tile [32, 32] = 1024 halves -> 128 threads load 1 half8 (8 halves) each!
            const int r = tid >> 2;         // 0..31
            const int c8 = (tid & 3) << 3;  // 0, 8, 16, 24
            if (full_m || r < pass_rows) {
                *reinterpret_cast<half8*>(&sA[r * kBk + c8]) =
                    *reinterpret_cast<const half8*>(xh + static_cast<size_t>(first_row + r) * K + (k0 + c8));
            } else {
                *reinterpret_cast<half8*>(&sA[r * kBk + c8]) = half8(sycl::half(0.0f));
            }

            // Dequantize B tile [128, 32] Q4 -> VNNI SLM [16, 128]: 1 thread per row of B!
            const int nb = tid;
            const int gn = n0 + nb;
            if (full_n || gn < N) {
                const size_t wrow = expert_row_base + gn;
                const size_t g_idx = wrow * groups + g;
                const float sc = static_cast<float>(scales[g_idx]);
                const float bi = Affine ? static_cast<float>(biases[g_idx]) : (-8.0f * sc);
                const auto c4 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
                    codes + wrow * row_bytes + (k0 >> 1));
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t word = c4[w];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t byte = (word >> (8 * p)) & 0xFFu;
                        const sycl::half h0 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>(byte & 0x0Fu), bi));
                        const sycl::half h1 = static_cast<sycl::half>(sycl::fma(sc, static_cast<float>((byte >> 4) & 0x0Fu), bi));
                        sB[(w * 4 + p) * kBn + nb] =
                            static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h0)) |
                            (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h1)) << 16);
                    }
                }
            } else {
                #pragma unroll
                for (int kp = 0; kp < kBk / 2; ++kp) sB[kp * kBn + nb] = 0u;
            }

            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int ks = 0; ks < kBk; ks += kTk) {
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, kTm, kTk, mat::layout::row_major> fragA[kRm];
                mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, kTk, kTn, mat::layout::ext_intel_packed> fragB[kRn];
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    mat::joint_matrix_load(sg, fragA[rm], sA_ptr + ((sg_m * kRm + rm) * kTm) * kBk + ks, kBk);
                #pragma unroll
                for (int rn = 0; rn < kRn; ++rn)
                    mat::joint_matrix_load(sg, fragB[rn], sB_half_ptr + (ks / 2) * (kBn * 2) + ((sg_n * kRn + rn) * kTn) * 2, kBn * 2);
                #pragma unroll
                for (int rm = 0; rm < kRm; ++rm)
                    #pragma unroll
                    for (int rn = 0; rn < kRn; ++rn)
                        mat::joint_matrix_mad(sg, acc[rm][rn], fragA[rm], fragB[rn], acc[rm][rn]);
            }

            sycl::group_barrier(it.get_group());
        }

        // Epilogue: reuse sB (8 KB = 2048 floats; 8 SGs * 128 floats = 1024 floats!) to scatter directly to out!
        const int sg_flat = sg_m * kWn + sg_n;
        auto sC_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                               sycl::access::decorated::no>(
            reinterpret_cast<float*>(&sB[0]));
        float* my_sc = reinterpret_cast<float*>(&sB[0]) + sg_flat * (kTm * kTn);

        #pragma unroll
        for (int rm = 0; rm < kRm; ++rm) {
            const int lr0 = (sg_m * kRm + rm) * kTm;
            if (lr0 >= pass_rows) continue;
            #pragma unroll
            for (int rn = 0; rn < kRn; ++rn) {
                const int gn0 = n0 + (sg_n * kRn + rn) * kTn;
                if (gn0 >= N) continue;
                mat::joint_matrix_store(
                    sg, acc[rm][rn], sC_ptr + sg_flat * (kTm * kTn), kTn, mat::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < kTm; ++r) {
                    const int lr = lr0 + r;
                    if (lr >= pass_rows) break;
                    const int gn = gn0 + lane;
                    if (gn < N) {
                        const int orig_pair = order[first_row + lr];
                        out[static_cast<size_t>(orig_pair) * N + gn] = my_sc[r * kTn + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        }
    }
};

}  // namespace

void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t /*scratch_bytes*/,
    int tokens,
    int top_k,
    int E,
    int N,
    int K,
    int group_size) {
    const int pairs = tokens * top_k;
    if (pairs <= 0 || E <= 0 || N <= 0 || K <= 0) return;

    const int max_passes = pairs / kPassRows + std::min(pairs, E);
    char* base = static_cast<char*>(scratch);
    const size_t off_order = 0;
    const size_t off_passes = align64(static_cast<size_t>(pairs) * sizeof(int32_t));
    const size_t off_xh = off_passes + align64(static_cast<size_t>(1 + max_passes * 3) * sizeof(int32_t));

    auto* order = reinterpret_cast<int32_t*>(base + off_order);
    auto* passes = reinterpret_cast<int32_t*>(base + off_passes);
    auto* xh = reinterpret_cast<sycl::half*>(base + off_xh);

    launch_group_pairs(q, expert_idx, pairs, E, order, passes);
    launch_gather_x_fp16(q, x, order, xh, pairs, top_k, K);

    const int groups = K / group_size;
    const int row_bytes = K / 2;
    const int shift = log2_pow2(group_size);
    const size_t n_blocks = static_cast<size_t>((N + kBn - 1) / kBn);

    auto launch_gemm = [&](auto affine_tag) {
        constexpr bool kAffine = decltype(affine_tag)::value;
        using KType = GroupedMoeXmxKernel<kAffine>;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> sA(sycl::range<1>(kBm * kBk), h);
            sycl::local_accessor<uint32_t, 1> sB(sycl::range<1>((kBk / 2) * kBn), h);
            syclex::nd_launch(
                h,
                sycl::nd_range<2>(
                    sycl::range<2>(static_cast<size_t>(max_passes) * kWm, n_blocks * (kWn * kSg)),
                    sycl::range<2>(kWm, kWn * kSg)),
                KType{xh, order, passes, codes, scales, biases, out, N, K, groups, row_bytes, shift, sA, sB});
        });
    };

    if (biases != nullptr) {
        launch_gemm(std::true_type{});
    } else {
        launch_gemm(std::false_type{});
    }
}

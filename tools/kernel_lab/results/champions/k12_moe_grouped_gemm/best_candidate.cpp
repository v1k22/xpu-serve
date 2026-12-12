#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

constexpr int kSg = 16;
constexpr int kPassRows = 32;
constexpr int kMt = 4;                 // 4 x 8 rows
constexpr int kNt = 2;                 // 2 x 16 cols per sub-group
constexpr int kSgN = kNt * kSg;        // 32 cols per sub-group
constexpr int kSgPerWg = 4;
constexpr int kWgN = kSgN * kSgPerWg;  // 128 cols per work-group
constexpr int kChunk = 32;
constexpr int kNChunks = 2;
constexpr int kBk = kChunk * kNChunks; // 64
constexpr int kScanItems = 512;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

int log2_pow2(int g) {
    int s = 0;
    while ((1 << s) < g) ++s;
    return s;
}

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

// Gather x rows into FP16, with K permuted inside each 8-block:
// stored[2j+h] = orig[j+4h]  (so nibble pairs (j, j+4) form one VNNI dword).
void launch_gather_x_fp16(
    sycl::queue& q,
    const float* __restrict__ x,
    const int32_t* __restrict__ order,
    sycl::half* __restrict__ xh,
    int pairs,
    int top_k,
    int K) {
    using F4 = sycl::vec<float, 4>;
    using H8 = sycl::vec<sycl::half, 8>;
    const int k8 = K >> 3;
    constexpr int kWg = 256;
    const size_t total = static_cast<size_t>(pairs) * k8;
    const size_t wgs = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(wgs * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_linear_id();
            if (idx >= total) return;
            const int row = static_cast<int>(idx / k8);
            const int c8 = static_cast<int>(idx % k8);
            const int tok = order[row] / top_k;
            const float* src = x + static_cast<size_t>(tok) * K + (c8 << 3);
            const F4 a = *reinterpret_cast<const F4*>(src);
            const F4 b = *reinterpret_cast<const F4*>(src + 4);
            H8 o(static_cast<sycl::half>(a[0]), static_cast<sycl::half>(b[0]),
                 static_cast<sycl::half>(a[1]), static_cast<sycl::half>(b[1]),
                 static_cast<sycl::half>(a[2]), static_cast<sycl::half>(b[2]),
                 static_cast<sycl::half>(a[3]), static_cast<sycl::half>(b[3]));
            *reinterpret_cast<H8*>(xh + static_cast<size_t>(row) * K + (c8 << 3)) = o;
        });
}

// word (8 nibbles) -> 4 dwords; dword j = half2{nibble j, nibble j+4} dequantized.
inline void dequant_word(uint32_t w, h2_t s2, h2_t b2, uint32_t* o) {
    const uint32_t M = 0x64006400u;
    const uint32_t m = 0x000F000Fu;
    const h2_t k1024 = {static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
    const uint32_t u0 = (w & m) | M;
    const uint32_t u1 = ((w >> 4) & m) | M;
    const uint32_t u2 = ((w >> 8) & m) | M;
    const uint32_t u3 = ((w >> 12) & m) | M;
    const h2_t v0 = (__builtin_bit_cast(h2_t, u0) - k1024) * s2 + b2;
    const h2_t v1 = (__builtin_bit_cast(h2_t, u1) - k1024) * s2 + b2;
    const h2_t v2 = (__builtin_bit_cast(h2_t, u2) - k1024) * s2 + b2;
    const h2_t v3 = (__builtin_bit_cast(h2_t, u3) - k1024) * s2 + b2;
    o[0] = __builtin_bit_cast(uint32_t, v0);
    o[1] = __builtin_bit_cast(uint32_t, v1);
    o[2] = __builtin_bit_cast(uint32_t, v2);
    o[3] = __builtin_bit_cast(uint32_t, v3);
}

inline klab_xmx::int8_v make_b(uint32_t wa, uint32_t wb, h2_t s2, h2_t b2) {
    uint32_t o[8];
    dequant_word(wa, s2, b2, o);
    dequant_word(wb, s2, b2, o + 4);
    klab_xmx::int8_v r;
    r[0] = static_cast<int>(o[0]);
    r[1] = static_cast<int>(o[1]);
    r[2] = static_cast<int>(o[2]);
    r[3] = static_cast<int>(o[3]);
    r[4] = static_cast<int>(o[4]);
    r[5] = static_cast<int>(o[5]);
    r[6] = static_cast<int>(o[6]);
    r[7] = static_cast<int>(o[7]);
    return r;
}

inline klab_xmx::short8_v load_a_tile(const sycl::half* base, int K, int rows_total, int kx, int ry) {
#ifdef __SYCL_DEVICE_ONLY__
    klab_xmx::int2_v coord = {kx, ry};
    klab_xmx::ushort8_v r = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
        reinterpret_cast<long>(base), K * 2 - 1, rows_total - 1, K * 2 - 1, coord);
    return __builtin_bit_cast(klab_xmx::short8_v, r);
#else
    (void)base; (void)K; (void)rows_total; (void)kx; (void)ry;
    return klab_xmx::short8_v{};
#endif
}

inline klab_xmx::float8_v dpas_8x16x16(klab_xmx::float8_v acc, klab_xmx::short8_v a, klab_xmx::int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a; (void)b;
    return acc;
#endif
}

template <bool Affine>
struct GroupedMoeKernel {
    const sycl::half* __restrict__ xh;
    const int32_t* __restrict__ order;
    const int32_t* __restrict__ passes;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ out;
    int N, K, groups, row_bytes, shift, pairs;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int pass_id = static_cast<int>(it.get_group(0));
        if (pass_id >= passes[0]) return;

        const int32_t* pinfo = passes + 1 + pass_id * 3;
        const int expert = pinfo[0];
        const int first_row = pinfo[1];
        const int rows = pinfo[2];

        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(it.get_local_id(1)) / kSg;
        const int n0 = (static_cast<int>(it.get_group(1)) * kSgPerWg + sg_id) * kSgN;
        if (n0 >= N) return;

        const int mtiles = (rows + 7) >> 3;

        bool ok[kNt];
        const uint8_t* wptr[kNt];
        size_t sbase[kNt];
        #pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            const int gn = n0 + nt * kSg + lane;
            ok[nt] = gn < N;
            const size_t wrow = static_cast<size_t>(expert) * N + (ok[nt] ? gn : 0);
            wptr[nt] = codes + wrow * row_bytes;
            sbase[nt] = wrow * groups;
        }

        klab_xmx::float8_v acc[kMt][kNt];
        {
            klab_xmx::float8_v z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
                #pragma unroll
                for (int nt = 0; nt < kNt; ++nt) acc[mt][nt] = z;
        }

        auto load_w = [&](int k0, klab_xmx::uint4_v (&cvv)[kNt][kNChunks],
                          _Float16 (&scv)[kNt][kNChunks], _Float16 (&biv)[kNt][kNChunks]) {
            const int nch = sycl::min(kNChunks, (K - k0) / kChunk);
            #pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                #pragma unroll
                for (int c = 0; c < kNChunks; ++c) {
                    cvv[nt][c] = klab_xmx::uint4_v{0u, 0u, 0u, 0u};
                    scv[nt][c] = static_cast<_Float16>(0.0f);
                    biv[nt][c] = static_cast<_Float16>(0.0f);
                    if (ok[nt] && c < nch) {
                        const int kk = k0 + c * kChunk;
                        if (c > 0 && shift >= 6) {
                            scv[nt][c] = scv[nt][0];
                            biv[nt][c] = biv[nt][0];
                        } else {
                            const size_t gi = sbase[nt] + (kk >> shift);
                            const _Float16 sv = *reinterpret_cast<const _Float16*>(scales + gi);
                            scv[nt][c] = sv;
                            if (Affine) {
                                biv[nt][c] = *reinterpret_cast<const _Float16*>(biases + gi);
                            } else {
                                biv[nt][c] = static_cast<_Float16>(-8.0f * static_cast<float>(sv));
                            }
                        }
                        cvv[nt][c] = *reinterpret_cast<const klab_xmx::uint4_v*>(wptr[nt] + (kk >> 1));
                    }
                }
            }
        };

        klab_xmx::uint4_v cv[kNt][kNChunks];
        _Float16 sc[kNt][kNChunks];
        _Float16 bi[kNt][kNChunks];
        load_w(0, cv, sc, bi);

        for (int k0 = 0; k0 < K; k0 += kBk) {
            const int nch = sycl::min(kNChunks, (K - k0) / kChunk);

            klab_xmx::uint4_v ncv[kNt][kNChunks];
            _Float16 nsc[kNt][kNChunks];
            _Float16 nbi[kNt][kNChunks];
            load_w(k0 + kBk, ncv, nsc, nbi);

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int c = s >> 1;
                const int wi = (s & 1) * 2;
                if (c < nch) {
                    klab_xmx::short8_v a[kMt];
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        if (mt < mtiles) {
                            a[mt] = load_a_tile(xh, K, pairs, k0 + s * 16, first_row + mt * 8);
                        }
                    }
                    klab_xmx::int8_v b[kNt];
                    #pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) {
                        const h2_t s2 = {sc[nt][c], sc[nt][c]};
                        const h2_t b2 = {bi[nt][c], bi[nt][c]};
                        b[nt] = make_b(cv[nt][c][wi], cv[nt][c][wi + 1], s2, b2);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        if (mt < mtiles) {
                            #pragma unroll
                            for (int nt = 0; nt < kNt; ++nt) {
                                acc[mt][nt] = dpas_8x16x16(acc[mt][nt], a[mt], b[nt]);
                            }
                        }
                    }
                }
            }

            #pragma unroll
            for (int nt = 0; nt < kNt; ++nt)
                #pragma unroll
                for (int c = 0; c < kNChunks; ++c) {
                    cv[nt][c] = ncv[nt][c];
                    sc[nt][c] = nsc[nt][c];
                    bi[nt][c] = nbi[nt][c];
                }
        }

        // Epilogue: acc[mt][nt][i] = C[row 8*mt+i][col n0 + 16*nt + lane]
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            if (mt < mtiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = mt * 8 + i;
                    if (r < rows) {
                        const size_t orig = static_cast<size_t>(order[first_row + r]);
                        #pragma unroll
                        for (int nt = 0; nt < kNt; ++nt) {
                            const int gn = n0 + nt * kSg + lane;
                            if (gn < N) out[orig * N + gn] = acc[mt][nt][i];
                        }
                    }
                }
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
    const size_t n_blocks = static_cast<size_t>((N + kWgN - 1) / kWgN);

    auto launch_gemm = [&](auto affine_tag) {
        constexpr bool kAffine = decltype(affine_tag)::value;
        using KType = GroupedMoeKernel<kAffine>;
        q.submit([&](sycl::handler& h) {
            syclex::nd_launch(
                h,
                sycl::nd_range<2>(
                    sycl::range<2>(static_cast<size_t>(max_passes), n_blocks * (kSgPerWg * kSg)),
                    sycl::range<2>(1, kSgPerWg * kSg)),
                KType{xh, order, passes, codes, scales, biases, out, N, K, groups, row_bytes, shift, pairs});
        });
    };

    if (biases != nullptr) {
        launch_gemm(std::true_type{});
    } else {
        launch_gemm(std::false_type{});
    }
}

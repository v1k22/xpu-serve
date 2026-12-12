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
constexpr int kPassRows = 64;
constexpr int kSgPerWg = 8;
constexpr int kWgN = kSg * kSgPerWg;   // 128 cols per work-group
constexpr int kChunk = 32;
constexpr int kNChunks = 4;
constexpr int kBk = kChunk * kNChunks; // 128
constexpr int kScanItems = 512;

size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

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

// Gather x rows into FP16, K permuted inside each 8-block: stored[2j+h] = orig[j+4h]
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

template <int J>
inline uint32_t nib_to_h2(uint32_t w) {
    constexpr int sh = 6 - 4 * J;
    uint32_t t;
    if constexpr (sh >= 0) t = w << sh;
    else t = w >> (-sh);
    return (t & 0x03C003C0u) | 0x3C003C00u;
}

inline void dequant_word(uint32_t w, h2_t s2, h2_t c2, uint32_t* o) {
    const h2_t v0 = __builtin_bit_cast(h2_t, nib_to_h2<0>(w)) * s2 + c2;
    const h2_t v1 = __builtin_bit_cast(h2_t, nib_to_h2<1>(w)) * s2 + c2;
    const h2_t v2 = __builtin_bit_cast(h2_t, nib_to_h2<2>(w)) * s2 + c2;
    const h2_t v3 = __builtin_bit_cast(h2_t, nib_to_h2<3>(w)) * s2 + c2;
    o[0] = __builtin_bit_cast(uint32_t, v0);
    o[1] = __builtin_bit_cast(uint32_t, v1);
    o[2] = __builtin_bit_cast(uint32_t, v2);
    o[3] = __builtin_bit_cast(uint32_t, v3);
}

inline klab_xmx::int8_v make_b(uint32_t wa, uint32_t wb, h2_t s2, h2_t c2) {
    uint32_t o[8];
    dequant_word(wa, s2, c2, o);
    dequant_word(wb, s2, c2, o + 4);
    klab_xmx::int8_v r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = static_cast<int>(o[i]);
    return r;
}

inline klab_xmx::ushort32_v load_a32(const sycl::half* base, int K, int rows_total, int kx, int ry) {
#ifdef __SYCL_DEVICE_ONLY__
    klab_xmx::int2_v coord = {kx, ry};
    return __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
        reinterpret_cast<long>(base), K * 2 - 1, rows_total - 1, K * 2 - 1, coord);
#else
    (void)base; (void)K; (void)rows_total; (void)kx; (void)ry;
    return klab_xmx::ushort32_v{};
#endif
}

inline klab_xmx::short8_v slice8(const klab_xmx::ushort32_v& v, int mt) {
    klab_xmx::short8_v r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = static_cast<short>(v[mt * 8 + i]);
    return r;
}

inline klab_xmx::float8_v dpas_8x16x16(klab_xmx::float8_v acc, klab_xmx::short8_v a, klab_xmx::int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a; (void)b;
    return acc;
#endif
}

template <int GPI>
struct WBlk {
    klab_xmx::uint4_v cv[kNChunks];
    h2_t s2[GPI];
    h2_t c2[GPI];
};

template <bool Affine, int GS>
struct GroupedMoeKernel {
    const sycl::half* __restrict__ xh;
    const int32_t* __restrict__ order;
    const int32_t* __restrict__ passes;
    const uint8_t* __restrict__ codes;
    const sycl::half* __restrict__ scales;
    const sycl::half* __restrict__ biases;
    float* __restrict__ out;
    int N, K, groups, row_bytes, pairs;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    static constexpr int kGPI = (kBk / GS) > 0 ? (kBk / GS) : 1;
    static constexpr int kCPG = GS / kChunk;

    inline void scale_pair(const sycl::half* sp, const sycl::half* bp, int gi, h2_t& s2, h2_t& c2) const {
        const float s = static_cast<float>(sp[gi]);
        const float b = Affine ? static_cast<float>(bp[gi]) : -8.0f * s;
        const _Float16 sv = static_cast<_Float16>(16.0f * s);
        const _Float16 cv = static_cast<_Float16>(b - 16.0f * s);
        s2 = h2_t{sv, sv};
        c2 = h2_t{cv, cv};
    }

    template <int MT>
    inline void run(int expert, int first_row, int rows, int lane, int n0) const {
        constexpr int AH = MT / 4;
        const int mtiles = (rows + 7) >> 3;
        const int gn = n0 + lane;
        const size_t wrow = static_cast<size_t>(expert) * N + (gn < N ? gn : 0);
        const uint8_t* wp = codes + wrow * row_bytes;
        const sycl::half* sp = scales + wrow * groups;
        const sycl::half* bp = Affine ? (biases + wrow * groups) : scales;

        klab_xmx::float8_v acc[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = klab_xmx::float8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        auto load_w = [&](int k0, WBlk<kGPI>& w) {
            #pragma unroll
            for (int c = 0; c < kNChunks; ++c)
                w.cv[c] = *reinterpret_cast<const klab_xmx::uint4_v*>(wp + ((k0 + c * kChunk) >> 1));
            #pragma unroll
            for (int g = 0; g < kGPI; ++g) scale_pair(sp, bp, k0 / GS + g, w.s2[g], w.c2[g]);
        };

        const int kfull = K & ~(kBk - 1);
        const int kmaxa = K - 16;

        WBlk<kGPI> cur, nxt;
        if (kfull > 0) {
            load_w(0, cur);
            load_w(sycl::min(kBk, kfull - kBk), nxt);
        }

        klab_xmx::ushort32_v a_cur[AH];
        #pragma unroll
        for (int h = 0; h < AH; ++h) a_cur[h] = load_a32(xh, K, pairs, 0, first_row + h * 32);

        for (int k0 = 0; k0 < kfull; k0 += kBk) {
            WBlk<kGPI> nn;
            load_w(sycl::min(k0 + 2 * kBk, kfull - kBk), nn);

            #pragma unroll
            for (int s = 0; s < 2 * kNChunks; ++s) {
                const int c = s >> 1;
                const int wi = (s & 1) * 2;
                const int g = c / kCPG;
                const int kx = sycl::min(k0 + (s + 1) * 16, kmaxa);
                klab_xmx::ushort32_v a_nxt[AH];
                #pragma unroll
                for (int h = 0; h < AH; ++h) a_nxt[h] = load_a32(xh, K, pairs, kx, first_row + h * 32);

                const klab_xmx::int8_v b = make_b(cur.cv[c][wi], cur.cv[c][wi + 1], cur.s2[g], cur.c2[g]);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mtiles) {
                        acc[mt] = dpas_8x16x16(acc[mt], slice8(a_cur[mt >> 2], mt & 3), b);
                    }
                }
                #pragma unroll
                for (int h = 0; h < AH; ++h) a_cur[h] = a_nxt[h];
            }
            cur = nxt;
            nxt = nn;
        }

        for (int kc = kfull; kc < K; kc += kChunk) {
            const klab_xmx::uint4_v w = *reinterpret_cast<const klab_xmx::uint4_v*>(wp + (kc >> 1));
            h2_t ts2, tc2;
            scale_pair(sp, bp, kc / GS, ts2, tc2);
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                klab_xmx::ushort32_v av[AH];
                #pragma unroll
                for (int h = 0; h < AH; ++h) av[h] = load_a32(xh, K, pairs, kc + hh * 16, first_row + h * 32);
                const klab_xmx::int8_v b = make_b(w[hh * 2], w[hh * 2 + 1], ts2, tc2);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (mt < mtiles) {
                        acc[mt] = dpas_8x16x16(acc[mt], slice8(av[mt >> 2], mt & 3), b);
                    }
                }
            }
        }

        const bool col_ok = gn < N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mtiles) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = mt * 8 + i;
                    if (r < rows) {
                        const size_t orig = static_cast<size_t>(order[first_row + r]);
                        if (col_ok) out[orig * N + gn] = acc[mt][i];
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int pass_id = static_cast<int>(it.get_group(1));
        if (pass_id >= passes[0]) return;

        const int32_t* pinfo = passes + 1 + pass_id * 3;
        const int expert = pinfo[0];
        const int first_row = pinfo[1];
        const int rows = pinfo[2];

        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(it.get_local_id(1)) / kSg;
        const int n0 = (static_cast<int>(it.get_group(0)) * kSgPerWg + sg_id) * kSg;
        if (n0 >= N) return;

        if (rows > 32) run<8>(expert, first_row, rows, lane, n0);
        else run<4>(expert, first_row, rows, lane, n0);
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
    const size_t n_blocks = static_cast<size_t>((N + kWgN - 1) / kWgN);

    auto launch_gemm = [&](auto affine_tag, auto gs_tag) {
        constexpr bool kAffine = decltype(affine_tag)::value;
        constexpr int kGS = decltype(gs_tag)::value;
        using KType = GroupedMoeKernel<kAffine, kGS>;
        q.submit([&](sycl::handler& h) {
            syclex::nd_launch(
                h,
                sycl::nd_range<2>(
                    sycl::range<2>(n_blocks, static_cast<size_t>(max_passes) * (kSgPerWg * kSg)),
                    sycl::range<2>(1, kSgPerWg * kSg)),
                KType{xh, order, passes, codes, scales, biases, out, N, K, groups, row_bytes, pairs});
        });
    };

    auto dispatch_gs = [&](auto affine_tag) {
        if (group_size == 32) {
            launch_gemm(affine_tag, std::integral_constant<int, 32>{});
        } else if (group_size == 64) {
            launch_gemm(affine_tag, std::integral_constant<int, 64>{});
        } else {
            launch_gemm(affine_tag, std::integral_constant<int, 128>{});
        }
    };

    if (biases != nullptr) {
        dispatch_gs(std::true_type{});
    } else {
        dispatch_gs(std::false_type{});
    }
}

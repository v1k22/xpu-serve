// y [M, N] = gelu_tanh(x @ Wg^T) * (x @ Wu^T) on the matrix engines: the GEMM pair of a gated MLP (Gemma's) with its
// product in the epilogue, so neither [M, N] product is written and read back.
//
// The weights are packed once (geglu_pack): the gate and up rows interleave per 16 features, tile t of 16 rows being
// gate features 16 (t / 2).. for even t and the up features of the same 16 for odd t, each tile in the DPAS B order
// (lane c holds row c's 16 K values in pairs: 8 dwords). Tiles lie in panels of 32 (128 gate and 128 up features),
// each panel's K steps one after another, so a 2D block load of 16 rows of the [N K / 16, 16] dword surface brings a
// gate tile and its up tile at once, and a panel's work-groups stream one contiguous run of it.
//
// A sub-group owns MT row tiles of 8 and NQ feature tiles of 16 (2 NQ B tiles), so every A operand feeds 2 NQ DPAS and
// every B operand MT; per K step its work-group prefetches the next step's B tiles into L1, each sub-group a share.
// Work-groups walk M fastest within a panel, so a panel stays in the cache while every row block reads it. x is read
// by 2D block loads (rows past M read as zero), y written by 2D block stores (rows past M dropped). On the Arc B390 at
// K 2048, N 16384: 52.9 TFLOPS at M 832 (oneMKL's two GEMMs and the product pass: 37). Every loop of fixed count is
// unrolled: the accumulators and operand arrays must stay in registers.

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

#include <cstdint>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kL1C_L3C = 4;  // prefetch into L1 and L3
constexpr int kPanel = 32;   // B tiles of 16 rows per panel: 128 gate and 128 up features

// Row of the [N K / 16, 16] dword surface where B tile t, K step s (16 columns) starts.
inline int b_row(int t, int s, int steps) {
    return (((t / kPanel) * steps + s) * kPanel + t % kPanel) * 8;
}

// gelu_tanh(g) * u in f32: 0.5 g (1 + tanh(c (g + 0.044715 g^3))) = g * sigmoid(2 c (g + 0.044715 g^3)).
inline float gelu_mul(float g, float u) {
    constexpr float a = 2.0f * 1.4426950408889634f * 0.7978845608028654f;  // 2 c log2(e)
    constexpr float b = a * 0.044715f;
    const float t = g * sycl::fma(b, g * g, a);
    return g * u * sycl::native::recip(1.0f + sycl::native::exp2(-t));
}

// MT row tiles of 8 (rows y..) by 16 K columns (x..) of the [M, K] f16 surface, in loads of 32, 16 and 8 rows.
template <int MT, int I = 0>
inline void load_a(long base, int w, int h, int x, int y, short8_v (&a)[MT]) {
    if constexpr (I < MT) {
        const int2_v c = {x, y + 8 * I};
        if constexpr (MT - I >= 4) {
            const ushort32_v t = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            }
            load_a<MT, I + 4>(base, w, h, x, y, a);
        } else if constexpr (MT - I >= 2) {
            const ushort16_v t = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            }
            load_a<MT, I + 2>(base, w, h, x, y, a);
        } else {
            const ushort8_v t = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(base, w, h, w, c);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                a[I][r] = static_cast<short>(t[r]);
        }
    }
}

// A gate tile and its up tile (adjacent B operands) at surface row y.
inline void load_b2(long base, int h, int y, int8_v& g, int8_v& u) {
    const uint16_v t = __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, 63, h, 63, int2_v{0, y});
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g[i] = static_cast<int>(t[i]);
        u[i] = static_cast<int>(t[8 + i]);
    }
}

// L1 prefetch of V adjacent B operands at surface row y.
template <int V>
inline void prefetch_b(long base, int h, int y) {
    const int2_v c = {0, y};
    if constexpr (V == 1) {
        __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(base, 63, h, 63, c, kL1C_L3C);
    } else if constexpr (V == 2) {
        __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(base, 63, h, 63, c, kL1C_L3C);
    } else {
        __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(base, 63, h, 63, c, kL1C_L3C);
    }
}

template <int MT, int NQ, int WM, int WN, typename Y>
struct GegluKernel {
    static constexpr int kNt = 2 * NQ;              // B tiles a sub-group (gate, up per 16 features)
    static constexpr int kSgs = WM * WN;            // sub-groups a work-group
    static constexpr int kRows = WM * MT * 8;       // rows a work-group
    static constexpr int kFeats = WN * NQ * 16;     // features a work-group
    static constexpr int kPfb = (WN * kNt) / kSgs;  // B tiles each sub-group prefetches a step
    static_assert(kPfb == 1 || kPfb == 2 || kPfb == 4, "a work-group's B tiles split evenly, 1, 2 or 4 a sub-group");
    static_assert(kPanel % (WN * kNt) == 0, "a work-group's B tiles lie in one panel");

    const half* x;
    const uint32_t* wp;
    Y* y;
    int m, n, k, m_blocks;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    // MV of the MT row tiles computed (the rest lie past M).
    template <int MV>
    void body(int sgid, int lane, int nb, int m0, int f0) const {
        const int t0 = (f0 / 16) * 2;            // this sub-group's first B tile
        const int tw0 = (nb * kFeats / 16) * 2;  // the work-group's first B tile
        const auto xb = reinterpret_cast<long>(x);
        const auto wb = reinterpret_cast<long>(wp);
        const int xw = k * 2 - 1;
        const int xh = m - 1;
        const int wh = (n / 8) * (k / 2) - 1;  // rows of the [N K / 16, 16] dword surface
        const int steps = k / 16;

        float8_v acc[MV][kNt];
        #pragma unroll
        for (int i = 0; i < MV; ++i) {
            #pragma unroll
            for (int j = 0; j < kNt; ++j)
                acc[i][j] = 0.0f;
        }
        prefetch_b<kPfb>(wb, wh, b_row(tw0 + sgid * kPfb, 0, steps));
        for (int s = 0; s < steps; ++s) {
            if (s + 1 < steps) prefetch_b<kPfb>(wb, wh, b_row(tw0 + sgid * kPfb, s + 1, steps));
            short8_v a[MV];
            load_a<MV>(xb, xw, xh, s * 16, m0, a);
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                int8_v g;
                int8_v u;
                load_b2(wb, wh, b_row(t0 + 2 * q, s, steps), g, u);
                #pragma unroll
                for (int i = 0; i < MV; ++i) {
                    acc[i][2 * q] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[i][2 * q], a[i], g);
                }
                #pragma unroll
                for (int i = 0; i < MV; ++i) {
                    acc[i][2 * q + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[i][2 * q + 1], a[i], u);
                }
            }
        }
        // acc[i][2 q] (gate) and acc[i][2 q + 1] (up): element r is row m0 + 8 i + r, lane l feature f0 + 16 q + l
        const auto yb = reinterpret_cast<long>(y);
        const int yw = n * 2 - 1;
        #pragma unroll
        for (int i = 0; i < MV; ++i) {
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if constexpr (std::is_same_v<Y, half>) {  // 8 x 16 block stores; rows past M are dropped
                    ushort8_v o;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        o[r] = sycl::bit_cast<uint16_t>(
                            static_cast<half>(gelu_mul(acc[i][2 * q][r], acc[i][2 * q + 1][r])));
                    }
                    __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(yb, yw, xh, yw, int2_v{f0 + 16 * q, m0 + 8 * i},
                                                                       o);
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int row = m0 + 8 * i + r;
                        if (row < m)
                            y[static_cast<int64_t>(row) * n + f0 + 16 * q + lane] =
                                gelu_mul(acc[i][2 * q][r], acc[i][2 * q + 1][r]);
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sm = sgid / WN;
        const int sn = sgid % WN;
        const auto wg = static_cast<int>(it.get_group(0));
        const int mb = wg % m_blocks;  // M fastest within a panel
        const int nb = wg / m_blocks;
        const int m0 = mb * kRows + sm * MT * 8;
        const int f0 = nb * kFeats + sn * NQ * 16;
        const int valid = (m - m0 + 7) / 8;  // row tiles before M
        if (valid <= 0) return;
        if constexpr (MT == 6) {
            if (valid <= 2) return body<2>(sgid, lane, nb, m0, f0);
            if (valid <= 4) return body<4>(sgid, lane, nb, m0, f0);
        }
        body<MT>(sgid, lane, nb, m0, f0);
    }
};

template <int MT, int NQ, int WM, int WN, typename Y>
void geglu_t(sycl::queue& q, const half* x, const uint32_t* wp, Y* y, int m, int n, int k) {
    using K = GegluKernel<MT, NQ, WM, WN, Y>;
    const int m_blocks = (m + K::kRows - 1) / K::kRows;
    const size_t wgs = static_cast<size_t>(m_blocks) * static_cast<size_t>(n / K::kFeats);
    constexpr size_t local = K::kSgs * kSg;
    syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local), K{x, wp, y, m, n, k, m_blocks});
}

}  // namespace

bool geglu_gemm_fits(int64_t m, int64_t n, int64_t k) {
    // Whole panels, rows of x of at least 64 bytes, the 2D block limits (2^24 bytes or rows a surface); past 64 rows
    // (below, the GEMM pair is bound by streaming the weights, which the few-row paths do)
    return m > 64 && m < (int64_t{1} << 24) && n % 256 == 0 && k % 32 == 0 && k * 2 < (int64_t{1} << 24) &&
           n * 2 < (int64_t{1} << 24) && (n / 8) * (k / 2) < (int64_t{1} << 24);
}

size_t geglu_packed_bytes(int64_t n, int64_t k) {
    return static_cast<size_t>(2 * n * k) * sizeof(half);
}

void geglu_pack(sycl::queue& q, const half* wg, const half* wu, void* packed, int64_t n, int64_t k) {
    auto* wp = static_cast<uint32_t*>(packed);
    const int steps = static_cast<int>(k / 16);
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n * k)), [=](sycl::id<1> id) {
        const size_t o = id[0];
        const auto c = static_cast<int>(o % 16);
        const auto i = static_cast<int>((o / 16) % 8);
        const size_t blk = o / 128;  // (panel * steps + s) * kPanel + tile within the panel
        const size_t t = (blk / (static_cast<size_t>(kPanel) * steps)) * kPanel + blk % kPanel;
        const auto s = static_cast<int64_t>((blk / kPanel) % steps);
        const half* src = (t & 1) != 0 ? wu : wg;
        const int64_t at = static_cast<int64_t>((t / 2) * 16 + c) * k + s * 16 + 2 * i;
        wp[o] = sycl::bit_cast<uint16_t>(src[at]) | (uint32_t{sycl::bit_cast<uint16_t>(src[at + 1])} << 16);
    });
}

template <typename Y>
void geglu_gemm(sycl::queue& q, const half* x, const void* packed, Y* y, int64_t m, int64_t n, int64_t k) {
    XS_CHECK(geglu_gemm_fits(m, n, k), "geglu_gemm: M ", m, ", N ", n, ", K ", k, " do not fit");
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    XS_CHECK(aligned(x) && aligned(packed) && aligned(y), "geglu_gemm: operands not 64-byte aligned");
    const auto* wp = static_cast<const uint32_t*>(packed);
    const auto mi = static_cast<int>(m);
    const auto ni = static_cast<int>(n);
    const auto ki = static_cast<int>(k);
    // Measured on the Arc B390 at K 2048, N 16384: work-groups of 2 x 8 sub-groups over 96 rows and 256 features past
    // 640 rows, 4 x 4 over 192 and 128 below (fewer row blocks, each panel read from memory by fewer of them)
    if (m > 640) return geglu_t<6, 2, 2, 8, Y>(q, x, wp, y, mi, ni, ki);
    geglu_t<6, 2, 4, 4, Y>(q, x, wp, y, mi, ni, ki);
}

template void geglu_gemm<half>(sycl::queue&, const half*, const void*, half*, int64_t, int64_t, int64_t);
template void geglu_gemm<float>(sycl::queue&, const half*, const void*, float*, int64_t, int64_t, int64_t);

}  // namespace xs::sycl_be

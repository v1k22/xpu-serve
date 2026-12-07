// y [M, N] = x [M, K] @ W^T on the matrix engines for f16 weights packed once, with the epilogue fused (store f16 or
// f32, accumulate into an f32 y, add a bias, or gelu_tanh(acc + bias) to f16), several weights that read one x
// ("parts": an attention's q, k and v) in one launch.
//
// Packed layout (packed_gemm_pack): every part's rows padded with zeros to a multiple of 128, the parts one after
// another; tile t = 16 rows of W (counted over the parts), each 16-column K slice of a tile one DPAS B operand (16 K x
// 16 columns in K pairs, 512 bytes), stored panel-major with 8 tiles (128 columns) a panel:
//     wp[(((t / 8) * K/16 + s) * 8 + t % 8) * 128 + i * 16 + c] = {W[16 t + c][16 s + 2 i], W[16 t + c][16 s + 2 i +
//     1]}
// so a work-group's B operands of one K step are 4 KB runs, and one 2D block load of 16 rows of 16 dwords brings two
// adjacent tiles.
//
// A sub-group owns MT row tiles of 8 and 4 column tiles of 16 (192 of the 256 registers at MT 6); WM x WN sub-groups
// a work-group, which walk M fastest. Per K step: A by 2D block loads of x (through L1, no local memory), two 1 KB B
// loads each followed by its 2 MT DPAS, the work-group's next B step prefetched into L1. Rows past M: sub-groups
// wholly past leave, a partial one runs a 2- or 4-row-tile body; columns past a part's N are dropped by the stores.
// The work-group shape per shape is what measured best on the Arc B390 (choose); configurations that would split K
// between work-groups (adding partial sums with atomics, so the result's rounding would depend on their order) are
// not taken: packed_gemm_fits refuses those shapes, which stay on oneMKL. Every loop of fixed count is unrolled.

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {
namespace xg {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kL1C_L3C = 4;  // LSC_LDCC_L1C_L3C: prefetch into L1 and L3
constexpr int kPanel = 8;    // B tiles (16 W rows) per panel: 128 columns
constexpr int kMaxParts = 4;

enum Epi : int {
    kF16 = 0,     // y f16 = acc (+ bias)
    kF32 = 1,     // y f32 = acc (+ bias)
    kAccF32 = 2,  // y f32 += acc (+ bias)
    kGeluF16 = 3  // y f16 = gelu_tanh(acc (+ bias))
};

// One weight of a launch, as packed (pack) and as written: y [M, ldy] (f16 or f32 by the epilogue), bias [n] f32 or
// null. `block`: y 64-byte aligned and ldy * sizeof(element) a multiple of 16 bytes, at least 64 (2D block stores);
// otherwise per-lane stores.
struct Part {
    void* y = nullptr;
    const float* bias = nullptr;
    int n = 0;
    int ldy = 0;
};

struct Parts {  // device copy of a launch's parts
    void* y[kMaxParts];
    const float* bias[kMaxParts];
    int n[kMaxParts];
    int ldy[kMaxParts];
    int tile_end[kMaxParts];  // packed tiles through part p
    int block[kMaxParts];
    int count;
};

inline int padded_n(int n) {
    return (n + kPanel * 16 - 1) / (kPanel * 16) * (kPanel * 16);
}

// Bytes of the packed weights of parts with these N at this K.
inline size_t packed_bytes(const std::vector<int>& ns, int k) {
    size_t rows = 0;
    for (int n : ns)
        rows += static_cast<size_t>(padded_n(n));
    return rows * static_cast<size_t>(k) * sizeof(half);
}

// Device pack of the parts' weights (w[p]: [ns[p], K] f16 row-major) into `packed` (packed_bytes(ns, k)).
inline void pack(sycl::queue& q, const std::vector<const half*>& w, const std::vector<int>& ns, int k, void* packed) {
    auto* wp = static_cast<uint32_t*>(packed);
    const int steps = k / 16;
    size_t tile0 = 0;
    for (size_t p = 0; p < w.size(); ++p) {
        const half* src = w[p];
        const int n = ns[p];
        const size_t tiles = static_cast<size_t>(padded_n(n)) / 16;
        uint32_t* dst = wp + tile0 * 8 * static_cast<size_t>(k);  // 8 K/2 dwords x 16 lanes per tile and K step...
        q.parallel_for(sycl::range<1>(tiles * 8 * static_cast<size_t>(k)), [=](sycl::id<1> id) {
            const size_t o = id[0];  // within this part (its tiles are whole panels)
            const int c = static_cast<int>(o % 16);
            const int i = static_cast<int>((o / 16) % 8);
            const size_t blk = o / 128;  // (panel * steps + s) * kPanel + tile within the panel
            const size_t t = (blk / (static_cast<size_t>(kPanel) * steps)) * kPanel + blk % kPanel;
            const int s = static_cast<int>((blk / kPanel) % steps);
            const size_t row = t * 16 + c;
            uint32_t v = 0;
            if (row < static_cast<size_t>(n)) {
                const size_t at = row * k + static_cast<size_t>(s) * 16 + 2 * i;
                v = sycl::bit_cast<uint16_t>(src[at]) | (uint32_t{sycl::bit_cast<uint16_t>(src[at + 1])} << 16);
            }
            dst[o] = v;
        });
        tile0 += tiles;
    }
}

// Row of the [tiles * K / 2, 16] dword surface where B tile t, K step s starts.
inline int b_row(int t, int s, int steps) {
    return (((t / kPanel) * steps + s) * kPanel + t % kPanel) * 8;
}

// gelu_tanh(v) = 0.5 v (1 + tanh(c (v + 0.044715 v^3))) = v * sigmoid(2 c (v + 0.044715 v^3)), f32.
inline float gelu_tanh(float v) {
    constexpr float a = 2.0f * 1.4426950408889634f * 0.7978845608028654f;  // 2 c log2(e)
    constexpr float b = a * 0.044715f;
    const float t = v * sycl::fma(b, v * v, a);
    return v * sycl::native::recip(1.0f + sycl::native::exp2(-t));
}

// MT row tiles of 8 (rows y ..) x 16 K columns (x ..) of the [M, K] f16 surface, in loads of 32, 16 and 8 rows.
template <int MT, int I = 0>
inline void load_a(long base, int w, int h, int x, int y, short8_v (&a)[MT]) {
    if constexpr (I < MT) {
        const int2_v c = {x, y + 8 * I};
        if constexpr (MT - I >= 4) {
            const ushort32_v t = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            load_a<MT, I + 4>(base, w, h, x, y, a);
        } else if constexpr (MT - I >= 2) {
            const ushort16_v t = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            load_a<MT, I + 2>(base, w, h, x, y, a);
        } else {
            const ushort8_v t = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(base, w, h, w, c);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                a[I][r] = static_cast<short>(t[r]);
        }
    }
}

// Two adjacent B operands at surface row y.
inline void load_b2(long base, int h, int y, int8_v& b0, int8_v& b1) {
    const uint16_v t = __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, 63, h, 63, int2_v{0, y});
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        b0[i] = static_cast<int>(t[i]);
        b1[i] = static_cast<int>(t[8 + i]);
    }
}

template <int V>
inline void prefetch_b(long base, int h, int y) {
    const int2_v c = {0, y};
    if constexpr (V == 1)
        __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(base, 63, h, 63, c, kL1C_L3C);
    else if constexpr (V == 2)
        __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(base, 63, h, 63, c, kL1C_L3C);
    else
        __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(base, 63, h, 63, c, kL1C_L3C);
}

template <int MT, int WM, int WN, int EPI, bool BIAS, bool ATOMIC>
struct GemmKernel {
    static constexpr int NT = 4;              // column tiles of 16 per sub-group
    static constexpr int SGS = WM * WN;       // sub-groups per work-group
    static constexpr int ROWS = WM * MT * 8;  // rows per work-group
    static constexpr int TILES = WN * NT;     // column tiles per work-group
    static constexpr int PFB = TILES / SGS;   // B tiles each sub-group prefetches per step
    static_assert(PFB == 1 || PFB == 2 || PFB == 4, "a work-group's B tiles split evenly, 1, 2 or 4 a sub-group");
    static_assert(TILES % kPanel == 0 || kPanel % TILES == 0, "work-groups cover whole panels");
    static_assert(!ATOMIC || EPI == kAccF32, "split K only accumulates");

    const half* x;
    const uint32_t* wp;
    Parts parts;
    int m, k, tiles, m_blocks, n_blocks, split_steps;
    int n_group;  // work-group order: M fastest, then N within groups of n_group column blocks, then the K split,
    int splits;   // then the group
    // Tail split (full_wgs > 0): the first full_wgs work-group tiles run whole K; the remaining tiles (the last,
    // partial wave) run in tail_split K ranges of tail_steps, adding with atomics.
    int full_wgs, tail_split, tail_steps;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<256>};
    }

    template <int MV>
    void body(int sgid, int lane, int t0, int tw0, int m0, int s0, int s1, bool first_split, bool use_atomic) const {
        const long xb = reinterpret_cast<long>(x);
        const long wb = reinterpret_cast<long>(wp);
        const int xw = k * 2 - 1;
        const int xh = m - 1;
        const int steps = k / 16;
        const int wh = tiles * (k / 2) - 1;  // rows of the [tiles * K / 2, 16] dword surface
        const auto prefetch_step = [&](int s) { prefetch_b<PFB>(wb, wh, b_row(tw0 + sgid * PFB, s, steps)); };

        float8_v acc[MV][NT];
        #pragma unroll
        for (int i = 0; i < MV; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                acc[i][j] = 0.0f;

        prefetch_step(s0);
        for (int s = s0; s < s1; ++s) {
            if (s + 1 < s1) prefetch_step(s + 1);
            short8_v a[MV];
            load_a<MV>(xb, xw, xh, s * 16, m0, a);
            #pragma unroll
            for (int j = 0; j < NT; j += 2) {
                int8_v b0, b1;
                load_b2(wb, wh, b_row(t0 + j, s, steps), b0, b1);
                #pragma unroll
                for (int i = 0; i < MV; ++i)
                    acc[i][j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[i][j], a[i], b0);
                #pragma unroll
                for (int i = 0; i < MV; ++i)
                    acc[i][j + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[i][j + 1], a[i], b1);
            }
        }

        // The part of this sub-group's tiles (parts are whole panels; a sub-group's 4 tiles lie in one panel).
        // (selected with constant indices: a dynamically indexed kernel argument is copied to private memory)
        void* yv = parts.y[0];
        const float* bp = parts.bias[0];
        int n = parts.n[0], ldy = parts.ldy[0], tb = 0, blk = parts.block[0];
        #pragma unroll
        for (int i = 1; i < kMaxParts; ++i) {
            if (i < parts.count && t0 >= parts.tile_end[i - 1]) {
                yv = parts.y[i];
                bp = parts.bias[i];
                n = parts.n[i];
                ldy = parts.ldy[i];
                tb = parts.tile_end[i - 1];
                blk = parts.block[i];
            }
        }
        const int c0 = (t0 - tb) * 16;  // first column within the part
        const bool block = blk != 0;
        float bias[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = c0 + 16 * j + lane;
            bias[j] = (BIAS && bp != nullptr && (!ATOMIC || first_split) && col < n) ? bp[col]
                                                                                     : 0.0f;  // a part may have none
        }
        // acc[i][j]: element r = row m0 + 8 i + r, lane l = column c0 + 16 j + l
        if constexpr (EPI == kF16 || EPI == kGeluF16) {
            half* y = static_cast<half*>(yv);
            const long yb = reinterpret_cast<long>(y);
            #pragma unroll
            for (int i = 0; i < MV; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    ushort8_v o;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float v = acc[i][j][r] + bias[j];
                        if constexpr (EPI == kGeluF16) v = gelu_tanh(v);
                        o[r] = sycl::bit_cast<unsigned short>(static_cast<half>(v));
                    }
                    if (block) {
                        __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(yb, n * 2 - 1, xh, ldy * 2 - 1,
                                                                           int2_v{c0 + 16 * j, m0 + 8 * i}, o);
                    } else {
                        const int col = c0 + 16 * j + lane;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + 8 * i + r;
                            if (row < m && col < n)
                                y[static_cast<size_t>(row) * ldy + col] = sycl::bit_cast<half>(o[r]);
                        }
                    }
                }
        } else {
            float* y = static_cast<float*>(yv);
            const long yb = reinterpret_cast<long>(y);
            #pragma unroll
            for (int i = 0; i < MV; ++i)
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int2_v c = {c0 + 16 * j, m0 + 8 * i};
                    const int col = c0 + 16 * j + lane;
                    if (ATOMIC && use_atomic) {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + 8 * i + r;
                            if (row < m && col < n) {
                                sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    ref(y[static_cast<size_t>(row) * ldy + col]);
                                ref.fetch_add(acc[i][j][r] + bias[j]);
                            }
                        }
                    } else if (block) {
                        uint8_v o;
                        if constexpr (EPI == kAccF32) {
                            const uint8_v old =
                                __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(yb, n * 4 - 1, xh, ldy * 4 - 1, c);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                o[r] = sycl::bit_cast<unsigned>(sycl::bit_cast<float>(old[r]) + acc[i][j][r] + bias[j]);
                        } else {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                o[r] = sycl::bit_cast<unsigned>(acc[i][j][r] + bias[j]);
                        }
                        __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(yb, n * 4 - 1, xh, ldy * 4 - 1, c, o);
                    } else {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + 8 * i + r;
                            if (row < m && col < n) {
                                float& out = y[static_cast<size_t>(row) * ldy + col];
                                out = (EPI == kAccF32 ? out : 0.0f) + acc[i][j][r] + bias[j];
                            }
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
        const int wg = static_cast<int>(it.get_group(0));
        const int steps = k / 16;
        int mb, nb, ks, s0, s1;
        bool use_atomic;
        if (full_wgs > 0) {
            int tile = wg;
            ks = 0;
            s0 = 0;
            s1 = steps;
            use_atomic = false;
            if (wg >= full_wgs) {
                const int r = wg - full_wgs;
                const int rem = m_blocks * n_blocks - full_wgs;
                tile = full_wgs + r % rem;
                ks = r / rem;
                s0 = ks * tail_steps;
                s1 = sycl::min(steps, s0 + tail_steps);
                use_atomic = true;
            }
            mb = tile % m_blocks;
            nb = tile / m_blocks;
        } else {
            const int ng = sycl::min(n_group, n_blocks);
            mb = wg % m_blocks;
            int r = wg / m_blocks;
            const int nbg = r % ng;
            r /= ng;
            ks = r % splits;
            nb = (r / splits) * ng + nbg;
            if (nb >= n_blocks) return;
            s0 = ks * split_steps;
            s1 = sycl::min(steps, s0 + split_steps);
            use_atomic = splits > 1;
        }
        const int m0 = mb * ROWS + sm * MT * 8;
        const int tw0 = nb * TILES;
        const int t0 = tw0 + sn * NT;
        const int valid = (m - m0 + 7) / 8;  // row tiles before M
        if (valid <= 0 || t0 >= tiles || s0 >= s1) return;
        // a sub-group with fewer valid row tiles than MT runs a 2- or 4-tile body
        if constexpr (MT > 2) {
            if (valid <= 2) return body<2>(sgid, lane, t0, tw0, m0, s0, s1, ks == 0, use_atomic);
        }
        if constexpr (MT > 4) {
            if (valid <= 4) return body<4>(sgid, lane, t0, tw0, m0, s0, s1, ks == 0, use_atomic);
        }
        body<MT>(sgid, lane, t0, tw0, m0, s0, s1, ks == 0, use_atomic);
    }
};

inline Parts make_parts(const std::vector<Part>& ps, int epi) {
    Parts d{};
    d.count = static_cast<int>(ps.size());
    int tiles = 0;
    const int es = (epi == kF16 || epi == kGeluF16) ? 2 : 4;
    for (size_t p = 0; p < ps.size(); ++p) {
        d.y[p] = ps[p].y;
        d.bias[p] = ps[p].bias;
        d.n[p] = ps[p].n;
        d.ldy[p] = ps[p].ldy;
        tiles += padded_n(ps[p].n) / 16;
        d.tile_end[p] = tiles;
        const size_t row_bytes = static_cast<size_t>(ps[p].ldy) * es;
        d.block[p] = reinterpret_cast<uintptr_t>(ps[p].y) % 64 == 0 && row_bytes % 16 == 0 && row_bytes >= 64 &&
                     static_cast<size_t>(ps[p].n) * es >= 64;
    }
    return d;
}

// One launch with an explicit work-group shape, K split (split > 1: f32 accumulate only, f32 atomics) and work-group
// order (n_group column blocks per group; 0: all).
// split < 0: tail split (the whole waves of work-group tiles run whole K, the last partial wave's tiles split K to fill
// the GPU; f32 accumulate only).
template <int MT, int WM, int WN>
sycl::event launch_cfg(sycl::queue& q, const half* x, const void* packed, const std::vector<Part>& ps, int m, int k,
                       int epi, bool bias, int split, int n_group = 0) {
    const Parts d = make_parts(ps, epi);
    const int tiles = d.tile_end[d.count - 1];
    constexpr int ROWS = WM * MT * 8;
    constexpr int TILES = WN * 4;
    const int m_blocks = (m + ROWS - 1) / ROWS;
    const int n_blocks = (tiles + TILES - 1) / TILES;
    const int steps = k / 16;
    if (epi != kAccF32) split = 1;
    int full_wgs = 0, tail_split = 1, tail_steps = steps;
    if (split < 0) {                                 // tail split
        const int resident = 12 * (32 / (WM * WN));  // work-groups the B390 holds at once
        const int t = m_blocks * n_blocks;
        const int rem = t % resident;
        tail_split = rem > 0 ? std::min(resident / rem, steps) : 1;
        if (t >= resident && tail_split > 1) {
            full_wgs = t - rem;
            tail_steps = (steps + tail_split - 1) / tail_split;
            tail_split = (steps + tail_steps - 1) / tail_steps;
        } else {
            tail_split = 1;
        }
        split = 1;
    }
    split = std::max(1, std::min(split, steps));
    const int split_steps = (steps + split - 1) / split;
    split = (steps + split_steps - 1) / split_steps;
    n_group = n_group > 0 ? std::min(n_group, n_blocks) : n_blocks;
    const int groups = (n_blocks + n_group - 1) / n_group;
    size_t wgs = static_cast<size_t>(m_blocks) * n_group * groups * split;
    if (full_wgs > 0)
        wgs = static_cast<size_t>(full_wgs) + static_cast<size_t>(m_blocks * n_blocks - full_wgs) * tail_split;
    constexpr size_t local = WM * WN * 16;
    const sycl::nd_range<1> range(wgs * local, local);
    const auto* wp = static_cast<const uint32_t*>(packed);
#define XG_GO(E, B, A)                                                                                                 \
    return q.parallel_for(                                                                                             \
        range, GemmKernel<MT, WM, WN, E, B, A>{x, wp, d, m, k, tiles, m_blocks, n_blocks, split_steps, n_group, split, \
                                               full_wgs, tail_split, tail_steps})
    switch (epi) {
        case kF16:
            if (bias) XG_GO(kF16, true, false);
            XG_GO(kF16, false, false);
        case kF32:
            if (bias) XG_GO(kF32, true, false);
            XG_GO(kF32, false, false);
        case kAccF32:
            if (split > 1 || full_wgs > 0) {
                if (bias) XG_GO(kAccF32, true, true);
                XG_GO(kAccF32, false, true);
            }
            if (bias) XG_GO(kAccF32, true, false);
            XG_GO(kAccF32, false, false);
        default:
            if (bias) XG_GO(kGeluF16, true, false);
            XG_GO(kGeluF16, false, false);
    }
#undef XG_GO
}

// Work-group shape, K split and order of a launch.
struct Config {
    int mt = 6, wm = 4, wn = 4;  // row tiles of 8 per sub-group; sub-groups per work-group (WM x WN)
    int split = 1;               // K split (f32 accumulate only); -1: tail split (launch_cfg)
    int n_group = 0;             // column blocks per group of the work-group order (0: all)
};

// The choice per shape, from the measurements on the Arc B390 (12 Xe cores, 384 threads at 256 GRF, 16 MB cache) with
// cold weights: the pi0.5 shapes by name (N of the parts summed, K, epilogue class, M), a rule for the rest.
inline Config choose(int m, const std::vector<Part>& ps, int k, int epi) {
    int n = 0, tiles = 0;
    for (const Part& p : ps) {
        n += p.n;
        tiles += padded_n(p.n) / 16;
    }
    const bool acc = epi == kAccF32;
    const bool f16 = epi == kF16;
    const bool gelu = epi == kGeluF16;
    const int steps = k / 16;
    // prefix (Gemma 2B) at 1-3 cameras, M 320 / 576 / 832
    if (acc && n == 2048 && k == 16384) {  // down-proj: K split in 1024-column chunks (x + W chunk + y stay cached)
        if (m > 640) return {6, 2, 8, 16, 2};
        if (m > 448) return {6, 4, 4, 16, 0};
        return {6, 4, 2, 16, 0};
    }
    if (acc && n == 2048 && k == 2048) {  // o-proj: 1.5 waves of tiles at M 832, the last half wave split in two
        if (m > 640) return {6, 2, 8, -1, 0};
        return m > 448 ? Config{6, 4, 4, 1, 0} : Config{6, 4, 2, 1, 0};
    }
    if (f16 && n == 2560 && k == 2048) {  // q, k, v
        if (m > 640) return {6, 2, 8, 1, 0};
        if (m > 448) return {5, 4, 4, 1, 0};
        return {6, 4, 4, 1, 0};
    }
    // SigLIP at M 256 / 512 / 768
    if (gelu && n == 4304 && k == 1152) return m > 640 ? Config{6, 4, 4, 1, 0} : Config{4, 4, 4, 1, 0};  // fc1
    if (acc && n == 1152 && k == 4304) {                                                                 // fc2
        if (m > 640) return {6, 4, 2, 4, 0};
        if (m > 384) return {5, 4, 2, 3, 0};
        return {6, 4, 2, 2, 0};
    }
    if (f16 && n == 3456 && k == 1152)  // q, k, v
        return m > 640 || m <= 384 ? Config{6, 4, 2, 1, 0} : Config{6, 4, 4, 1, 0};
    if (acc && n == 1152 && k == 1152) return m > 640 ? Config{6, 4, 2, 1, 0} : Config{5, 4, 2, 1, 0};  // o-proj
    // Any other shape: 48-row sub-groups; work-groups of 96 x 512 columns past 640 rows with many columns, else
    // 192 x 256 or 192 x 128; long-K accumulations split into 1024-column chunks, short-of-a-wave ones into up to 4,
    // others past a wave split their last partial wave.
    Config c;
    c.wn = tiles >= 128 ? 4 : 2;
    if (m > 640 && tiles >= 128) c = {6, 2, 8, 1, 0};
    const int units = (m + 47) / 48 * (tiles / 4);
    if (acc && k >= 8192)
        c.split = steps / 64;
    else if (acc && k >= 4096 && units < 384)
        c.split = std::min(4, std::max(2, steps / 64));
    else if (acc && units >= 384)
        c.split = -1;
    return c;
}

}  // namespace xg

int epi_of(PackedEpi e) {
    return static_cast<int>(e);
}

std::vector<xg::Part> parts_of(std::span<const PackedPart> parts) {
    std::vector<xg::Part> ps;
    for (const PackedPart& p : parts) {
        ps.push_back(xg::Part{p.y, p.bias, static_cast<int>(p.n), static_cast<int>(p.ldy)});
    }
    return ps;
}

}  // namespace

size_t packed_gemm_bytes(std::span<const int64_t> ns, int64_t k) {
    std::vector<int> n;
    for (const int64_t v : ns)
        n.push_back(static_cast<int>(v));
    return xg::packed_bytes(n, static_cast<int>(k));
}

void packed_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                      void* packed) {
    std::vector<const half*> ws(w.begin(), w.end());
    std::vector<int> n;
    for (const int64_t v : ns)
        n.push_back(static_cast<int>(v));
    xg::pack(q, ws, n, static_cast<int>(k), packed);
}

bool packed_gemm_fits(int64_t m, std::span<const int64_t> ns, int64_t k, PackedEpi epi) {
    if (ns.empty() || ns.size() > static_cast<size_t>(xg::kMaxParts) || m <= kQuantGemmMaxRows || k % 16 != 0 ||
        k * 2 < 64 || k * 2 >= (int64_t{1} << 24) || m >= (int64_t{1} << 24))
        return false;
    int64_t tiles = 0;
    std::vector<xg::Part> ps;
    for (const int64_t n : ns) {
        if (n <= 0 || n * 4 >= (int64_t{1} << 24)) return false;
        tiles += xg::padded_n(static_cast<int>(n)) / 16;
        ps.push_back(xg::Part{nullptr, nullptr, static_cast<int>(n), static_cast<int>(n)});
    }
    if (tiles * (k / 2) >= (int64_t{1} << 24)) return false;
    const xg::Config c = xg::choose(static_cast<int>(m), ps, static_cast<int>(k), epi_of(epi));
    return c.split == 1;  // no K split: the same sums in the same order every run
}

void packed_gemm(sycl::queue& q, const half* x, const void* packed, std::span<const PackedPart> parts, int64_t m,
                 int64_t k, PackedEpi epi) {
    std::vector<int64_t> ns;
    for (const PackedPart& p : parts)
        ns.push_back(p.n);
    XS_CHECK(packed_gemm_fits(m, ns, k, epi), "packed_gemm: M ", m, ", K ", k, " do not fit");
    XS_CHECK(reinterpret_cast<uintptr_t>(x) % 64 == 0 && reinterpret_cast<uintptr_t>(packed) % 64 == 0,
             "packed_gemm: x and the packed weights must be 64-byte aligned");
    const std::vector<xg::Part> ps = parts_of(parts);
    bool bias = false;
    for (const xg::Part& p : ps)
        bias = bias || p.bias != nullptr;
    const xg::Config c = xg::choose(static_cast<int>(m), ps, static_cast<int>(k), epi_of(epi));
    const auto mi = static_cast<int>(m);
    const auto ki = static_cast<int>(k);
    const int e = epi_of(epi);
    switch (c.mt * 100 + c.wm * 10 + c.wn) {
        case 628:
            xg::launch_cfg<6, 2, 8>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        case 642:
            xg::launch_cfg<6, 4, 2>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        case 544:
            xg::launch_cfg<5, 4, 4>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        case 542:
            xg::launch_cfg<5, 4, 2>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        case 444:
            xg::launch_cfg<4, 4, 4>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        case 428:
            xg::launch_cfg<4, 2, 8>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
        default:
            xg::launch_cfg<6, 4, 4>(q, x, packed, ps, mi, ki, e, bias, 1, c.n_group);
            return;
    }
}

}  // namespace xs::sycl_be

// 2D convolutions on the matrix engines (DPAS, 2D block loads; sycl_xmx.h): a 3x3 with padding 1 or a 1x1, stride 1,
// batch 1, NCHW, x f32 and the weights f16 packed once (conv_xmx_pack), optionally over x's nearest 2x upsampling
// (graph.h Conv2dAttrs::upsample) without that map. 57 to 91 TFLOPS on the Arc Pro B60 over a VAE decoder's shapes,
// where unfolding patches and oneMKL GEMMs (sycl_conv.cpp) ran 4 to 27.
//
//   out[o, i, j] = bias[o] + sum_{c, di, dj} w[o, c, di, dj] x[c, i + di - 1, j + dj - 1]     (zero outside x)
//   up2: x is [C, H/2, W/2] and the convolution reads its nearest-neighbour 2x upsampling x[c, i/2, j/2].
//
// GEMM view: M = pixels, N = output channels, K = (16-channel block, tap). DPAS: A = 8 pixels x 16 input channels,
// B = 16 input channels x 16 output channels (the packed weights), accumulator 8 pixels x 16 outputs (lane = output).
//  - A sub-group owns R output rows x 16 columns x NO * 16 output channels (R x 2 x NO accumulators); a work-group of
//    SR x SC sub-groups owns SR * R rows x SC * 16 columns of one output group. Shipped: R 1 x NO 6 (96 outputs) for
//    O a multiple of 96 (4 x 4 sub-groups, or 4 x 8 for a plain 3x3 from 576 input channels: one work-group a core);
//    R 2 x NO 3 for O = 144; R 2 x NO 1 otherwise (conv_out, 16).
//  - Per block of 16 input channels the work-group stages its rows and columns plus a one-pixel halo into SLM as f16,
//    pixel-major ([row][column][16 channels], 32 bytes a pixel), so that the A tile of any tap is 256 contiguous bytes
//    and two (16 pixels) one 512-byte SLM block read. A staging task is 16 channels x 16 source pixels (lane = pixel):
//    f32 x by 16 per-lane loads (one channel each, 64 coalesced bytes), f16 x by one 2D block load. up2 stages the
//    half-resolution rows with every column written twice: output row i + di - 1 is read from staged row
//    (i + di + 1) / 2.
//  - The weights are packed once (conv_xmx_pack) as DPAS B operands, [output group][channel block][tap][tile] x 512
//    bytes, read through L1 by 2D block loads (two tiles a load) and prefetched into L1 two channel blocks ahead.
//  - Staging buffers: a ring of three with a split barrier waited one block late (the attention kernel's scheme): in
//    block cb a sub-group computes from buffer cb % 3, waits for everybody's arrival from block cb - 1, stages its
//    share of block cb + 2 and arrives.
//  - Out: per 16 x 16 block the accumulators (lane = output) go through SLM to rows of 16 pixels and leave by 2D block
//    stores (per-lane 64-byte row stores when a channel's pitch reaches 2^24 bytes, the 2D messages' limit).
// No atomics, fixed reduction order: bit-identical run to run.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/encoder/sycl_conv.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

// ---- device helpers (the host pass sees inert stubs) ----

inline float8_v dpas(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a, (void)b;
    return acc;
#endif
}

// two 8 x 16 f16 tiles (512 bytes) at p in SLM: elements 0..7 the first (p[i * 16 + l]), 8..15 the second
inline short16_v slm_read2(const half* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_bit_cast(short16_v, __builtin_IB_simd_block_read_16_local_h((const XS_SLM unsigned short*)p));
#else
    (void)p;
    return short16_v{};
#endif
}
inline short8_v lo8(short16_v x) {
    return __builtin_shufflevector(x, x, 0, 1, 2, 3, 4, 5, 6, 7);
}
inline short8_v hi8(short16_v x) {
    return __builtin_shufflevector(x, x, 8, 9, 10, 11, 12, 13, 14, 15);
}

// 512 bytes at p in SLM: dword j of lane l = p[j * 16 + l]
inline uint8_v slm_read_u8(const float* p) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_SubgroupBlockReadINTEL<uint8_v>((const XS_SLM uint32_t*)p);
#else
    (void)p;
    return uint8_v{};
#endif
}

inline void slm_store_u8(void* p, uint8_v v) {  // per lane: 8 dwords at its own p
#ifdef __SYCL_DEVICE_ONLY__
    *(XS_SLM uint8_v*)p = v;
#else
    (void)p, (void)v;
#endif
}

// rows [y, y + 16) x 32-bit columns [x, x + 16): element r of lane l = row y + r, column x + l (zero outside)
inline uint16_v load_16x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return uint16_v{};
#endif
}
// the same with cache controls (LSC: 2 = L1 uncached L3 cached, 4 = both cached, 6 = L1 streaming)
template <int CC>
inline uint16_v load_16x16_cc(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_cacheopts_u32_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y},
                                                                   CC);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return uint16_v{};
#endif
}
template <int CC>
inline ushort16_v load_16x16h_cc(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_cacheopts_u16_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y},
                                                                   CC);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return ushort16_v{};
#endif
}
inline uint8_v load_8x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
    return uint8_v{};
#endif
}
inline void prefetch_16x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y}, 4);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y;
#endif
}
inline void store_8x16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y, uint8_v v) {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y}, v);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y, (void)v;
#endif
}

inline void store_8x16_h(long base, int width_m1, int height_m1, int pitch_m1, int x, int y, ushort8_v v) {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(base, width_m1, height_m1, pitch_m1, int2_v{x, y}, v);
#else
    (void)base, (void)width_m1, (void)height_m1, (void)pitch_m1, (void)x, (void)y, (void)v;
#endif
}

inline void wg_barrier() {  // fencing local memory only
#ifdef __SYCL_DEVICE_ONLY__
    __spirv_ControlBarrier(__spv::Scope::Workgroup, __spv::Scope::Workgroup, 0x110);
#endif
}
inline void wg_arrive() {
#ifdef __SYCL_DEVICE_ONLY__
    __spirv_MemoryBarrier(__spv::Scope::Workgroup, 0x104);  // Release | WorkgroupMemory
    __builtin_IB_thread_group_barrier_signal();
#endif
}
inline void wg_wait() {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_IB_thread_group_barrier_wait();
    __spirv_MemoryBarrier(__spv::Scope::Workgroup, 0x102);  // Acquire | WorkgroupMemory
#endif
}

inline uint32_t pack_h2(float lo, float hi) {
    const sycl::vec<half, 2> h{static_cast<half>(lo), static_cast<half>(hi)};
    return sycl::bit_cast<uint32_t>(h);
}

// ---- weights ----
// Packed: the B operand (16 input channels x 16 output channels, K pairs) of output group og (NO tiles of 16), channel
// block cb, tap t and tile n of the group at dword (((og * C/16 + cb) * taps + t) * NO + n) * 128, with
// dword j * 16 + l = {w[o][16 cb + 2j][t], w[o][16 cb + 2j + 1][t]}, o = 16 (og NO + n) + l (zero past O). A work-
// group's weights of one channel block are one run of taps * NO * 512 bytes.
inline int64_t o_tiles(int64_t O) {
    return (O + 15) / 16;
}
inline int group_tiles(int64_t O) {
    return O % 96 == 0 ? 6 : O % 48 == 0 ? 3 : 1;
}  // NO, tiles a sub-group
inline int64_t o_groups(int64_t O) {
    return (o_tiles(O) + group_tiles(O) - 1) / group_tiles(O);
}

struct Args {
    int C = 0, H = 0, W = 0, O = 0;  // output H, W
    int Hin = 0, Win = 0;            // x's (H / 2, W / 2 with up2)
    int OT = 0;                      // 16-output tiles
    int row_blocks = 0, col_blocks = 0, o_groups = 0;
    int og_chunk = 1;  // work-group order: chunks of og_chunk output groups, pixel blocks, output group in the chunk
};

// R rows x 16 columns x NO output tiles a sub-group; SR x SC sub-groups; TAPS 9 (3x3) or 1; O2D: output by 2D block
// stores (a channel's pitch below 2^24 bytes) or per-lane stores.
template <int R, int NO, int SR, int SC, int TAPS, bool UP2, bool O2D, typename XT, typename OT, int SO = 1,
          bool PACKV = NO != 3, int SCC = 0, int GRF = 256>
struct ConvKernel {
    static constexpr int kHalo = TAPS == 9 ? 1 : 0;
    static constexpr int kBR = SR * R;                                 // output rows a work-group
    static constexpr int kBW = SC * 16;                                // output columns a work-group
    static constexpr int kRows = UP2 ? kBR / 2 + 2 : kBR + 2 * kHalo;  // staged rows
    static constexpr int kCols = kBW + 2 * kHalo;                      // staged columns
    static constexpr int kBufHalves = kRows * kCols * 16;
    static constexpr int kNBuf = 3;
    static constexpr int kSgs = SR * SC * SO;  // SO output groups share the staged input
    static constexpr int kSlmHalves = std::max(kNBuf * kBufHalves, kSgs * 512);  // ring; output staging (1 KB a sg)
    // staging tasks: (staged row, group of 16 source columns)
    // 2D loads of 16-bit data start at an even column (a 4-byte boundary): tasks then start one column earlier
    static constexpr int kShift = (SCC != 0 && sizeof(XT) == 2 && (UP2 || kHalo == 1)) ? 1 : 0;
    static constexpr int kGroups = UP2 ? (kCols / 2 + 1 + kShift + 15) / 16 : (kCols + kShift + 15) / 16;
    static constexpr int kTasks = kRows * kGroups;
    static constexpr int kTasksPer = (kTasks + kSgs - 1) / kSgs;
    static_assert(!UP2 || TAPS == 9);
    static_assert(R % 1 == 0 && (!UP2 || kBR % 2 == 0));

    const XT* x;
    const uint32_t* wp;
    const float* bias;
    OT* out;
    Args a;
    sycl::local_accessor<half, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<GRF>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int so = sgi / (SR * SC), sr = (sgi / SC) % SR, sc = sgi % SC;
        // order: chunk of og_chunk output groups (their weights stay in L2 over all pixel blocks), pixel block (row
        // blocks, column blocks fastest), output group within the chunk (the input of a pixel block is read once per
        // chunk from memory)
        const int wg = static_cast<int>(it.get_group(0));
        const int per_chunk = a.row_blocks * a.col_blocks * a.og_chunk;
        const int rem = wg % per_chunk;
        const int og = ((wg / per_chunk) * a.og_chunk + rem % a.og_chunk) * SO + so;
        const int blk = rem / a.og_chunk;
        const int cbk = blk % a.col_blocks;
        const int rbk = blk / a.col_blocks;
        const int i0 = rbk * kBR, j0 = cbk * kBW;  // the block's first output row and column
        half* slm0 = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        const int ncb = a.C / 16;
        const int64_t hw_in = static_cast<int64_t>(a.Hin) * a.Win;

        // staged row s, source column group g of task t; source image row and first source column
        const auto task_src = [&](int t, int& srow, int& scol) {
            const int s = t / kGroups, g = t % kGroups;
            if constexpr (UP2) {
                srow = i0 / 2 - 1 + s;
                scol = j0 / 2 - 1 - kShift + 16 * g;
            } else {
                srow = i0 - kHalo + s;
                scol = j0 - kHalo - kShift + 16 * g;
            }
        };

        // This sub-group's share of channel block cb into ring buffer cb % 3: 16 channels x 16 source pixels a task,
        // lane = pixel, f16 pairs; rows past the image are zero. Lane = source pixel, 16 loads of one channel each
        // (64 coalesced bytes a load; 2D block loads of 16 channels x 16 pixels, cached in L1, were slower).
        const auto stage = [&](int cb) {
            half* buf = slm0 + (cb % kNBuf) * kBufHalves;
            #pragma unroll
            for (int k = 0; k < kTasksPer; ++k) {
                const int t = sgi + k * kSgs;
                if (kTasks % kSgs != 0 && t >= kTasks) break;
                int srow, scol;
                task_src(t, srow, scol);
                const int s = t / kGroups, g = t % kGroups;
                uint8_v v(0u);
                if (srow >= 0 && srow < a.Hin) {
                    const int col = scol + lane;
                    const bool ok = col >= 0 && col < a.Win;
                    const XT* src =
                        x + static_cast<int64_t>(cb) * 16 * hw_in + static_cast<int64_t>(srow) * a.Win + col;
                    const long rbase = reinterpret_cast<long>(x + static_cast<int64_t>(srow) * a.Win);
                    const int pitch_m1 = static_cast<int>(hw_in * sizeof(XT) - 1);
                    if constexpr (SCC != 0 && std::is_same_v<XT, half>) {  // 2D: 16 channels x 16 pixels
                        v = sycl::bit_cast<uint8_v>(
                            load_16x16h_cc<SCC>(rbase, a.Win * 2 - 1, a.C - 1, pitch_m1, scol, cb * 16));
                    } else if constexpr (SCC != 0) {
                        const uint16_v r = load_16x16_cc<SCC>(rbase, a.Win * 4 - 1, a.C - 1, pitch_m1, scol, cb * 16);
                        sycl::vec<float, 16> fv;
                        #pragma unroll
                        for (int c = 0; c < 16; ++c)
                            fv[c] = sycl::bit_cast<float>(r[c]);
                        v = sycl::bit_cast<uint8_v>(fv.template convert<half>());
                    } else if constexpr (std::is_same_v<XT, half>) {  // (2-byte loads: slower than 2D)
                        const uint16_t* hs = reinterpret_cast<const uint16_t*>(src);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t lo = ok ? hs[(2 * j) * hw_in] : 0u, hi = ok ? hs[(2 * j + 1) * hw_in] : 0u;
                            v[j] = lo | (hi << 16);
                        }
                    } else {
                        float f[16];
                        #pragma unroll
                        for (int c = 0; c < 16; ++c)
                            f[c] = ok ? static_cast<float>(src[c * hw_in]) : 0.0f;
                        if constexpr (PACKV) {  // one vector conversion (fewer instructions)
                            sycl::vec<float, 16> fv;
                            #pragma unroll
                            for (int c = 0; c < 16; ++c)
                                fv[c] = f[c];
                            v = sycl::bit_cast<uint8_v>(fv.template convert<half>());
                        } else {  // pairs (measured faster for 144 output channels)
                            #pragma unroll
                            for (int j = 0; j < 8; ++j)
                                v[j] = pack_h2(f[2 * j], f[2 * j + 1]);
                        }
                    }
                }
                if constexpr (UP2) {  // source column scol + lane -> staged columns 2 (16 g + lane - shift) - 1, + 1
                    const int c0 = 2 * (16 * g + lane - kShift) - 1;
                    if (c0 >= 0 && c0 < kCols) slm_store_u8(buf + (s * kCols + c0) * 16, v);
                    if (c0 + 1 >= 0 && c0 + 1 < kCols) slm_store_u8(buf + (s * kCols + c0 + 1) * 16, v);
                } else {
                    const int c0 = 16 * g + lane - kShift;
                    if (c0 >= 0 && c0 < kCols) slm_store_u8(buf + (s * kCols + c0) * 16, v);
                }
            }
        };
        float8_v acc[R][2][NO];  // rows r, pixels 8h.., output tile; element i = pixel, lane = output channel
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int n = 0; n < NO; ++n)
                    acc[r][h][n] = 0.0f;

        const long wbase = reinterpret_cast<long>(wp);
        const int wrows_m1 = a.o_groups * SO * ncb * TAPS * NO * 8 - 1;  // rows of 16 dwords of the packed weights
        const int ot0 = og * NO;
        // the weights of channel block cb into L1: 16-row (1 KB) pieces of the group's run, shared by the sub-groups
        const auto prefetch_w = [&](int cb) {
            constexpr int kPieces = (TAPS * NO * 8 + 15) / 16;
            const int y0 = (og * ncb + cb) * TAPS * NO * 8;
            #pragma unroll
            for (int k = 0; k < (kPieces + SR * SC - 1) / (SR * SC); ++k) {
                const int p = sgi % (SR * SC) + k * SR * SC;
                if (p < kPieces) prefetch_16x16(wbase, 63, wrows_m1, 63, 0, y0 + 16 * p);
            }
        };

        const auto compute = [&](int cb) {
            const half* buf = slm0 + (cb % kNBuf) * kBufHalves;
            #pragma unroll
            for (int t = 0; t < TAPS; ++t) {
                const int di = TAPS == 9 ? t / 3 : 0, dj = TAPS == 9 ? t % 3 : 0;
                // the R rows' A pairs (16 pixels each), then the B tiles two at a time, each feeding 2 R DPAS
                short16_v av[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int orow = sr * R + r;  // output row within the block
                    const int srow = UP2 ? (orow + di + 1) / 2 : orow + di;
                    av[r] = slm_read2(buf + (srow * kCols + sc * 16 + dj) * 16);
                }
                const int y = (((og * ncb + cb) * TAPS + t) * NO) * 8;
                #pragma unroll
                for (int n = 0; n < NO; n += 2) {
                    int8_v b0, b1;
                    if (n + 1 < NO) {
                        const uint16_v w2 = load_16x16(wbase, 63, wrows_m1, 63, 0, y + n * 8);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            b0[j] = static_cast<int>(w2[j]);
                            b1[j] = static_cast<int>(w2[8 + j]);
                        }
                    } else {
                        const uint8_v w1 = load_8x16(wbase, 63, wrows_m1, 63, 0, y + n * 8);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            b0[j] = static_cast<int>(w1[j]);
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r][0][n] = dpas(acc[r][0][n], lo8(av[r]), b0);
                        acc[r][1][n] = dpas(acc[r][1][n], hi8(av[r]), b0);
                    }
                    if (n + 1 < NO) {
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            acc[r][0][n + 1] = dpas(acc[r][0][n + 1], lo8(av[r]), b1);
                            acc[r][1][n + 1] = dpas(acc[r][1][n + 1], hi8(av[r]), b1);
                        }
                    }
                }
            }
        };

        prefetch_w(0);
        if (ncb > 1) prefetch_w(1);
        stage(0);
        if (ncb > 1) stage(1);
        wg_barrier();
        for (int cb = 0; cb < ncb; ++cb) {
            if (cb + 2 < ncb) prefetch_w(cb + 2);
            compute(cb);
            if (cb > 0) wg_wait();  // all are done with channel block cb - 1 (buffer (cb + 2) % 3) and staged cb + 1
            if (cb + 2 < ncb) stage(cb + 2);
            wg_arrive();
        }
        wg_wait();  // the ring is free: it stages the output

        // Out: per (row, output tile) the 16 x 16 block goes through this sub-group's 1 KB of SLM as [o][16 pixels].
        float* os = reinterpret_cast<float*>(slm0) + sgi * 256;
        const int64_t hw = static_cast<int64_t>(a.H) * a.W;
        const int col0 = j0 + sc * 16;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = i0 + sr * R + r;
            #pragma unroll
            for (int n = 0; n < NO; ++n) {
                const int o = (ot0 + n) * 16 + lane;
                const float bv = bias != nullptr && o < a.O ? bias[o] : 0.0f;
                slm_store_u8(os + lane * 16, sycl::bit_cast<uint8_v>(acc[r][0][n] + bv));
                slm_store_u8(os + lane * 16 + 8, sycl::bit_cast<uint8_v>(acc[r][1][n] + bv));
                sycl::group_barrier(sg);
                if (row < a.H && col0 < a.W) {
                    #pragma unroll
                    for (int half8 = 0; half8 < 2; ++half8) {
                        const uint8_v v = slm_read_u8(os + half8 * 128);  // dword k = output channel 8 half8 + k
                        const int o8 = (ot0 + n) * 16 + 8 * half8;
                        if constexpr (O2D && std::is_same_v<OT, float>) {
                            if (o8 < a.O) {
                                const long base = reinterpret_cast<long>(out + static_cast<int64_t>(row) * a.W);
                                store_8x16(base, a.W * 4 - 1, a.O - 1, static_cast<int>(hw * 4 - 1), col0, o8, v);
                            }
                        } else if constexpr (O2D) {  // f16: 8 rows x 16 halves
                            if (o8 < a.O) {
                                ushort8_v hv;
                                #pragma unroll
                                for (int k = 0; k < 8; ++k)
                                    hv[k] =
                                        sycl::bit_cast<unsigned short>(static_cast<half>(sycl::bit_cast<float>(v[k])));
                                const long base = reinterpret_cast<long>(out + static_cast<int64_t>(row) * a.W);
                                store_8x16_h(base, a.W * 2 - 1, a.O - 1, static_cast<int>(hw * 2 - 1), col0, o8, hv);
                            }
                        } else {
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                if (o8 + k < a.O)
                                    out[(o8 + k) * hw + static_cast<int64_t>(row) * a.W + col0 + lane] =
                                        static_cast<OT>(sycl::bit_cast<float>(v[k]));
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        }
    }
};

constexpr int kOgChunkMax = 8;  // output groups whose weights a chunk keeps in L2 (8 MB at 1152 input channels)

template <int R, int NO, int SR, int SC, int TAPS, bool UP2, bool O2D, typename XT, typename OT, int SO = 1,
          bool PACKV = NO != 3, int SCC = 0, int GRF = 256>
void launch(sycl::queue& q, const XT* x, const void* wp, const float* bias, OT* out, int C, int H, int W, int O) {
    using K = ConvKernel<R, NO, SR, SC, TAPS, UP2, O2D, XT, OT, SO, PACKV, SCC, GRF>;
    Args a;
    a.C = C;
    a.H = H;
    a.W = W;
    a.O = O;
    a.Hin = UP2 ? H / 2 : H;
    a.Win = UP2 ? W / 2 : W;
    a.OT = static_cast<int>(o_tiles(O));
    a.row_blocks = (H + K::kBR - 1) / K::kBR;
    a.col_blocks = (W + K::kBW - 1) / K::kBW;
    a.o_groups = static_cast<int>(((o_tiles(O) + NO - 1) / NO + SO - 1) / SO);  // work-groups' output blocks
    a.og_chunk = 1;  // the largest divisor of the output groups up to og_chunk_max
    for (int g = std::min(a.o_groups, kOgChunkMax); g >= 1; --g)
        if (a.o_groups % g == 0) {
            a.og_chunk = g;
            break;
        }
    const size_t wgs = static_cast<size_t>(a.row_blocks) * a.col_blocks * a.o_groups;
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{x,    static_cast<const uint32_t*>(wp),
                 bias, out,
                 a,    sycl::local_accessor<half, 1>(sycl::range<1>(K::kSlmHalves), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kSgs * 16, K::kSgs * 16), kernel);
    });
}

inline size_t packed_bytes(int64_t O, int64_t C, int kernel, int NO) {
    return static_cast<size_t>((o_tiles(O) + NO - 1) / NO * NO * 16 * C * kernel * kernel) * 2;
}

// w [O, C, k, k] f16 -> the packed B operands for groups of NO output tiles (see the layout above).
inline void pack(sycl::queue& q, const sycl::half* w, void* w_packed, int64_t O, int64_t C, int kernel, int64_t NO) {
    const int64_t taps = kernel * kernel, ncb = C / 16;
    uint32_t* dst = static_cast<uint32_t*>(w_packed);
    const size_t n = packed_bytes(O, C, kernel, static_cast<int>(NO)) / 4;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int64_t l = i % 16, j = (i / 16) % 8, blk = i / 128;  // blk = ((og * ncb + cb) * taps + t) * NO + nt
        const int64_t nt = blk % NO, t = (blk / NO) % taps, cb = (blk / (NO * taps)) % ncb,
                      og = blk / (NO * taps * ncb);
        const int64_t o = (og * NO + nt) * 16 + l, c = cb * 16 + 2 * j;
        uint32_t v = 0;
        if (o < O) {
            const auto lo = sycl::bit_cast<uint16_t>(w[(o * C + c) * taps + t]);
            const auto hi = sycl::bit_cast<uint16_t>(w[(o * C + c + 1) * taps + t]);
            v = lo | (uint32_t{hi} << 16);
        }
        dst[i] = v;
    });
}

// 2D block loads and stores need a channel's pitch below 2^24 bytes (2048 x 2048 f32 is past it; past it they return
// wrong data) and rows starting 64-byte aligned.
inline bool use_2d(const void* p, int64_t h, int64_t w, size_t elem) {
    return h * w * static_cast<int64_t>(elem) < (int64_t{1} << 24) && (w * static_cast<int64_t>(elem)) % 64 == 0 &&
           reinterpret_cast<uintptr_t>(p) % 64 == 0;
}

template <int R, int NO, int SR, int SC, int TAPS, bool UP2, typename XT, typename OT>
void dispatch_io(sycl::queue& q, const XT* x, const void* wp, const float* bias, OT* out, int C, int H, int W, int O) {
    constexpr bool P = NO != 3;
    const bool o2d = use_2d(out, H, W, sizeof(OT));
    // f16 x: 2D block loads (L1 streaming) of 16 channels x 16 pixels; f32 x: per-lane loads (they measured as fast or
    // faster, and need no 2^24-byte pitch)
    if (std::is_same_v<XT, half> && use_2d(x, UP2 ? H / 2 : H, UP2 ? W / 2 : W, sizeof(XT))) {
        if (o2d) return launch<R, NO, SR, SC, TAPS, UP2, true, XT, OT, 1, P, 6>(q, x, wp, bias, out, C, H, W, O);
        return launch<R, NO, SR, SC, TAPS, UP2, false, XT, OT, 1, P, 6>(q, x, wp, bias, out, C, H, W, O);
    }
    if (o2d) return launch<R, NO, SR, SC, TAPS, UP2, true>(q, x, wp, bias, out, C, H, W, O);
    return launch<R, NO, SR, SC, TAPS, UP2, false>(q, x, wp, bias, out, C, H, W, O);
}

// The configurations (measured on the B60): 96-output groups (one row x 16 pixels x 96 outputs a sub-group) where
// O is a multiple of 96, with 32 sub-groups (4 x 128 pixels, one work-group a core) for a plain 3x3 from 576 input
// channels up; 48-output groups (2 rows x 16 pixels x 48) at O = 144; 16-output groups otherwise (conv_out, 16).
template <typename XT, typename OT>
void dispatch(sycl::queue& q, const XT* x, const void* wp, const float* bias, OT* out, int C, int H, int W, int O,
              int kernel, bool up2) {
    const int no = group_tiles(O);
    if (no == 6) {
        if (kernel == 1) return dispatch_io<1, 6, 4, 4, 1, false>(q, x, wp, bias, out, C, H, W, O);
        if (up2) return dispatch_io<1, 6, 4, 4, 9, true>(q, x, wp, bias, out, C, H, W, O);
        if (C >= 576) return dispatch_io<1, 6, 4, 8, 9, false>(q, x, wp, bias, out, C, H, W, O);
        return dispatch_io<1, 6, 4, 4, 9, false>(q, x, wp, bias, out, C, H, W, O);
    }
    if (no == 3) {
        if (kernel == 1) return dispatch_io<2, 3, 4, 4, 1, false>(q, x, wp, bias, out, C, H, W, O);
        if (up2) return dispatch_io<2, 3, 4, 4, 9, true>(q, x, wp, bias, out, C, H, W, O);
        return dispatch_io<2, 3, 4, 4, 9, false>(q, x, wp, bias, out, C, H, W, O);
    }
    if (kernel == 1) return dispatch_io<2, 1, 4, 4, 1, false>(q, x, wp, bias, out, C, H, W, O);
    if (up2) return dispatch_io<2, 1, 4, 4, 9, true>(q, x, wp, bias, out, C, H, W, O);
    return dispatch_io<2, 1, 4, 4, 9, false>(q, x, wp, bias, out, C, H, W, O);
}

}  // namespace

bool conv_xmx_fits(int64_t c, int64_t h, int64_t w, int64_t o, int kernel, bool up2) {
    return (kernel == 3 || kernel == 1) && c >= 16 && c % 16 == 0 && o >= 1 && o <= 4096 && h >= 1 && w >= 16 &&
           w % 16 == 0 && c * h * w < (int64_t{1} << 31) && o * h * w < (int64_t{1} << 31) &&
           (!up2 || (kernel == 3 && h % 2 == 0));
}

size_t conv_xmx_packed_bytes(int64_t o, int64_t c, int kernel) {
    return packed_bytes(o, c, kernel, group_tiles(o));
}

void conv_xmx_pack(sycl::queue& q, const half* w, void* packed, int64_t o, int64_t c, int kernel) {
    pack(q, w, packed, o, c, kernel, group_tiles(o));
}

void conv_xmx(sycl::queue& q, const float* x, const void* packed, const float* bias, float* out, int64_t c, int64_t h,
              int64_t w, int64_t o, int kernel, bool up2) {
    XS_CHECK(conv_xmx_fits(c, h, w, o, kernel, up2), "sycl conv_xmx: ", c, " -> ", o, " channels at ", h, "x", w,
             " (kernel ", kernel, up2 ? ", upsampled" : "", ") is not a shape it covers");
    dispatch(q, x, packed, bias, out, static_cast<int>(c), static_cast<int>(h), static_cast<int>(w),
             static_cast<int>(o), kernel, up2);
}

}  // namespace xs::sycl_be

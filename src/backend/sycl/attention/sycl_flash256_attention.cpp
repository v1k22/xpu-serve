// Adapted from Xenithium src/kernels/attention/gqa_fa.cpp (attn_fa, attn_fa_merge, fa_tail_plan, gqa_attn_fa_rows)
// (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0
// (third_party/xenithium/LICENSE). Changes: the KV cache is a sequence's contiguous slot [N, Hkv, 256] (f16, or int8
// codes with an f32 scale per (token, KV head) row) read as consecutive 64-token tiles, each tile its own 2D-block
// surface whose height stops at the block's last row (no page table, ring, window, sinks, page selection, trained
// plans, int8-v4 values or int8 q.k); f16 DPAS in place of bf16, q (f32 or f16) and P (their "fast" numerics: P in one
// part) in f16, int8 values times their scales staged in f16 (theirs folds the V scale into P, which f16 cannot hold
// for small values); the softmax scale an argument; 4, 6 or 8 query heads a KV head (64, 40 or 32 rows a work-group); the
// row blocks dispatched the longest first; the tail split planned from the device's Xe cores with its partial rows in
// the caller's scratch; f32 output without the gate; functor kernels.
//
// Causal attention of a chunk of queries over a sequence's cache at head_dim 256 (flash256_attention,
// sycl_attention.h). One work-group of NI = (QB / 8) x G threads per (block of QB rows, KV head); thread i owns the
// pairs (query head i % G, rows 8 (i / G) .. + 7) and all 256 dims of their o (128 registers of f32 accumulators):
//   - per 64-token tile of its KV head the threads stage K and V once into local memory as f16 DPAS operands (int8 key
//     codes widen exactly, their scales applied to the scores; int8 values times their scales, the values the cache
//     stores; K dword-transposed for q.k, V token-paired for P.V; 64 KB);
//   - each thread computes the 256-dim q.k of its 8 rows on DPAS (q in registers), their online softmax, and P.V on all
//     256 dims (P in f16, as the GEMM path's probabilities: docs/decisions/0047);
//   - the o rescale is skipped on a tile where no row's running max moved (x 1 changes no bits).
// The last partial wave of work-groups is split into units over contiguous ranges of a block's tiles (a call shorter
// than a wave: every block), whose partial rows a second launch merges in unit order. No float atomics: the same bits
// run to run.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = 256;            // head_dim
constexpr int kTile = 64;          // tokens a tile
constexpr int kSubs = kTile / 16;  // 16-token sub-tiles a tile
constexpr int kDc = kD / 16;       // 16-dim chunks a head
constexpr int kOp = 256;           // f16 elements of one B operand (16 k x 16 n)
constexpr int kOpBytes = kOp * 2;
constexpr int kKOff = 0;                          // K operands [dc][sub]
constexpr int kVOff = kDc * kSubs * kOpBytes;     // V operands [sub][dc]
constexpr int kSlm = 2 * kDc * kSubs * kOpBytes;  // 64 KB
constexpr int kMaxThreads = 32;                   // a work-group: one Xe core's threads at 256 registers
constexpr int kSplitMax = 16;                     // units a split work-group at the most
constexpr int kTailUnits = 64;                    // units of a call's tail at the most
constexpr int kPart = 8 * kD + 16;                // floats of a thread's partial: o [dc][row][16], m [8], l [8]

// Rows a work-group (a multiple of 8): as many as keep its threads within one Xe core's.
constexpr int rows_per_group(int g) {
    return kMaxThreads / g * 8 > 64 ? 64 : kMaxThreads / g * 8;
}

// The tail split (wave quantisation): the call's W work-groups run in waves of C; the last `tail` each run as `split`
// units over contiguous ranges of their block's tiles, writing their partial rows to `buf`.
struct FaTail {
    int tail = 0, split = 1;
    float* buf = nullptr;  // [tail][split][NI][kPart]
};

template <bool I8, int G, typename QT>
struct Flash256Kernel {
    static constexpr int QB = rows_per_group(G);
    static constexpr int NI = (QB / 8) * G;  // threads: (8-row group, q head)
    static_assert(NI <= kMaxThreads, "at most one Xe core's threads a work-group");
    static constexpr int kE = I8 ? 1 : 2;              // bytes a KV element
    static constexpr int kUw = 64 / kE;                // dims a staging unit (a 16-token x 64-byte 2D block)
    static constexpr int kUdc = kUw / 16;              // 16-dim chunks a unit
    static constexpr int kUnits = kSubs * (kD / kUw);  // units a K (and a V) tile

    const QT* qp;  // [T, Hq, 256]
    float* out;    // [T, Hq, 256]
    AttentionSegment kv;
    int hq, hkv, tokens, past, blocks, whole, split;
    float scale;
    float* tail_buf;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    // 16 tokens x 16 dims (row-major [token][dim]) -> the q.k B operand (k = dims, n = tokens): dword pairs transposed.
    static esimd::simd<half, kOp> k_operand(esimd::simd<half, kOp> v) SYCL_ESIMD_FUNCTION {
        esimd::simd<uint32_t, 128> kd = v.template bit_cast_view<uint32_t>();
        esimd::simd<uint32_t, 128> bd;
#pragma unroll
        for (int pp = 0; pp < 8; ++pp)
            bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
        return bd.template bit_cast_view<half>();
    }
    // 16 tokens x 16 dims -> the P.V B operand (k = tokens, n = dims): token pairs interleaved.
    static esimd::simd<half, kOp> v_operand(esimd::simd<half, kOp> v) SYCL_ESIMD_FUNCTION {
        esimd::simd<half, kOp> bv;
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = v.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = v.template select<16, 1>((2 * qq + 1) * 16);
        }
        return bv;
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int gg = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
        const bool part = gg >= whole;  // a tail unit (uniform in the work-group)
        const int tu = part ? (gg - whole) / split : 0, sp = part ? (gg - whole) % split : 0;
        const int g = part ? whole + tu : gg;
        // the longest blocks (the latest rows: the most tiles) first
        const int blk = blocks - 1 - g / hkv, kvh = g % hkv, r0 = blk * QB;
        const int nrows = tokens - r0 < QB ? tokens - r0 : QB;
        const int p0 = past + r0;  // the block's first row's position
        const int ntok = p0 + nrows;
        int tlo = 0, ntiles = (ntok + kTile - 1) / kTile;
        if (part) {  // this unit's contiguous share of the block's tiles
            const int all = ntiles;
            tlo = all * sp / split;
            ntiles = all * (sp + 1) / split;
        }
        const auto* kb = static_cast<const uint8_t*>(kv.k);
        const auto* vb = static_cast<const uint8_t*>(kv.v);
        const auto* ksb = static_cast<const float*>(kv.k_scales);
        const auto* vsb = static_cast<const float*>(kv.v_scales);
        const uint32_t pitch = static_cast<uint32_t>(hkv * kD * kE);  // bytes from a token's row to the next's
        const int rg = i / G, h = i % G;
        // q of the thread's 8 rows in f16 as A operands [dc][row][16 dims]; a dead row repeats the block's first
        esimd::simd<half, kDc * 128> qa;
        esimd::simd<int32_t, 8> rpos;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int j = rg * 8 + r, jj = j < nrows ? j : 0;
            rpos[r] = p0 + jj;
            const QT* qr = qp + (static_cast<size_t>(r0 + jj) * hq + kvh * G + h) * kD;
#pragma unroll
            for (int c = 0; c < kD / 64; ++c) {
                esimd::simd<half, 64> row;
                if constexpr (std::is_same_v<QT, float>) {
                    row = esimd::block_load<float, 64>(qr + c * 64);
                } else {
                    row = esimd::block_load<half, 64>(qr + c * 64);
                }
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    qa.template select<16, 1>((c * 4 + d) * 128 + r * 16) = row.template select<16, 1>(d * 16);
            }
        }
        esimd::simd<float, kDc * 128> oa(0.f);  // [dc][row][16 dims]
        esimd::simd<float, 8> m_run(-INFINITY), l_run(0.f);
        esimd::simd<int32_t, kTile> ti(0, 1);
#pragma unroll 1
        for (int w = tlo; w < ntiles; ++w) {
            const int t0 = w * kTile, nt = ntok - t0 < kTile ? ntok - t0 : kTile;
            const size_t row = static_cast<size_t>(t0) * hkv + kvh;  // the tile's first (token, KV head) row
            esimd::barrier();                                        // the previous tile's readers are done
#pragma unroll 1
            for (int u = i; u < 2 * kUnits; u += NI) {
                const bool isv = u >= kUnits;
                const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
                if (sub * 16 >= nt) continue;  // no token of the tile's range: its operands are never read
                if constexpr (I8) {
                    const uint8_t* base = (isv ? vb : kb) + row * kD;
                    esimd::simd<uint8_t, 16 * kUw> raw =
                        esimd::load_2d<uint8_t, kUw, 16>(base, kD - 1, nt - 1, pitch - 1, gw * kUw, sub * 16);
                    // V: each of the 16 tokens' scale across its dims (the values the cache stores, in f16); K: codes
                    esimd::simd<float, kOp> vsc(1.f);
                    if (isv) {
                        esimd::simd<int32_t, 16> tok(sub * 16, 1);
                        esimd::simd<uint32_t, 16> off = esimd::simd<uint32_t, 16>(tok) * static_cast<uint32_t>(hkv * 4);
                        off.merge(esimd::simd<uint32_t, 16>(0u), tok >= nt);
                        const esimd::simd<float, 16> vrow = esimd::gather<float, 16>(vsb + row, off);
#pragma unroll
                        for (int r = 0; r < 16; ++r)
                            vsc.template select<16, 1>(r * 16) = vrow[r];
                    }
                    auto r2 = raw.template bit_cast_view<int8_t, 16, kUw>();
#pragma unroll
                    for (int d4 = 0; d4 < kUdc; ++d4) {
                        const esimd::simd<int8_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d4 * 16);
                        const esimd::simd<float, kOp> f = sb;
                        const esimd::simd<half, kOp> b = f * vsc;
                        const int dc = gw * kUdc + d4;
                        if (isv) {
                            esimd::slm_block_store<half, kOp>(
                                static_cast<uint32_t>(kVOff + (sub * kDc + dc) * kOpBytes), v_operand(b));
                        } else {
                            esimd::slm_block_store<half, kOp>(
                                static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes), k_operand(b));
                        }
                    }
                } else {
                    const auto* base = reinterpret_cast<const uint16_t*>((isv ? vb : kb) + row * kD * 2);
                    esimd::simd<uint16_t, 16 * kUw> raw =
                        esimd::load_2d<uint16_t, kUw, 16>(base, kD * 2 - 1, nt - 1, pitch - 1, gw * kUw, sub * 16);
                    auto r2 = raw.template bit_cast_view<uint16_t, 16, kUw>();
#pragma unroll
                    for (int d2 = 0; d2 < kUdc; ++d2) {
                        esimd::simd<uint16_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d2 * 16);
                        const int dc = gw * kUdc + d2;
                        if (isv) {
                            esimd::slm_block_store<half, kOp>(
                                static_cast<uint32_t>(kVOff + (sub * kDc + dc) * kOpBytes),
                                v_operand(sb.template bit_cast_view<half>()));
                        } else {
                            esimd::slm_block_store<half, kOp>(
                                static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes),
                                k_operand(sb.template bit_cast_view<half>()));
                        }
                    }
                }
            }
            esimd::barrier();      // the tile is staged
            if (w + 1 < ntiles) {  // the next tile's blocks into the caches while this one computes
                const int nn = ntok - t0 - kTile < kTile ? ntok - t0 - kTile : kTile;
                const size_t next = row + static_cast<size_t>(kTile) * hkv;
                constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                                       esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll 1
                for (int u = i; u < 2 * kUnits; u += NI) {
                    const bool isv = u >= kUnits;
                    const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
                    if (sub * 16 >= nn) continue;
                    if constexpr (I8) {
                        esimd::prefetch_2d<uint8_t, kUw, 16>((isv ? vb : kb) + next * kD, kD - 1, nn - 1, pitch - 1,
                                                             gw * kUw, sub * 16, pfp);
                    } else {
                        esimd::prefetch_2d<uint16_t, kUw, 16>(
                            reinterpret_cast<const uint16_t*>((isv ? vb : kb) + next * kD * 2), kD * 2 - 1, nn - 1,
                            pitch - 1, gw * kUw, sub * 16, pfp);
                    }
                }
            }
            esimd::simd<float, kTile> ks(1.f);
            if constexpr (I8) {  // the keys' scales (a KV head's are every hkv-th); lanes past the tile: token 0
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const esimd::simd<int32_t, 32> tok = ti.template select<32, 1>(h2 * 32);
                    esimd::simd<uint32_t, 32> off = esimd::simd<uint32_t, 32>(tok) * static_cast<uint32_t>(hkv * 4);
                    off.merge(esimd::simd<uint32_t, 32>(0u), tok >= nt);
                    ks.template select<32, 1>(h2 * 32) = esimd::gather<float, 32>(ksb + row, off);
                }
            }
            // ---- q.k: S [sub][row][16 tokens] ----
            esimd::simd<float, kSubs * 128> S(-INFINITY);
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
                if (sub * 16 < nt) {
                    esimd::simd<float, 128> cc(0.f);
#pragma unroll
                    for (int dc = 0; dc < kDc; ++dc) {
                        const esimd::simd<half, kOp> b = esimd::slm_block_load<half, kOp>(
                            static_cast<uint32_t>(kKOff + (dc * kSubs + sub) * kOpBytes));
                        const esimd::simd<half, 128> aa = qa.template select<128, 1>(dc * 128);
                        cc = xmx::dpas<8, 8, float, float, half, half>(cc, b, aa);
                    }
                    S.template select<128, 1>(sub * 128) = cc;
                }
            }
            // ---- online softmax per row; P back into S ----
            esimd::simd<float, 8> alv;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                esimd::simd<float, kTile> sv;
#pragma unroll
                for (int sub = 0; sub < kSubs; ++sub)
                    sv.template select<16, 1>(sub * 16) = S.template select<16, 1>(sub * 128 + r * 16);
                sv = sv * scale;
                if constexpr (I8) sv *= ks;
                const int rp = rpos[r];
                const esimd::simd_mask<kTile> dead = (ti + t0 > rp) | (ti >= nt);
                sv.merge(esimd::simd<float, kTile>(-INFINITY), dead);
                const float mt = esimd::hmax<float>(sv);
                const float mo = m_run[r];
                float mn = mo > mt ? mo : mt;
                if (part) mn = mn == -INFINITY ? 0.f : mn;  // a unit's range may hold none of a row's tokens
                const esimd::simd<float, 1> al = esimd::exp(esimd::simd<float, 1>(mo - mn));  // 0 on the first tile
                esimd::simd<float, kTile> pe = esimd::exp(sv - mn);
                pe.merge(esimd::simd<float, kTile>(0.f), dead);
                l_run[r] = l_run[r] * static_cast<float>(al[0]) + esimd::reduce<float>(pe, std::plus<>());
                m_run[r] = part ? (mo > mt ? mo : mt) : mn;
#pragma unroll
                for (int sub = 0; sub < kSubs; ++sub)
                    S.template select<16, 1>(sub * 128 + r * 16) = pe.template select<16, 1>(sub * 16);
                alv[r] = al[0];
            }
            if ((alv != 1.f).any()) {  // o rescaled only when a running max moved (x 1 changes no bits)
                esimd::simd<float, 128> ar;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    ar.template select<16, 1>(r * 16) = static_cast<float>(alv[r]);
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc)
                    oa.template select<128, 1>(dc * 128) *= ar;
            }
            // ---- P.V on all 256 dims, P in f16 ----
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
                if (sub * 16 >= nt) continue;
                const esimd::simd<half, 128> ph = S.template select<128, 1>(sub * 128);
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) {
                    const esimd::simd<half, kOp> b =
                        esimd::slm_block_load<half, kOp>(static_cast<uint32_t>(kVOff + (sub * kDc + dc) * kOpBytes));
                    esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
                    o8 = xmx::dpas<8, 8, float, float, half, half>(o8, b, ph);
                    oa.template select<128, 1>(dc * 128) = o8;
                }
            }
        }
        if (part) {  // the unit's partial: o unnormalised, m, l (merged by Flash256MergeKernel)
            float* pb = tail_buf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc)
                esimd::block_store<float, 128>(pb + dc * 128, oa.template select<128, 1>(dc * 128));
            esimd::block_store<float, 8>(pb + 8 * kD, m_run);
            esimd::block_store<float, 8>(pb + 8 * kD + 8, l_run);
            return;
        }
        // ---- finish: o / l ----
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int j = rg * 8 + r;
            if (j >= nrows) continue;
            float* op = out + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * kD;
            const float l = l_run[r];
#pragma unroll
            for (int dc = 0; dc < kDc; ++dc)
                esimd::block_store<float, 16>(op + dc * 16, oa.template select<16, 1>(dc * 128 + r * 16) / l);
        }
    }
};

// The tail units' partials -> out: per (tail group, thread, row) M = max m_s, L = sum l_s exp(m_s - M),
// o = sum o_s exp(m_s - M) in unit order, then o / L. One work-item per (tail group, thread, row).
template <int G>
struct Flash256MergeKernel {
    static constexpr int QB = rows_per_group(G);
    static constexpr int NI = (QB / 8) * G;

    float* out;
    const float* tail_buf;
    int hq, hkv, tokens, blocks, whole, split, tail;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t id = it.get_global_id(0);
        if (id >= static_cast<size_t>(tail) * NI * 8) return;
        const int r = static_cast<int>(id % 8), i = static_cast<int>((id / 8) % NI),
                  tu = static_cast<int>(id / (8 * NI));
        const int g = whole + tu, blk = blocks - 1 - g / hkv, kvh = g % hkv, r0 = blk * QB;
        const int nrows = tokens - r0 < QB ? tokens - r0 : QB;
        const int rg = i / G, h = i % G, j = rg * 8 + r;
        if (j >= nrows) return;
        esimd::simd<float, kSplitMax> ms(-INFINITY), ls(0.f);
        float m = -INFINITY;
        for (int sp = 0; sp < split && sp < kSplitMax; ++sp) {
            const float* pb = tail_buf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
            ms[sp] = pb[8 * kD + r], ls[sp] = pb[8 * kD + 8 + r];
            m = ms[sp] > m ? static_cast<float>(ms[sp]) : m;
        }
        esimd::simd<float, kSplitMax> e = esimd::exp(ms - m);
        e.merge(esimd::simd<float, kSplitMax>(0.f), ms == -INFINITY);
        float l = 0.f;
        for (int sp = 0; sp < split && sp < kSplitMax; ++sp)
            l += static_cast<float>(ls[sp]) * static_cast<float>(e[sp]);
        float* op = out + (static_cast<size_t>(r0 + j) * hq + kvh * G + h) * kD;
#pragma unroll 1
        for (int dc = 0; dc < kDc; ++dc) {
            esimd::simd<float, 16> ov(0.f);
            for (int sp = 0; sp < split && sp < kSplitMax; ++sp) {
                const float* pb = tail_buf + (static_cast<size_t>(tu * split + sp) * NI + i) * kPart;
                ov += esimd::block_load<float, 16>(pb + dc * 128 + r * 16) * static_cast<float>(e[sp]);
            }
            esimd::block_store<float, 16>(op + dc * 16, ov / l);
        }
    }
};

// The plan: the last W mod C work-groups split so that they fill the last wave (C: a work-group an Xe core, `cores`);
// none when the remainder is over half a wave (the split would not save a wave's time). A call shorter than a wave:
// every work-group split over its tiles.
FaTail tail_plan(int ni, int64_t w, int64_t cores) {
    FaTail t;
    const int64_t c = std::max<int64_t>(cores, 1) * std::max(1, kMaxThreads / ni), r = w % c;
    if (w < c) {
        t.tail = static_cast<int>(w);
        t.split = static_cast<int>(std::min<int64_t>({kSplitMax, c / w, kTailUnits / w}));
        return t.split < 2 ? FaTail{} : t;
    }
    if (r == 0 || 2 * r > c) return t;
    t.tail = static_cast<int>(r);
    t.split = static_cast<int>(std::min<int64_t>(8, c / r));
    return t.split < 2 || r * t.split > kTailUnits ? FaTail{} : t;
}

template <bool I8, int G, typename QT>
void launch_flash256(sycl::queue& q, const QT* qp, const AttentionSegment& kv, float* out, const AttentionShape& s,
                     float* scratch, int64_t cores) {
    using Kernel = Flash256Kernel<I8, G, QT>;
    const int blocks = static_cast<int>(ceil_div(s.tokens, Kernel::QB));
    const int64_t w = static_cast<int64_t>(blocks) * s.kv_heads;
    FaTail tp = tail_plan(Kernel::NI, w, cores);
    if (scratch == nullptr) tp = FaTail{};
    const int whole = static_cast<int>(w) - tp.tail;
    const Kernel k{qp,
                   out,
                   kv,
                   static_cast<int>(s.q_heads),
                   static_cast<int>(s.kv_heads),
                   static_cast<int>(s.tokens),
                   static_cast<int>(s.kv_len - s.tokens),
                   blocks,
                   whole,
                   tp.tail > 0 ? tp.split : 1,
                   s.scale,
                   scratch};
    syclex::submit(q, [&](sycl::handler& h) {
        syclex::nd_launch(h,
                          sycl::nd_range<1>(static_cast<size_t>(whole + tp.tail * tp.split) * Kernel::NI,
                                            static_cast<size_t>(Kernel::NI)),
                          k);
    });
    if (tp.tail == 0) return;
    const size_t items = static_cast<size_t>(tp.tail) * Kernel::NI * 8;
    const Flash256MergeKernel<G> m{out,
                                   scratch,
                                   static_cast<int>(s.q_heads),
                                   static_cast<int>(s.kv_heads),
                                   static_cast<int>(s.tokens),
                                   blocks,
                                   whole,
                                   tp.split,
                                   tp.tail};
    syclex::submit(q,
                   [&](sycl::handler& h) { syclex::nd_launch(h, sycl::nd_range<1>((items + 15) / 16 * 16, 16), m); });
}

}  // namespace

bool flash256_attention_shape_fits(const AttentionShape& s) {
    const int64_t g = s.kv_heads > 0 ? s.q_heads / s.kv_heads : 0;
    return s.head_dim == kD && s.causal && s.window == 0 && s.softcap == 0.0f && s.block == 0 && !s.anchored &&
           s.key_bias == nullptr && s.groups == nullptr && s.rel == nullptr && s.sink == nullptr &&
           s.reach == nullptr && s.q_heads == g * s.kv_heads && (g == 4 || g == 6 || g == 8) && s.tokens >= 1 &&
           s.kv_len >= s.tokens;
}

size_t flash256_attention_scratch_bytes(const AttentionShape& s) {
    (void)s;
    return static_cast<size_t>(kTailUnits) * kMaxThreads * kPart * sizeof(float);
}

template <typename QT>
void flash256_attention(sycl::queue& q, const QT* qp, bool i8, const AttentionSegment& kv, float* out,
                        const AttentionShape& s, float* scratch, int64_t compute_units) {
    XS_CHECK(flash256_attention_shape_fits(s), "sycl flash256_attention: the shape does not take it");
    const int64_t cores = std::max<int64_t>(compute_units / 8, 1);  // Xe cores of 8 EUs
    const auto with = [&]<int G>() {
        if (i8) {
            launch_flash256<true, G, QT>(q, qp, kv, out, s, scratch, cores);
        } else {
            launch_flash256<false, G, QT>(q, qp, kv, out, s, scratch, cores);
        }
    };
    switch (s.q_heads / s.kv_heads) {
        case 4:
            return with.template operator()<4>();
        case 6:
            return with.template operator()<6>();
        default:
            return with.template operator()<8>();
    }
}

template void flash256_attention<float>(sycl::queue&, const float*, bool, const AttentionSegment&, float*,
                                        const AttentionShape&, float*, int64_t);
template void flash256_attention<half>(sycl::queue&, const half*, bool, const AttentionSegment&, float*,
                                       const AttentionShape&, float*, int64_t);

}  // namespace xs::sycl_be

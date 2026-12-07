// Adapted from Xenithium src/kernels/attention/gqa_seg.hpp (attn_seg, dpas_rows, seg_k_operand, seg_v_operand,
// seg_hc) and src/kernels/attention/gqa.cpp (merge_d, gqa_attn_group) (https://github.com/Niluthon/Xenithium, commit
// ab8e45b), Copyright 2026 Niluthon, Apache License 2.0 (third_party/xenithium/LICENSE). Changes: the KV cache is a
// sequence's contiguous slot [N, Hkv, 256] (f16, or int8 codes with an f32 scale per (token, KV head) row) read as
// consecutive 64-token tiles, each tile its own 2D-block surface whose height stops at the group's last token (no page
// table, ring, window, page selection, trees or int8-v4 / int8 q.k numerics); f16 DPAS in place of bf16, q rounded to
// f16 and the probabilities split into two f16 parts exactly (hi: the low mantissa bits cleared), int8 values times
// their scales in f16 (theirs folds the V scale into P, which f16 cannot hold for small values); the softmax scale a
// launch argument; 4, 6 or 8 query heads a KV head and the row groups measured again for them; steps of several
// sequences through our AttentionSegment table; the split of the context chosen by the device's resident
// work-groups, the partial rows sized by it, and with one split the output written without the merge; the merge
// writes f32 rows without the gate; functor kernels.
//
// Decode attention on the matrix engines (paged_attention, sycl_attention.h). One work-group of 16 threads per (row
// group, class, KV head, split of the context) carries every query head of every row of its group as DPAS rows
// (NH = RM x G) and reads each 64-token tile of its KV head once for all of them:
//   - thread i = (dim quarter dq = i % 4, token quarter tq = i / 4) loads its 16 tokens x 64 dims of K and of V with 2D
//     block loads (int8 codes widened to f16 exactly) and computes the q.k partial of every head over its 64 dims;
//   - the four partials of a (head, 16 tokens) are summed through local memory in dq order by the thread owning the
//     head (heads i, i + 16, ...), which runs the tile's online softmax for it and writes P and alpha;
//   - every thread rescales its o accumulators [NH][its 64 dims] by alpha and adds P (two f16 parts) . V of its 16
//     tokens on DPAS (int8 values times their scales in f16); at the end of the split the four token quarters' o are
//     summed in tq order and each active row's (o, max, sum) goes to the partial rows, which the merge combines in
//     split order.
// A row's split of the context is its own (tps = ceil(tiles / max_splits) tiles a split, max_splits the launch's):
// rows of a group whose tps differs from its first row's run in a second work-group (class 1). Inside a split a row
// walks exactly its own tiles and tokens, so under one max_splits a row's bits depend neither on its group size nor on
// the step's other rows. No float atomics.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

#if defined(__FAST_MATH__)
#error "sycl_paged_attention.cpp needs IEEE arithmetic (-fp-model=precise): the f16 split of P relies on it"
#endif

namespace xs::sycl_be {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = 256;           // head_dim
constexpr int kPS = kD + 16;      // a partial row: o[256] | max, sum (64-byte aligned rows)
constexpr int kTile = 64;         // tokens a tile
constexpr int kSplits = 64;       // most splits of a row's context
constexpr int kThreads = 16;      // a work-group
constexpr int kDQ = 4, kTQ = 4;   // dim and token quarters
constexpr int kDW = kD / kDQ;     // 64 dims a thread
constexpr int kTW = kTile / kTQ;  // 16 tokens a thread
constexpr int kDc = kDW / 16;     // 16-dim chunks a thread

// A row's tiles a split: its ntiles over at most `splits` splits.
inline int cut_tps(int ntiles, int splits) {
    return (ntiles + splits - 1) / splits;
}
inline int cut_nsp(int ntiles, int tps) {
    return (ntiles + tps - 1) / tps;
}

// C [NH][16] (+)= A [NH][16 k] . B [16 k][16] in DPAS calls of <= 8 rows (rows are independent); A at offset ao of a.
template <int NH, int AN, int B = 0>
inline void dpas_rows(esimd::simd<float, NH * 16>& c, const esimd::simd<half, 256>& b, esimd::simd<half, AN>& a,
                      int ao) SYCL_ESIMD_FUNCTION {
    if constexpr (B * 8 < NH) {
        constexpr int R = NH - B * 8 < 8 ? NH - B * 8 : 8;
        esimd::simd<float, R * 16> cc = c.template select<R * 16, 1>(B * 128);
        const esimd::simd<half, R * 16> aa = a.template select<R * 16, 1>(ao + B * 128);
        cc = xmx::dpas<8, R, float, float, half, half>(cc, b, aa);
        c.template select<R * 16, 1>(B * 128) = cc;
        dpas_rows<NH, AN, B + 1>(c, b, a, ao);
    }
}

// The heads per pass of the final token-quarter sum: the largest divisor of NH up to 12.
constexpr int seg_hc(int nh) {
    for (int c = nh < 12 ? nh : 12; c > 1; --c)
        if (nh % c == 0) return c;
    return 1;
}

// The segment of the step that work-group or row `index` serves, by value.
inline AttentionSegment segment_of(const AttentionSegment* segs, const AttentionSegment& one,
                                   int index) SYCL_ESIMD_FUNCTION {
    return segs != nullptr ? segs[index] : one;
}

// The grouped attention: rows of each segment in groups of RM, G query heads a KV head, int8 or f16 KV.
template <bool I8, int G, int RM>
struct PagedAttentionKernel {
    static constexpr int kEB = I8 ? 1 : 2;                      // bytes a KV element
    static constexpr int NH = RM * G;                           // DPAS rows: every row's q heads
    static constexpr int HPI = (NH + kThreads - 1) / kThreads;  // heads a thread owns (sums, softmax)
    static constexpr int kHC = seg_hc(NH);                      // heads per pass of the final tq sum
    static_assert(NH % kHC == 0 && NH <= 64, "at most 64 q heads a work-group");
    static constexpr int kSpN = kTQ * kDQ * NH * 16;    // score partials [tq][dq][NH][16]
    static constexpr int kRedN = kThreads * kHC * kDW;  // final sum [thread][kHC][64]
    static constexpr int kAN = kSpN > kRedN ? kSpN : kRedN;
    static constexpr int kAlN = NH <= 16 ? 16 : (NH <= 32 ? 32 : 64);
    static constexpr int kPvOff = kAN, kAlOff = kPvOff + NH * kTile;
    static constexpr int kSlm = (kAlOff + kAlN) * 4;

    // 16 tokens x 16 dims (row-major [token][dim]) -> the q.k B operand (k = dims, n = tokens): dword pairs transposed.
    static esimd::simd<half, 256> k_operand(esimd::simd<half, 256> v) SYCL_ESIMD_FUNCTION {
        esimd::simd<uint32_t, 128> kd = v.template bit_cast_view<uint32_t>();
        esimd::simd<uint32_t, 128> bd;
#pragma unroll
        for (int pp = 0; pp < 8; ++pp)
            bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
        return bd.template bit_cast_view<half>();
    }
    // 16 tokens x 16 dims -> the P.V B operand (k = tokens, n = dims): token pairs interleaved.
    static esimd::simd<half, 256> v_operand(esimd::simd<half, 256> v) SYCL_ESIMD_FUNCTION {
        esimd::simd<half, 256> bv;
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = v.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = v.template select<16, 1>((2 * qq + 1) * 16);
        }
        return bv;
    }

    const float* qp;               // [rows, Hq, 256]
    float* part;                   // [rows][Hkv][splits][G][kPS]
    float* out;                    // not null: one split a row, its output [rows, Hq, 256] written here (no merge)
    AttentionSegment one;          // the launch's sequence when segs is null
    const AttentionSegment* segs;  // device: a step's segments, `count` of them
    int hq, hkv, splits, groups_per_segment, chunks;
    int max_splits;  // a row's splits at the most (its cut: cut_tps)
    float scale;
    bool pf;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int wg = static_cast<int>(it.get_group(0));
        const int i = static_cast<int>(it.get_local_id(0));
        const int dq = i % kDQ, tq = i / kDQ;
        const int seg_index = wg / groups_per_segment;
        const int g = wg % groups_per_segment;
        // a segment's row groups (ch) are adjacent work-group ids, so the groups of one (KV head, split) run together
        // and the second reads the tiles the first brought into L2
        const int ch = g % chunks, g2 = g / chunks;
        const int sp = g2 % splits;
        const int kvh = (g2 / splits) % hkv, cls = (g2 / (splits * hkv)) % 2;
        const AttentionSegment sg = segment_of(segs, one, seg_index);
        const int seg_tokens = static_cast<int>(sg.tokens), seg_keys = static_cast<int>(sg.kv_len);
        const int row0 = static_cast<int>(sg.first);
        const int r_lo = ch * RM;
        const int r_hi = r_lo + RM < seg_tokens ? r_lo + RM : seg_tokens;
        if (r_lo >= r_hi) return;
        const int pos_lo = seg_keys - seg_tokens + r_lo;  // the group's first row's position
        // the group's rows: tokens, tiles, class and split activity
        int ntk[RM], ntl[RM];
        bool act[RM];
        const int tps0 = cut_tps((pos_lo + 1 + kTile - 1) / kTile, max_splits);
        int tps = 0, ntok_max = 0, ntl_max = 0;
        bool any = false;
#pragma unroll
        for (int p = 0; p < RM; ++p) {
            const bool live = r_lo + p < r_hi;
            const int ntok = pos_lo + p + 1;
            const int ntiles = (ntok + kTile - 1) / kTile, t = cut_tps(ntiles, max_splits);
            const bool in = live && ((t == tps0) == (cls == 0));
            if (in) tps = t;
            ntk[p] = ntok;
            ntl[p] = ntiles;
            act[p] = in;
        }
        if (tps == 0) return;  // no row of this class
#pragma unroll
        for (int p = 0; p < RM; ++p) {
            act[p] = act[p] && sp < cut_nsp(ntl[p], tps);
            if (act[p]) {
                any = true;
                ntok_max = ntk[p] > ntok_max ? ntk[p] : ntok_max;
                ntl_max = ntl[p] > ntl_max ? ntl[p] : ntl_max;
            }
        }
        if (!any) return;
        const int tile0 = sp * tps, tile1 = tile0 + tps < ntl_max ? tile0 + tps : ntl_max;
        const auto* kb = static_cast<const uint8_t*>(sg.k);
        const auto* vb = static_cast<const uint8_t*>(sg.v);
        const auto* ksb = static_cast<const float*>(sg.k_scales);
        const auto* vsb = static_cast<const float*>(sg.v_scales);
        const uint32_t pitch = static_cast<uint32_t>(hkv * kD * kEB);  // bytes from a token's row to the next's
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        // q of every row's heads for this thread's 64 dims, in f16: [chunk][NH][16]
        esimd::simd<half, kDc * NH * 16> qa;
#pragma unroll
        for (int p = 0; p < RM; ++p) {
            const int r = row0 + (r_lo + p < r_hi ? r_lo + p : r_lo);  // dead rows: any finite q
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const esimd::simd<float, kDW> qf =
                    esimd::block_load<float, kDW>(qp + (static_cast<size_t>(r) * hq + kvh * G + h) * kD + dq * kDW);
                esimd::simd<half, kDW> qv = qf;
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc)
                    qa.template select<16, 1>((dc * NH + p * G + h) * 16) = qv.template select<16, 1>(dc * 16);
            }
        }
        // this thread's 16 tokens x 64 dims of a tile (rows past `height` read as zero) in f16, chunk dc =
        // [16 tokens][16 dims] at dc * 256; int8 keys as their codes, int8 values (`scales`: the values' scales of the
        // tile's first row) times their scales, the values the cache stores
        auto load_tile = [&](const uint8_t* base, int height, const float* scales) SYCL_ESIMD_FUNCTION {
            esimd::simd<half, kTW * kDW> tile;
            if constexpr (I8) {
                esimd::simd<uint8_t, kTW * kDW> raw =
                    esimd::load_2d<uint8_t, kDW, kTW>(base, kD - 1, height - 1, pitch - 1, dq * kDW, tq * kTW);
                esimd::simd<float, 256> rsc(1.f);  // each of the 16 tokens' scale across its 16 dims
                if (scales != nullptr) {
                    esimd::simd<int32_t, kTW> tok(tq * kTW, 1);
                    esimd::simd<uint32_t, kTW> off = esimd::simd<uint32_t, kTW>(tok) * static_cast<uint32_t>(hkv * 4);
                    off.merge(esimd::simd<uint32_t, kTW>(0u), tok >= height);
                    const esimd::simd<float, kTW> srow = esimd::gather<float, kTW>(scales, off);
#pragma unroll
                    for (int r = 0; r < kTW; ++r)
                        rsc.template select<16, 1>(r * 16) = srow[r];
                }
                auto r2 = raw.template bit_cast_view<int8_t, kTW, kDW>();
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) {
                    const esimd::simd<int8_t, 256> sb = r2.template select<kTW, 1, 16, 1>(0, dc * 16);
                    const esimd::simd<float, 256> f = sb;
                    tile.template select<256, 1>(dc * 256) = f * rsc;
                }
            } else {
                (void)scales;
#pragma unroll
                for (int hf = 0; hf < kDW / 32; ++hf) {
                    esimd::simd<uint16_t, kTW * 32> raw =
                        esimd::load_2d<uint16_t, 32, kTW>(reinterpret_cast<const uint16_t*>(base), kD * 2 - 1,
                                                          height - 1, pitch - 1, dq * kDW + hf * 32, tq * kTW);
                    auto r2 = raw.template bit_cast_view<uint16_t, kTW, 32>();
#pragma unroll
                    for (int d2 = 0; d2 < 2; ++d2) {
                        esimd::simd<uint16_t, 256> sb = r2.template select<kTW, 1, 16, 1>(0, d2 * 16);
                        tile.template select<256, 1>((hf * 2 + d2) * 256) = sb.template bit_cast_view<half>();
                    }
                }
            }
            return tile;
        };
        esimd::simd<float, kDc * NH * 16> oa(0.f);  // [chunk][NH][16 dims]
        float m_run[HPI], l_run[HPI];
#pragma unroll
        for (int k = 0; k < HPI; ++k)
            m_run[k] = -INFINITY, l_run[k] = 0.f;
        esimd::simd<int32_t, kTile> ti(0, 1);
#pragma unroll 1
        for (int si = tile0; si < tile1; ++si) {
            const int t0 = si * kTile;
            const int nt = ntok_max - t0 < kTile ? ntok_max - t0 : kTile;  // the tile's tokens up to the group's last
            const size_t row = static_cast<size_t>(t0) * hkv + kvh;        // the tile's first (token, KV head) row
            const uint8_t* kt_base = kb + row * kD * kEB;
            const uint8_t* vt_base = vb + row * kD * kEB;
            const bool mine = tq * kTW < nt;  // this thread's token quarter holds tokens of the tile
            // ---- q.k partials over this thread's 64 dims: [NH][16 tokens] ----
            esimd::simd<half, kTW * kDW> vt;
            if (mine) {
                esimd::simd<float, NH * 16> spd(0.f);
                esimd::simd<half, kTW * kDW> kt = load_tile(kt_base, nt, nullptr);
                vt = load_tile(vt_base, nt, I8 ? vsb + row : nullptr);  // V with K: its latency hides behind P
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) {
                    const esimd::simd<half, 256> bk = k_operand(kt.template select<256, 1>(dc * 256));
                    dpas_rows<NH, kDc * NH * 16>(spd, bk, qa, dc * NH * 16);
                }
#pragma unroll
                for (int b = 0; b < NH / 2; ++b)
                    esimd::slm_block_store<float, 32>(so((tq * kDQ + dq) * NH * 16 + b * 32),
                                                      spd.template select<32, 1>(b * 32));
                if constexpr (NH % 2)  // odd NH: the last head's 16 partials
                    esimd::slm_block_store<float, 16>(so((tq * kDQ + dq) * NH * 16 + (NH - 1) * 16),
                                                      spd.template select<16, 1>((NH - 1) * 16));
            }
            if (pf && ch == 0 && si + 1 < tile1) {  // the next tile's K / V blocks into L2 while this one computes
                const int nn = ntok_max - t0 - kTile < kTile ? ntok_max - t0 - kTile : kTile;
                if (tq * kTW < nn) {
                    const size_t next = row + static_cast<size_t>(kTile) * hkv;
                    constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                           esimd::cache_hint_L2<esimd::cache_hint::cached>};
                    if constexpr (I8) {
                        esimd::prefetch_2d<uint8_t, kDW, kTW>(kb + next * kD, kD - 1, nn - 1, pitch - 1, dq * kDW,
                                                              tq * kTW, pfp);
                        esimd::prefetch_2d<uint8_t, kDW, kTW>(vb + next * kD, kD - 1, nn - 1, pitch - 1, dq * kDW,
                                                              tq * kTW, pfp);
                    } else {
#pragma unroll
                        for (int hf = 0; hf < kDW / 32; ++hf) {
                            esimd::prefetch_2d<uint16_t, 32, kTW>(reinterpret_cast<const uint16_t*>(kb) + next * kD,
                                                                  kD * 2 - 1, nn - 1, pitch - 1, dq * kDW + hf * 32,
                                                                  tq * kTW, pfp);
                            esimd::prefetch_2d<uint16_t, 32, kTW>(reinterpret_cast<const uint16_t*>(vb) + next * kD,
                                                                  kD * 2 - 1, nn - 1, pitch - 1, dq * kDW + hf * 32,
                                                                  tq * kTW, pfp);
                        }
                    }
                }
            }
            esimd::barrier();  // the partials are in SLM; the previous tile's P readers are done
            // ---- per owned head: the tile's scores (dq sums), the online softmax, P and alpha ----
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
#pragma unroll
            for (int k = 0; k < HPI; ++k) {
                const int h = i + kThreads * k;
                if (h < NH) {
                    const int p = h / G;
                    int ntr = 0;  // this row's tokens in the tile (0: past its last tile, or inactive in the split)
#pragma unroll
                    for (int pp = 0; pp < RM; ++pp)
                        if (pp == p) ntr = act[pp] && si < ntl[pp] ? (ntk[pp] - t0 < kTile ? ntk[pp] - t0 : kTile) : 0;
                    esimd::simd<float, kTile> pe(0.f);
                    float al = 1.f;
                    if (ntr > 0) {
                        esimd::simd<float, kTile> x;
#pragma unroll
                        for (int t4 = 0; t4 < kTQ; ++t4) {
                            esimd::simd<float, 16> acc(0.f);
                            if (t4 * kTW < nt) {
#pragma unroll
                                for (int d4 = 0; d4 < kDQ; ++d4)
                                    acc += esimd::slm_block_load<float, 16>(so(((t4 * kDQ + d4) * NH + h) * 16));
                            }
                            x.template select<16, 1>(t4 * 16) = acc * scale;
                        }
                        if constexpr (I8) x *= ks;
                        const esimd::simd_mask<kTile> masked = ti >= ntr;
                        x.merge(esimd::simd<float, kTile>(-INFINITY), masked);
                        const float mt = esimd::hmax<float>(x);
                        const float mn = m_run[k] > mt ? m_run[k] : mt;
                        const esimd::simd<float, 1> a1 = esimd::exp(esimd::simd<float, 1>(m_run[k] - mn));
                        pe = esimd::exp(x - mn);
                        pe.merge(esimd::simd<float, kTile>(0.f), masked);
                        l_run[k] = l_run[k] * static_cast<float>(a1[0]) + esimd::reduce<float>(pe, std::plus<>());
                        m_run[k] = mn;
                        al = a1[0];
                    }
                    esimd::slm_block_store<float, kTile>(so(kPvOff + h * kTile), pe);
                    esimd::slm_scalar_store<float>(so(kAlOff + h), al);
                }
            }
            esimd::barrier();  // P and alpha are in SLM; the partials' readers are done
            {
                const esimd::simd<float, kAlN> al = esimd::slm_block_load<float, kAlN>(so(kAlOff));
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const float a = al[h];
#pragma unroll
                    for (int dc = 0; dc < kDc; ++dc)
                        oa.template select<16, 1>((dc * NH + h) * 16) *= a;
                }
            }
            // ---- P . V over this thread's 16 tokens for its 64 dims, P as hi + lo f16: hi is P with its 13 low
            // mantissa bits cleared (11 significant bits, exact in f16), lo = P - hi exactly ----
            if (mine) {
                esimd::simd<float, NH * 16> pw;
#pragma unroll
                for (int h = 0; h < NH; ++h)
                    pw.template select<16, 1>(h * 16) =
                        esimd::slm_block_load<float, 16>(so(kPvOff + h * kTile + tq * kTW));
                esimd::simd<uint32_t, NH * 16> pbits = pw.template bit_cast_view<uint32_t>();
                pbits &= 0xFFFFE000u;
                const esimd::simd<float, NH * 16> phf = pbits.template bit_cast_view<float>();
                esimd::simd<half, NH * 16> ph = phf;
                esimd::simd<half, NH * 16> pl = pw - phf;
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc) {
                    const esimd::simd<half, 256> bv = v_operand(vt.template select<256, 1>(dc * 256));
                    esimd::simd<float, NH * 16> oc = oa.template select<NH * 16, 1>(dc * NH * 16);
                    dpas_rows<NH, NH * 16>(oc, bv, ph, 0);
                    dpas_rows<NH, NH * 16>(oc, bv, pl, 0);
                    oa.template select<NH * 16, 1>(dc * NH * 16) = oc;
                }
            }
        }
        // ---- the four token quarters' o summed in tq order; (o, max, sum) of the active rows to the partial rows, or
        // with one split o / sum to the output (what the merge of one split gives, bit for bit) ----
        if (out != nullptr) {
#pragma unroll
            for (int k = 0; k < HPI; ++k)
                if (i + kThreads * k < NH) esimd::slm_scalar_store<float>(so(kAlOff + i + kThreads * k), l_run[k]);
        }
#pragma unroll
        for (int hc0 = 0; hc0 < NH; hc0 += kHC) {
            esimd::barrier();  // the loop's (or the previous pass's) SLM readers are done
#pragma unroll
            for (int hh = 0; hh < kHC; ++hh)
#pragma unroll
                for (int dc = 0; dc < kDc; ++dc)
                    esimd::slm_block_store<float, 16>(so((i * kHC + hh) * kDW + dc * 16),
                                                      oa.template select<16, 1>((dc * NH + hc0 + hh) * 16));
            esimd::barrier();
#pragma unroll
            for (int hh = 0; hh < kHC; ++hh) {
                const int h = hc0 + hh, p = h / G;
                bool on = false;
#pragma unroll
                for (int pp = 0; pp < RM; ++pp)
                    if (pp == p) on = act[pp];
                if (!on) continue;
                esimd::simd<float, 16> o(0.f);  // dims dq * 64 + tq * 16 .. + 16
#pragma unroll
                for (int t4 = 0; t4 < kTQ; ++t4)
                    o += esimd::slm_block_load<float, 16>(so(((t4 * kDQ + dq) * kHC + hh) * kDW + tq * 16));
                if (out != nullptr) {
                    const float l = esimd::slm_scalar_load<float>(so(kAlOff + h));
                    float* ob = out + (static_cast<size_t>(row0 + r_lo + p) * hq + kvh * G + h % G) * kD;
                    esimd::block_store<float, 16>(ob + dq * kDW + tq * 16, o / l);
                    continue;
                }
                float* pb = part + (static_cast<size_t>((row0 + r_lo + p) * hkv + kvh) * splits + sp) * G * kPS;
                esimd::block_store<float, 16>(pb + static_cast<size_t>(h % G) * kPS + dq * kDW + tq * 16, o);
            }
        }
        if (out != nullptr) return;
#pragma unroll
        for (int k = 0; k < HPI; ++k) {
            const int h = i + kThreads * k;
            if (h < NH) {
                const int p = h / G;
                bool on = false;
#pragma unroll
                for (int pp = 0; pp < RM; ++pp)
                    if (pp == p) on = act[pp];
                if (on) {
                    float* pb = part + (static_cast<size_t>((row0 + r_lo + p) * hkv + kvh) * splits + sp) * G * kPS;
                    esimd::simd<float, 2> ml;
                    ml[0] = m_run[k];
                    ml[1] = l_run[k];
                    esimd::block_store<float, 2>(pb + static_cast<size_t>(h % G) * kPS + kD, ml);
                }
            }
        }
    }
};

// The merge: one work-group of 16 threads per (row, q head), each 16 dims; the row's splits (its own cut) combined by
// their maxima and sums in split order (fp32, from split 0); out [rows, Hq, 256] f32.
struct PagedMergeKernel {
    static constexpr int kMD = kD / kThreads, kL = 32;  // dims a thread, gather lanes
    static_assert(kSplits == 2 * kL, "two 32-lane gathers cover the splits");

    const float* part;
    float* out;
    AttentionSegment one;
    const AttentionSegment* segs;
    int count, hq, hkv, splits, max_splits;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int g = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
        const int G = hq / hkv;
        const int r = g / hq, h = g % hq, kvh = h / G, hh = h % G;
        // the row's position: its segment's keys less its tokens, plus its place among them
        int pos = 0;
        for (int s = 0; s < count; ++s) {
            const AttentionSegment sg = segment_of(segs, one, s);
            const int first = static_cast<int>(sg.first), tokens = static_cast<int>(sg.tokens);
            if (r >= first && r < first + tokens) pos = static_cast<int>(sg.kv_len) - tokens + (r - first);
        }
        const int ntiles = (pos + 1 + kTile - 1) / kTile;
        const int nt = cut_nsp(ntiles, cut_tps(ntiles, max_splits));
        const float* pb = part + (static_cast<size_t>(r * hkv + kvh) * splits * G + hh) * kPS;
        const uint32_t ts = static_cast<uint32_t>(G * kPS);  // floats between splits
        esimd::simd<float, kSplits> mv, lv;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const esimd::simd<uint32_t, kL> t = esimd::simd<uint32_t, kL>(b * kL, 1);
            const esimd::simd_mask<kL> live = t < static_cast<uint32_t>(nt);
            const esimd::simd<uint32_t, kL> off =
                esimd::merge(t, esimd::simd<uint32_t, kL>(0), live) * (ts * 4) + kD * 4;
            mv.template select<kL, 1>(b * kL) = esimd::gather<float, kL>(pb, off);
            lv.template select<kL, 1>(b * kL) = esimd::gather<float, kL>(pb, off + 4);
        }
        const esimd::simd<int32_t, kSplits> ti(0, 1);
        mv.merge(esimd::simd<float, kSplits>(-INFINITY), ti >= nt);
        const float m = esimd::hmax<float>(mv);
        float l = 0.f;
        esimd::simd<float, kSplits> e = esimd::exp(mv - m);
        e.merge(esimd::simd<float, kSplits>(0.f), ti >= nt);
        esimd::simd<float, kMD> o(0.f);
        for (int t0 = 0; t0 < nt; t0 += 8) {
            esimd::simd<float, 8 * kMD> ov;
#pragma unroll
            for (int j = 0; j < 8; ++j) {  // the round's loads first (dead slots re-read split nt - 1 with weight 0)
                const int t = t0 + j < nt ? t0 + j : nt - 1;
                ov.template select<kMD, 1>(j * kMD) =
                    esimd::block_load<float, kMD>(pb + static_cast<size_t>(t) * ts + i * kMD);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float ej = t0 + j < nt ? static_cast<float>(e[t0 + j < kSplits ? t0 + j : 0]) : 0.f;
                const float lj = t0 + j < nt ? static_cast<float>(lv[t0 + j < kSplits ? t0 + j : 0]) : 0.f;
                l += lj * ej;
                o += ov.template select<kMD, 1>(j * kMD) * ej;
            }
        }
        esimd::block_store<float, kMD>(out + (static_cast<size_t>(r) * hq + h) * kD + i * kMD, o / l);
    }
};

// How a launch groups its rows: RM rows a work-group, the next tile prefetched into L2 by the first group.
struct PagedGroup {
    int rows = 1;
    bool pf = false;
};
// Xenithium's gqa_attn_group for its exact numerics, extended to 4 and 8 q heads a KV head (docs/decisions/0047): one
// row alone; two rows a group at 6 heads a KV head up to 4 rows below 64K keys, and at 8 heads always (16 DPAS rows);
// else groups of 4 (16 or 24 DPAS rows). Where a sequence's rows take several groups, the first prefetches the next
// tile into L2 for the others.
PagedGroup paged_group(int64_t g, int64_t tokens, int64_t keys) {
    PagedGroup r;
    if (tokens <= 1) return r;
    const bool two = tokens <= 2 || g >= 8 || (g == 6 && tokens <= 4 && keys < 65536);
    r.rows = two ? 2 : 4;
    r.pf = tokens > r.rows;
    return r;
}

template <bool I8, int G, int RM>
void launch_paged(sycl::queue& q, const float* qp, float* part, float* out, const AttentionSegment& one,
                  const AttentionSegment* segs, int64_t count, const AttentionShape& s, int splits, int max_splits,
                  bool pf) {
    using Kernel = PagedAttentionKernel<I8, G, RM>;
    const int chunks = static_cast<int>(ceil_div(s.tokens, RM));
    const int per_segment = chunks * 2 * static_cast<int>(s.kv_heads) * splits;
    syclex::submit(q, [&](sycl::handler& h) {
        syclex::nd_launch(
            h, sycl::nd_range<1>(static_cast<size_t>(count * per_segment) * kThreads, static_cast<size_t>(kThreads)),
            Kernel{qp, part, out, one, segs, static_cast<int>(s.q_heads), static_cast<int>(s.kv_heads), splits,
                   per_segment, chunks, max_splits, s.scale, pf});
    });
}

template <bool I8>
void dispatch_paged(sycl::queue& q, const float* qp, float* part, float* out, const AttentionSegment& one,
                    const AttentionSegment* segs, int64_t count, const AttentionShape& s, int splits, int max_splits,
                    const PagedGroup& group) {
    const int64_t g = s.q_heads / s.kv_heads;
    const auto with = [&]<int G>() {
        switch (group.rows) {
            case 1:
                return launch_paged<I8, G, 1>(q, qp, part, out, one, segs, count, s, splits, max_splits, group.pf);
            case 2:
                return launch_paged<I8, G, 2>(q, qp, part, out, one, segs, count, s, splits, max_splits, group.pf);
            default:
                if constexpr (G < 8)
                    return launch_paged<I8, G, 4>(q, qp, part, out, one, segs, count, s, splits, max_splits, group.pf);
                fail("sycl paged_attention: no group of ", group.rows, " rows at ", G, " heads a KV head");
        }
    };
    switch (g) {
        case 4:
            return with.template operator()<4>();
        case 6:
            return with.template operator()<6>();
        case 8:
            return with.template operator()<8>();
        default:
            fail("sycl paged_attention: ", g, " query heads a KV head (4, 6 or 8 run)");
    }
}

// The most splits any launch over s.kv_len keys has: one a tile, up to kSplits.
int paged_splits(const AttentionShape& s) {
    return static_cast<int>(std::min<int64_t>(kSplits, ceil_div(s.kv_len, kTile)));
}

// A row's splits at the most: the count that finishes soonest when `units` work-groups a split share the `resident`
// slots the device runs at once: the waves of work-groups times a work-group's time, its tiles (of `tiles`) and a
// fixed part worth 2.5 tiles (its queries, the sum of its quarters, its partial rows and their merge;
// docs/decisions/0047); the fewer splits on a tie.
int paged_max_splits(int64_t units, int64_t tiles, int64_t resident) {
    int best = 1;
    int64_t best_cost = -1;
    for (int64_t s = 1; s <= std::min<int64_t>(kSplits, tiles); ++s) {
        const int64_t cost = ceil_div(units * s, resident) * (2 * ceil_div(tiles, s) + 5);
        if (best_cost < 0 || cost < best_cost) best = static_cast<int>(s), best_cost = cost;
    }
    return best;
}

}  // namespace

bool paged_attention_shape_fits(const AttentionShape& s) {
    const int64_t g = s.kv_heads > 0 ? s.q_heads / s.kv_heads : 0;
    return s.head_dim == kD && s.causal && s.window == 0 && s.softcap == 0.0f && s.block == 0 && !s.anchored &&
           s.key_bias == nullptr && s.groups == nullptr && s.rel == nullptr && s.sink == nullptr &&
           s.reach == nullptr && s.q_heads == g * s.kv_heads && (g == 4 || g == 6 || g == 8) && s.tokens >= 1 &&
           s.tokens <= kPagedAttentionRowsMax && s.kv_len >= s.tokens;
}

size_t paged_attention_scratch_bytes(const AttentionShape& s, int64_t rows) {
    return static_cast<size_t>(rows * s.q_heads * paged_splits(s) * kPS) * sizeof(float);
}

void paged_attention(sycl::queue& q, const float* qp, bool i8, const AttentionSegment& one,
                     const AttentionSegment* segs, int64_t count, int64_t rows, float* out, const AttentionShape& s,
                     float* part, int64_t compute_units) {
    XS_CHECK(paged_attention_shape_fits(s), "sycl paged_attention: the shape does not take it");
    const PagedGroup group = paged_group(s.q_heads / s.kv_heads, s.tokens, s.kv_len);
    // 256 registers a thread: 4 threads an EU, so two work-groups of 16 an Xe core of 8 EUs
    const int64_t resident = std::max<int64_t>(compute_units / 4, 1);
    const int max_splits =
        paged_max_splits(count * ceil_div(s.tokens, group.rows) * s.kv_heads, ceil_div(s.kv_len, kTile), resident);
    const int splits = std::min(paged_splits(s), max_splits);
    float* direct = splits == 1 ? out : nullptr;  // one split a row: no merge
    if (i8) {
        dispatch_paged<true>(q, qp, part, direct, one, segs, count, s, splits, max_splits, group);
    } else {
        dispatch_paged<false>(q, qp, part, direct, one, segs, count, s, splits, max_splits, group);
    }
    if (direct != nullptr) return;
    syclex::submit(q, [&](sycl::handler& h) {
        syclex::nd_launch(
            h, sycl::nd_range<1>(static_cast<size_t>(rows * s.q_heads) * kThreads, static_cast<size_t>(kThreads)),
            PagedMergeKernel{part, out, one, segs, static_cast<int>(count), static_cast<int>(s.q_heads),
                             static_cast<int>(s.kv_heads), splits, max_splits});
    });
}

}  // namespace xs::sycl_be

// Adapted from Xenithium src/kernels/linear_attention/gdn_scan.cpp (gdn_scan: GsPre, GsScan) and
// include/xenithium/kernels/linear_attention/gdn_scan.hpp (gdn_scan_split) (https://github.com/Niluthon/Xenithium,
// commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0 (third_party/xenithium/LICENSE). Changes: f16 DPAS
// operands in place of bf16 (their hi / lo pairs as f16 pairs; the operands they keep in one part, Wk, Qg, M and S0,
// with an error eight times smaller); the rows read from gdn_conv_prep's output (q | k | v in rows of C) and the gates
// formed in place from the raw a and b (decay's log = neg_a softplus(a + dt_bias), beta = sigmoid(b)); our state
// layout [Hv, Dk, Dv] (key-major: a thread's value rows read and written as 8-float runs per key) with separate in and
// out buffers; f32 output rows [T, Hv, Dv] through an f32 tile in local memory; a GGUF checkpoint's tiled value heads
// read at their source head; no accept rows, snapshot split, slot records or folded norm (the pending rows and the rows
// outside whole chunks run on the lanes kernel).
//
// The gated delta rule over whole 64-row chunks of a step (graph.h GatedDelta with q and k normed), per value head,
// from S0, with g = the running sum of the log decays inside a chunk (only e^(g_i - g_j) <= 1 formed):
//   pre (a work-group of 16 threads per (chunk, value head), all chunks at once):
//     T = I + strict_lower(diag(b) (G o K K^T)), Ti = T^-1 by forward substitution in f32;
//     Uv = Ti diag(b) V (f32), Wk = Ti diag(b e^g) K, Qg = diag(e^g) Q, Kt_i = e^(g_63 - g_i) k_i,
//     M = lower_incl(G o Q K^T); the grams and Ti's products on DPAS with hi / lo f16 operands (three passes, about
//     f32); Wk, Qg, Kt (hi and lo) and M kept as f16 DPAS B operands, Uv in f32.
//   scan (a work-group of 16 threads per value head, chunks in order, S in f32 registers, 8 value rows a thread):
//     X | Y = [Wk; Qg] S0^T; U = Uv - X; O = Y + M U; S = e^(g_63) S + U^T Kt, U and Kt as hi / lo f16 pairs.
// Chunks start at positions that are multiples of 64 (gdn_scan_split), so a prompt cut at multiples of 64 gives the
// same bits as one step.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>

#include <sycl/ext/intel/esimd.hpp>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using half = sycl::half;

constexpr int kD = 128;     // Dk = Dv
constexpr int kC = 64;      // rows a chunk
constexpr int kItems = 16;  // threads a work-group (both kernels)
constexpr int kRows = 8;    // value rows of S a scan thread (kItems x kRows = 128)
// Per (chunk, value head), elements. B blocks are 256 f16 (16 k x 16 n, VNNI: element
// ((k % 16) / 2) * 32 + (n % 16) * 2 + (k & 1)).
constexpr size_t kWkE = static_cast<size_t>(kC) * kD;  // Wk^T: k = c, n = i, blocks [ib 4][cb 8]; Qg^T the same
constexpr size_t kKtE = kWkE;                          // Kt: k = i, n = c, blocks [cb 8][ib 4]
constexpr size_t kMtE = static_cast<size_t>(kC) * kC;  // M^T: k = j, n = i, blocks [ib 4][jb 4] (jb <= ib written)
constexpr size_t kUvE = static_cast<size_t>(kD) * kC;  // Uv^T f32 [r 128][i 64]
// A unit's scratch, bytes: wk, qg, kt, kt_lo (f16), mt (f16), uv (f32), gc (f32, padded)
constexpr size_t kUnitBytes = 4 * kWkE * 2 + kMtE * 2 + kUvE * 4 + 64;

// Local memory block load / store of a multiple of 256 bytes (one message moves at most 256 bytes).
template <class T, int N>
inline esimd::simd<T, N> sld(uint32_t off) SYCL_ESIMD_FUNCTION {
    constexpr int P = 256 / sizeof(T);
    if constexpr (N <= P) {
        return esimd::slm_block_load<T, N>(off);
    } else {
        esimd::simd<T, N> v;
#pragma unroll
        for (int k = 0; k < N / P; ++k)
            v.template select<P, 1>(k * P) = esimd::slm_block_load<T, P>(off + k * 256);
        return v;
    }
}
template <class T, int N>
inline void sst(uint32_t off, esimd::simd<T, N> v) SYCL_ESIMD_FUNCTION {
    constexpr int P = 256 / sizeof(T);
    if constexpr (N <= P) {
        esimd::slm_block_store<T, N>(off, v);
    } else {
#pragma unroll
        for (int k = 0; k < N / P; ++k)
            esimd::slm_block_store<T, P>(off + k * 256, v.template select<P, 1>(k * P));
    }
}
inline float exp1(float x) SYCL_ESIMD_FUNCTION {
    return esimd::exp(esimd::simd<float, 1>(x))[0];
}

// rows [4][128] f32 -> f16 pairs as dwords, transposed to [64 c pairs][4 rows] (a VNNI fragment)
inline esimd::simd<uint32_t, 256> frag(esimd::simd<float, 4 * kD> rows) SYCL_ESIMD_FUNCTION {
    esimd::simd<half, 4 * kD> b(rows);
    esimd::simd<uint32_t, 4 * kD / 2> d = b.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 256> t;
#pragma unroll
    for (int r = 0; r < 4; ++r)
        t.template select<64, 4>(r) = d.template select<64, 1>(r * 64);
    return t;
}

// The scratch of the units a launch writes: per (chunk, value head) its operands.
struct ScanScratch {
    half *wk, *qg, *kt, *kt_lo, *mt;
    float *uv, *gc;
};
ScanScratch carve(void* base, int64_t units) {
    auto* p = static_cast<char*>(base);
    const auto u = static_cast<size_t>(units);
    ScanScratch s{};
    s.wk = reinterpret_cast<half*>(p);
    s.qg = s.wk + u * kWkE;
    s.kt = s.qg + u * kWkE;
    s.kt_lo = s.kt + u * kKtE;
    s.mt = s.kt_lo + u * kKtE;
    s.uv = reinterpret_cast<float*>(s.mt + u * kMtE);
    s.gc = s.uv + u * kUvE;
    return s;
}

// The rows of the step the launch covers: `chunks` whole chunks from row `first`, of q | k | v rows of C (y), the raw
// gates a and b [rows, Hv] at row stride lda.
struct ScanRows {
    const float* y;
    const float *a, *b;
    const float *dt_bias, *neg_a;
    int64_t lda, channels, key_width, v_heads, rep, first, chunks;
    bool tiled;  // v, a, b and the gates' leaves at a tiled checkpoint's head (GdnShape::tiled)
};

struct GdnScanPre {
    ScanRows r;
    ScanScratch sc;

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        // local memory (bytes), 64 KB:
        // kKh / kKl K^T hi / lo: k = c, n = j, blocks [cb 8][jb 4] (gram B; Wk^T A source)
        // kTT T^T rows f32 [l][i] (phases 2-3), then
        // kV V^T: k = c, n = l, blocks [cb 8][lb 4] (Uv^T A source, phase 4)
        // kTh / kTl Ti^T hi / lo: k = l, n = i, blocks [lb 4][ib 4] (phase 4 B)
        constexpr uint32_t kKh = 0, kKl = 16384, kTT = 32768, kV = 32768, kTh = 49152, kTl = 57344;
        esimd::slm_init<65536>();
        const int64_t vh = r.v_heads, C = r.channels, KW = r.key_width;
        const int grp = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0));
        const int ch = grp / static_cast<int>(vh), hv = grp % static_cast<int>(vh);
        const int khh = hv / static_cast<int>(r.rep);
        const int hs = r.tiled ? (hv % static_cast<int>(r.rep)) * static_cast<int>(vh / r.rep) + khh : hv;
        const int64_t s = r.first + static_cast<int64_t>(ch) * kC;
        const size_t unit = static_cast<size_t>(ch) * static_cast<size_t>(vh) + static_cast<size_t>(hv);

        // the gates of the chunk's rows: g = the running sum of the log decays (in order, f32), beta
        esimd::simd<float, kC> lg, bv;
        {
            const float dt = r.dt_bias[hs], na = r.neg_a[hs];
#pragma unroll
            for (int h = 0; h < kC / 16; ++h) {
                const esimd::simd<uint32_t, 16> rowi(static_cast<uint32_t>(s + h * 16), 1);
                const esimd::simd<uint32_t, 16> off = (rowi * static_cast<uint32_t>(r.lda) + hs) * 4u;
                const esimd::simd<float, 16> ax = esimd::gather<float, 16>(r.a, off) + dt;
                esimd::simd<float, 16> sp = esimd::log(esimd::simd<float, 16>(1.f) + esimd::exp(ax));
                sp.merge(ax, ax > 20.f);
                lg.select<16, 1>(h * 16) = sp * na;
                const esimd::simd<float, 16> bx = esimd::gather<float, 16>(r.b, off);
                bv.select<16, 1>(h * 16) = esimd::inv(esimd::simd<float, 16>(1.f) + esimd::exp(-bx));
            }
        }
        esimd::simd<float, kC> g;
        {
            float run = 0.f;
#pragma unroll
            for (int i = 0; i < kC; ++i) {
                run += static_cast<float>(lg[i]);
                g[i] = run;
            }
        }
        const float glast = static_cast<float>(g[kC - 1]);

        // phase 1, rows i0.. i0 + 3: K^T hi / lo -> local memory; Qg^T and Kt -> global
        const int i0 = li * 4, ib0 = i0 / 16;
        esimd::simd<uint32_t, 256> voff;  // dword offsets of this item's fragment in [cb][jb] blocks
        {
            const esimd::simd<uint32_t, 256> ln(0, 1);
            const esimd::simd<uint32_t, 256> p = ln >> 2, rr = ln & 3;
            voff = ((((p >> 3) * 4 + ib0) * 128) + (p & 7) * 16 + (i0 % 16) + rr) * 4u;
        }
        esimd::simd<float, 4 * kD> kr, qr;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* row = r.y + (s + i0 + k) * C + khh * kD;
            kr.select<kD, 1>(k * kD) = esimd::block_load<float, kD>(row + KW);
            qr.select<kD, 1>(k * kD) = esimd::block_load<float, kD>(row);
        }
        {
            const esimd::simd<half, 4 * kD> kh(kr);
            esimd::simd<uint32_t, 256> fh = frag(kr), fl = frag(kr - esimd::simd<float, 4 * kD>(kh));
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                esimd::slm_scatter<uint32_t, 32>(voff.select<32, 1>(h * 32) + kKh, fh.select<32, 1>(h * 32));
                esimd::slm_scatter<uint32_t, 32>(voff.select<32, 1>(h * 32) + kKl, fl.select<32, 1>(h * 32));
            }
        }
        {
            esimd::simd<float, 4 * kD> qs, ks;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float gi = static_cast<float>(g[i0 + k]);
                qs.select<kD, 1>(k * kD) = qr.select<kD, 1>(k * kD) * exp1(gi);
                ks.select<kD, 1>(k * kD) = kr.select<kD, 1>(k * kD) * exp1(glast - gi);
            }
            // Qg^T: blocks [ib][cb], this item's [64 c pairs][4 rows] fragment by dword scatter
            {
                const esimd::simd<uint32_t, 256> ln(0, 1);
                const esimd::simd<uint32_t, 256> p = ln >> 2, rr = ln & 3;
                esimd::simd<uint32_t, 256> qoff = (((ib0 * 8 + (p >> 3)) * 128) + (p & 7) * 16 + (i0 % 16) + rr) * 4u;
                esimd::simd<uint32_t, 256> fq = frag(qs);
                uint32_t* q32 = reinterpret_cast<uint32_t*>(sc.qg + unit * kWkE);
#pragma unroll
                for (int h = 0; h < 8; ++h)
                    esimd::scatter<uint32_t, 32>(q32, qoff.select<32, 1>(h * 32), fq.select<32, 1>(h * 32));
            }
            // Kt: blocks [cb][ib], 64 f16 per c block (this item's 2 row pairs)
            half* ku = sc.kt + unit * kKtE;
#pragma unroll
            for (int cb = 0; cb < 8; ++cb) {
                esimd::simd<float, 64> o64;
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    o64.select<16, 2>(pp * 32) = ks.select<16, 1>((2 * pp) * kD + cb * 16);
                    o64.select<16, 2>(pp * 32 + 1) = ks.select<16, 1>((2 * pp + 1) * kD + cb * 16);
                }
                const esimd::simd<half, 64> oh(o64);
                esimd::block_store<half, 64>(ku + (cb * 4 + ib0) * 256 + ((i0 % 16) / 2) * 32, oh);
                esimd::block_store<half, 64>(sc.kt_lo + unit * kKtE + (cb * 4 + ib0) * 256 + ((i0 % 16) / 2) * 32,
                                             esimd::simd<half, 64>(o64 - esimd::simd<float, 64>(oh)));
            }
        }
        esimd::barrier();

        // phase 2, rows i0.. i0 + 3: [K; Q] rows x K^T on DPAS (hi / lo: hh + lh + hl) -> gram rows; T^T rows to local
        // memory (K K^T is symmetric: row l gives T[i][l] = b_i e^(g_i - g_l) k_i.k_l, i > l); M rows -> M^T blocks
        {
            esimd::simd<float, 4 * 128> acc(0.f);  // [jb][8 rows: 4 k, 4 q][16 j]
#pragma unroll
            for (int cb = 0; cb < 8; ++cb) {
                esimd::simd<float, 128> af;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    af.select<16, 1>(k * 16) = kr.select<16, 1>(k * kD + cb * 16);
                    af.select<16, 1>((4 + k) * 16) = qr.select<16, 1>(k * kD + cb * 16);
                }
                const esimd::simd<half, 128> ah(af);
                const esimd::simd<half, 128> al(af - esimd::simd<float, 128>(ah));
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    const uint32_t off = static_cast<uint32_t>((cb * 4 + jb) * 512);
                    const esimd::simd<half, 256> bh = sld<half, 256>(kKh + off), bl = sld<half, 256>(kKl + off);
                    esimd::simd<float, 128> a = acc.select<128, 1>(jb * 128);
                    a = xmx::dpas<8, 8, float, float, half, half>(a, bh, ah);
                    a = xmx::dpas<8, 8, float, float, half, half>(a, bl, ah);
                    a = xmx::dpas<8, 8, float, float, half, half>(a, bh, al);
                    acc.select<128, 1>(jb * 128) = a;
                }
            }
            esimd::simd<float, 4 * kC> qk;
            const esimd::simd<int32_t, kC> jj(0, 1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                esimd::simd<float, kC> kkr, qkr;
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    kkr.select<16, 1>(jb * 16) = acc.select<16, 1>(jb * 128 + k * 16);
                    qkr.select<16, 1>(jb * 16) = acc.select<16, 1>(jb * 128 + (4 + k) * 16);
                }
                const int i = i0 + k;
                const float gi = static_cast<float>(g[i]);
                esimd::simd<float, kC> at = g - gi;  // T^T row i: entries t > i
                at.merge(0.f, at > 0.f);
                esimd::simd<float, kC> tt = esimd::exp(at) * bv * kkr;
                tt.merge(0.f, jj <= i);
                sst<float, kC>(kTT + static_cast<uint32_t>(i * kC * 4), tt);
                esimd::simd<float, kC> am = gi - g;  // M row i: entries j <= i
                am.merge(0.f, am > 0.f);
                esimd::simd<float, kC> mr = esimd::exp(am) * qkr;
                mr.merge(0.f, jj > i);
                qk.select<kC, 1>(k * kC) = mr;
            }
            half* mu = sc.mt + unit * kMtE;
#pragma unroll
            for (int p = 0; p < kC / 2; ++p) {
                const int jb = p / 8;
                if (jb <= ib0) {
                    esimd::simd<float, 8> v8 = qk.bit_cast_view<float, 4, kC>().select<4, 1, 2, 1>(0, 2 * p).read();
                    esimd::block_store<half, 8>(mu + (ib0 * 4 + jb) * 256 + (p % 8) * 32 + (i0 % 16) * 2,
                                                esimd::simd<half, 8>(v8));
                }
            }
        }
        esimd::barrier();

        // phase 3: Ti columns j0.. j0 + 3, forward substitution in column form (f32): once x_l is final, x_i -= T[i][l]
        // x_l for all i (T^T row l, zero for i <= l); rows l < j0 hold x_l = 0 (no-ops). Then Ti^T hi / lo blocks
        // (k = l: this item's 2 l pairs, n = i): 64 f16 per i block.
        {
            const int j0 = li * 4;
            esimd::simd<float, 4 * kC> x(0.f);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                x[c * kC + j0 + c] = 1.f;
            for (int lb = j0 / 8; lb < kC / 8; ++lb) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int l = lb * 8 + u;
                    const esimd::simd<float, kC> tl = sld<float, kC>(kTT + static_cast<uint32_t>(l * kC * 4));
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float xl = static_cast<float>(x[c * kC + l]);
                        x.select<kC, 1>(c * kC) -= tl * xl;
                    }
                }
            }
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                esimd::simd<float, 64> o64;
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    o64.select<16, 2>(pp * 32) = x.select<16, 1>((2 * pp) * kC + ib * 16);
                    o64.select<16, 2>(pp * 32 + 1) = x.select<16, 1>((2 * pp + 1) * kC + ib * 16);
                }
                const esimd::simd<half, 64> oh(o64);
                const esimd::simd<half, 64> ol(o64 - esimd::simd<float, 64>(oh));
                const uint32_t off = static_cast<uint32_t>((((j0 / 16) * 4 + ib) * 256 + ((j0 % 16) / 2) * 32) * 2);
                esimd::slm_block_store<half, 64>(kTh + off, oh);
                esimd::slm_block_store<half, 64>(kTl + off, ol);
            }
        }
        esimd::barrier();
        // V^T into the T^T region (phase 3 is done reading it)
        {
            esimd::simd<float, 4 * kD> vr;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                vr.select<kD, 1>(k * kD) = esimd::block_load<float, kD>(r.y + (s + i0 + k) * C + 2 * KW + hs * kD);
            esimd::simd<uint32_t, 256> fv = frag(vr);
#pragma unroll
            for (int h = 0; h < 8; ++h)
                esimd::slm_scatter<uint32_t, 32>(voff.select<32, 1>(h * 32) + kV, fv.select<32, 1>(h * 32));
        }
        esimd::barrier();

        // phase 4, rows c0.. c0 + 7 of the 128 dims: Uv^T = (V^T diag b) Ti^T and Wk^T = (K^T diag(b e^g)) Ti^T on
        // DPAS. A operands (8 c x 16 l) come from the VNNI blocks by stride-2 selects, scaled in f32, split hi / lo.
        // V^T enters as f16 (one part): Uv's first factor is the f16 of v.
        {
            const int c0 = li * 8, cb = c0 / 16, cq = c0 % 16;
            esimd::simd<float, kC> sw = bv * esimd::exp(g);
            esimd::simd<float, 4 * 128> au(0.f), aw(0.f);  // [ib][8 c][16 i]
#pragma unroll
            for (int lb = 0; lb < 4; ++lb) {
                const uint32_t boff = static_cast<uint32_t>((cb * 4 + lb) * 512);
                esimd::simd<half, 256> vb = sld<half, 256>(kV + boff), khb = sld<half, 256>(kKh + boff),
                                       klb = sld<half, 256>(kKl + boff);
                const esimd::simd<float, 16> b16 = bv.select<16, 1>(lb * 16), w16 = sw.select<16, 1>(lb * 16);
                esimd::simd<float, 128> fu, fw;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int cc = cq + c, sel = (cc / 2) * 32 + (cc & 1);
                    fu.select<16, 1>(c * 16) = esimd::simd<float, 16>(vb.select<16, 2>(sel)) * b16;
                    fw.select<16, 1>(c * 16) = (esimd::simd<float, 16>(khb.select<16, 2>(sel)) +
                                                esimd::simd<float, 16>(klb.select<16, 2>(sel))) *
                                               w16;
                }
                const esimd::simd<half, 128> uh(fu), wh(fw);
                const esimd::simd<half, 128> ul(fu - esimd::simd<float, 128>(uh)), wl(fw - esimd::simd<float, 128>(wh));
#pragma unroll
                for (int ib = 0; ib < 4; ++ib) {
                    const uint32_t toff = static_cast<uint32_t>((lb * 4 + ib) * 512);
                    const esimd::simd<half, 256> th = sld<half, 256>(kTh + toff), tl = sld<half, 256>(kTl + toff);
                    esimd::simd<float, 128> xa = au.select<128, 1>(ib * 128), ya = aw.select<128, 1>(ib * 128);
                    xa = xmx::dpas<8, 8, float, float, half, half>(xa, th, uh);
                    xa = xmx::dpas<8, 8, float, float, half, half>(xa, tl, uh);
                    xa = xmx::dpas<8, 8, float, float, half, half>(xa, th, ul);
                    ya = xmx::dpas<8, 8, float, float, half, half>(ya, th, wh);
                    ya = xmx::dpas<8, 8, float, float, half, half>(ya, tl, wh);
                    ya = xmx::dpas<8, 8, float, float, half, half>(ya, th, wl);
                    au.select<128, 1>(ib * 128) = xa;
                    aw.select<128, 1>(ib * 128) = ya;
                }
            }
            float* uu = sc.uv + unit * kUvE;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                esimd::simd<float, kC> row;
#pragma unroll
                for (int ib = 0; ib < 4; ++ib)
                    row.select<16, 1>(ib * 16) = au.select<16, 1>(ib * 128 + c * 16);
                esimd::block_store<float, kC>(uu + (c0 + c) * kC, row);
            }
            // Wk^T blocks [ib][cb]: this item's 4 c pairs are 128 contiguous f16
            half* wu = sc.wk + unit * kWkE;
#pragma unroll
            for (int ib = 0; ib < 4; ++ib) {
                esimd::simd<float, 128> ow;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ow.select<16, 2>(p * 32) = aw.select<16, 1>(ib * 128 + (2 * p) * 16);
                    ow.select<16, 2>(p * 32 + 1) = aw.select<16, 1>(ib * 128 + (2 * p + 1) * 16);
                }
                esimd::block_store<half, 128>(wu + (ib * 8 + cb) * 256 + (cq / 2) * 32, esimd::simd<half, 128>(ow));
            }
            if (li == 0) sc.gc[unit] = exp1(glast);
        }
    }
};

struct GdnScanRun {
    ScanRows r;
    ScanScratch sc;
    const float* state_in;
    float* state_out;
    float* out;  // [rows, Hv, Dv]

    auto get(syclex::properties_tag) const { return syclex::properties{intelex::grf_size<256>}; }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t kSW = 0, kSQ = 16384, kSK = 32768, kSM = 49152,
                           kSKL = 57344;      // Wk^T, Qg^T, Kt hi, M^T, Kt lo
        constexpr int kBlk = 144;             // staged 512-byte blocks
        constexpr uint32_t kSO = kBlk * 512;  // 2 x [16 rows][128] f32 output tiles
        constexpr uint32_t kTile = 16 * kD * 4;
        constexpr int kPer = kBlk / kItems;  // blocks staged per item
        esimd::slm_init<kSO + 2 * kTile>();
        const int64_t vh = r.v_heads, VW = vh * kD;
        const int hv = static_cast<int>(it.get_group(0)), li = static_cast<int>(it.get_local_id(0)), r0 = li * kRows;
        // S: our [key c][value r] per head; a thread holds value rows r0.. r0 + 7, as [cb][8 rows][16 c]
        const float* Sp = state_in + static_cast<size_t>(hv) * kD * kD + r0;
        esimd::simd<float, kRows * kD> Sa;
#pragma unroll
        for (int c = 0; c < kD; ++c)
            Sa.select<kRows, 16>((c / 16) * 128 + c % 16) = esimd::block_load<float, kRows>(Sp + c * kD);
        int tile_ctr = 0;
        for (int ch = 0; ch < static_cast<int>(r.chunks); ++ch) {
            const int64_t s = r.first + static_cast<int64_t>(ch) * kC;
            const size_t unit = static_cast<size_t>(ch) * static_cast<size_t>(vh) + static_cast<size_t>(hv);
            esimd::barrier();  // the previous chunk's local memory readers are done
            {
                esimd::simd<half, kPer * 256> blk;
#pragma unroll
                for (int k = 0; k < kPer; ++k) {
                    const int b = li * kPer + k;
                    const half* src = b < 32    ? sc.wk + unit * kWkE + b * 256
                                      : b < 64  ? sc.qg + unit * kWkE + (b - 32) * 256
                                      : b < 96  ? sc.kt + unit * kKtE + (b - 64) * 256
                                      : b < 112 ? sc.mt + unit * kMtE + (b - 96) * 256
                                                : sc.kt_lo + unit * kKtE + (b - 112) * 256;
                    blk.select<256, 1>(k * 256) = esimd::block_load<half, 256>(src);
                }
#pragma unroll
                for (int k = 0; k < kPer; ++k)
                    sst<half, 256>(static_cast<uint32_t>((li * kPer + k) * 512), blk.select<256, 1>(k * 256));
            }
            esimd::simd<float, kRows * kC> uvt;  // [rr][i]
#pragma unroll
            for (int rr = 0; rr < kRows; ++rr)
                uvt.select<kC, 1>(rr * kC) = esimd::block_load<float, kC>(sc.uv + unit * kUvE + (r0 + rr) * kC);
            const float gc = sc.gc[unit];
            esimd::barrier();
            esimd::simd<half, kRows * kC> Ub, Ul;  // U hi / lo, [t][8][16]
            for (int t = 0; t < kC / 16; ++t) {
                esimd::simd<float, 128> X(0.f), Y(0.f);
#pragma unroll
                for (int cb = 0; cb < 8; ++cb) {
                    const esimd::simd<half, 256> bw = sld<half, 256>(kSW + static_cast<uint32_t>((t * 8 + cb) * 512));
                    const esimd::simd<half, 256> bq = sld<half, 256>(kSQ + static_cast<uint32_t>((t * 8 + cb) * 512));
                    const esimd::simd<half, 128> a = Sa.select<128, 1>(cb * 128);
                    X = xmx::dpas<8, 8, float, float, half, half>(X, bw, a);
                    Y = xmx::dpas<8, 8, float, float, half, half>(Y, bq, a);
                }
                esimd::simd<float, 128> uf =
                    uvt.bit_cast_view<float, kRows, kC>().select<kRows, 1, 16, 1>(0, t * 16).read();
                uf -= X;
                {
                    const esimd::simd<half, 128> uh(uf);
                    Ub.select<128, 1>(t * 128) = uh;
                    Ul.select<128, 1>(t * 128) = esimd::simd<half, 128>(uf - esimd::simd<float, 128>(uh));
                }
                esimd::simd<float, 128> O = Y;
                for (int jb = 0; jb <= t; ++jb) {
                    const esimd::simd<half, 256> bm = sld<half, 256>(kSM + static_cast<uint32_t>((t * 4 + jb) * 512));
                    const esimd::simd<half, 128> a = Ub.select<128, 1>(jb * 128);
                    O = xmx::dpas<8, 8, float, float, half, half>(O, bm, a);
                    const esimd::simd<half, 128> al = Ul.select<128, 1>(jb * 128);
                    O = xmx::dpas<8, 8, float, float, half, half>(O, bm, al);
                }
                // O^T tile [8 r][16 i] -> local memory rows [16 i][128 r] (double-buffered), then item li stores row li
                esimd::simd<float, 128> ot;  // [i][r]
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    ot.select<kRows, 1>(i * kRows) = O.select<kRows, 16>(i);
                const esimd::simd<uint32_t, 128> lane(0, 1);
                const uint32_t buf = kSO + static_cast<uint32_t>(tile_ctr & 1) * kTile;
                esimd::simd<uint32_t, 128> off =
                    buf + (lane >> 3) * (kD * 4) + static_cast<uint32_t>(r0 * 4) + (lane & 7) * 4u;
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    esimd::slm_scatter<float, 32>(off.select<32, 1>(h * 32), ot.select<32, 1>(h * 32));
                esimd::barrier();
                const int64_t row = s + t * 16 + li;
                esimd::block_store<float, kD>(out + row * VW + hv * kD,
                                              sld<float, kD>(buf + static_cast<uint32_t>(li * kD * 4)));
                ++tile_ctr;
            }
#pragma unroll
            for (int cb = 0; cb < 8; ++cb) {
                esimd::simd<float, 128> acc = Sa.select<128, 1>(cb * 128) * gc;
#pragma unroll
                for (int ib = 0; ib < 4; ++ib) {
                    const esimd::simd<half, 256> bk = sld<half, 256>(kSK + static_cast<uint32_t>((cb * 4 + ib) * 512));
                    const esimd::simd<half, 128> a = Ub.select<128, 1>(ib * 128);
                    acc = xmx::dpas<8, 8, float, float, half, half>(acc, bk, a);
                    const esimd::simd<half, 256> bkl =
                        sld<half, 256>(kSKL + static_cast<uint32_t>((cb * 4 + ib) * 512));
                    const esimd::simd<half, 128> al = Ul.select<128, 1>(ib * 128);
                    acc = xmx::dpas<8, 8, float, float, half, half>(acc, bkl, a);
                    acc = xmx::dpas<8, 8, float, float, half, half>(acc, bk, al);
                }
                Sa.select<128, 1>(cb * 128) = acc;
            }
        }
        float* So = state_out + static_cast<size_t>(hv) * kD * kD + r0;
#pragma unroll
        for (int c = 0; c < kD; ++c)
            esimd::block_store<float, kRows>(So + c * kD, Sa.select<kRows, 16>((c / 16) * 128 + c % 16).read());
    }
};

}  // namespace

bool gdn_scan_fits(const GdnShape& s) {
    return s.dk == kD && s.dv == kD && s.kernel == 4 && s.k_heads > 0 && s.v_heads % s.k_heads == 0;
}

void gdn_scan_split(int64_t position, int64_t tokens, int64_t& lead, int64_t& chunks) {
    const int64_t f = (kC - position % kC) % kC;
    lead = f < tokens ? f : tokens;
    chunks = tokens > f ? (tokens - f) / kC : 0;
}

size_t gdn_scan_scratch_bytes(const GdnShape& s, int64_t chunks) {
    return static_cast<size_t>(chunks * s.v_heads) * kUnitBytes;
}

void gdn_scan(sycl::queue& q, Scratch& scratch, const GdnShape& s, const float* y, const GdnGates& gates, int64_t first,
              int64_t chunks, const float* state_in, float* state_out, float* out) {
    XS_CHECK(gdn_scan_fits(s), "sycl gdn_scan: heads of ", s.dk, " x ", s.dv);
    if (chunks <= 0) return;
    const int64_t units = chunks * s.v_heads;
    const ScanScratch sc = carve(scratch.get(gdn_scan_scratch_bytes(s, chunks)), units);
    const ScanRows rows{y,        gates.a,      gates.b,          gates.dt_bias, gates.neg_a,
                        gates.ld, s.channels(), s.k_heads * s.dk, s.v_heads,     s.v_heads / s.k_heads,
                        first,    chunks,       s.tiled};
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(units) * kItems, kItems), GdnScanPre{rows, sc});
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(s.v_heads) * kItems, kItems),
                      GdnScanRun{rows, sc, state_in, state_out, out});
}

}  // namespace xs::sycl_be

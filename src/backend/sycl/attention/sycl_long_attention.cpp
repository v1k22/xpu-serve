// Fused attention over long sequences where every query sees every key (a DiT's image tokens, an encoder's), at
// head_dim 128, on the matrix engines through DPAS and 2D block loads (sycl_xmx.h).
//
// A work-group is 16 sub-groups of 16 lanes, 8 pairs; a pair owns 16 query rows of one head, so a work-group covers
// 128 rows, and consecutive work-groups take one head's rows (they share its K and V in L2). Keys go by blocks of 64:
//  - The scores are computed transposed, S^T = K Q^T: K tiles (8 keys x 16 columns) are the A operand, read by plain
//    2D block loads of 32 keys x 32 columns; Q^T (16 columns x 16 rows) is the B operand, loaded once into registers
//    by transposed 2D loads (64 registers). Lane = query row, so a row's maximum and sum stay in its lane.
//  - Sub-group s of a pair scores keys [32 s, 32 s + 32) of the block. The pair exchanges its row maxima and P (f16,
//    as 8 x 16 A tiles) through local memory, and each sub-group accumulates O = P V for all 16 rows over its own 64
//    of the 128 columns (V tiles by VNNI-transform 2D loads, kept in L1).
//  - One work-group barrier a block: iteration b scores block b and publishes its maxima; after the barrier it adds
//    P V of block b - 1, rescales O to block b's maxima and writes block b's P (P and the maxima double-buffered).
//  - The work-group prefetches the next block of K and V into L1, a 2 KB piece a sub-group.
// q in f32 is rounded to f16 once, times scale * log2(e) (the existing kernel rounds q itself: the errors are
// statistically the same); q in f16 is read as it is and the scale applied to the scores in f32. The reduction order
// is fixed and there are no atomics: the output is the same run to run. 64.6 TFLOPS at 4096 x 4109 tokens and 32
// heads on the Arc Pro B60, 70 at 16384 (FlashKernel: 12.3 and 10.4).

#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "util/error.h"

// The vectors' largest elements: maximumnum where the compiler has it (oneAPI 2026), else maxnum, the same for the
// scores here (no NaN; a -0 against a 0 changes no exponential).
#if __has_builtin(__builtin_elementwise_maximumnum)
#define XS_VEC_MAX __builtin_elementwise_maximumnum
#else
#define XS_VEC_MAX __builtin_elementwise_max
#endif

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr int kD = 128;
constexpr int kCacheL1L3 = 4;  // cache controls of a 2D block load or prefetch: cached in L1 and L3

// Lane l: p[i * 16 + l], i = 0..7 (one block read of 256 bytes of local memory).
inline ushort8_v slm_block_read8(const uint16_t* p) {
#ifdef __SYCL_DEVICE_ONLY__
    auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(
        const_cast<uint16_t*>(p));
    return __spirv_SubgroupBlockReadINTEL<ushort8_v>(mp.get_decorated());
#else
    (void)p;
    return {};
#endif
}

struct LongArgs {
    long qbase, kbase, vbase;  // 64-byte aligned
    void* out;
    const float* bias;
    int qw, kw;  // surface widths (= pitches) in bytes of q [T, Hq * D] and of k, v [N, Hkv * D]
    int tokens, keys, q_heads, group;
    int row_blocks;  // work-groups a query head
    float c2;        // scale * log2(e)
};

// SCALE 0: q rounded to f16 times scale * log2(e); 1: q rounded to f16 as it is (exactly when it is f16), the scale
// applied to the scores in f32.
template <bool BIAS, typename QT, typename OT, int SCALE>
struct LongAttentionKernel {
    static_assert(SCALE == 0 || SCALE == 1);
    static constexpr int kSg = 16;   // lanes
    static constexpr int kSgs = 16;  // sub-groups a work-group (8 pairs)
    static constexpr int kBc = 64;   // keys a block
    static constexpr int kHalf = kBc / 2;
    static constexpr int kPairs = kSgs / 2;
    static constexpr int kWgRows = kPairs * 16;
    static constexpr int kSt = kHalf / 8;  // S^T tiles (8 keys x 16 rows) a sub-group scores
    static constexpr int kDc = kD / 2;     // O columns a sub-group accumulates
    static constexpr int kOt = kDc / 16;
    static constexpr int kPBytes = 16 * kBc * 2;                     // P of a pair: 16 rows x kBc keys, f16
    static constexpr int kPairBytes = 2 * kPBytes + 2 * 2 * 16 * 4;  // P and the maxima, double-buffered
    static constexpr size_t kSlmBytes = size_t{kPairs} * kPairBytes;
    static constexpr int kWg = kSgs * kSg;

    LongArgs a;
    sycl::local_accessor<uint8_t, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int pr = sgi / 2, hs = sgi % 2;  // pair; half (the keys it scores, the O columns it owns)
        const int wg = static_cast<int>(it.get_group(0));
        const int h = wg / a.row_blocks;
        const int rb = wg % a.row_blocks;
        const int hk = h / a.group;
        const int t0 = rb * kWgRows + pr * 16;
        uint8_t* base = slm.template get_multi_ptr<sycl::access::decorated::no>().get() + pr * kPairBytes;
        uint16_t* pbuf0 = reinterpret_cast<uint16_t*>(base);          // [2][row tile][key tile][8 x 16]
        float* xbuf0 = reinterpret_cast<float*>(base + 2 * kPBytes);  // [2][half][16 rows]

        // Q^T as B tiles (16 columns x 16 rows), rounded to f16: lane n = row t0 + n, dword p = columns (2 p, 2 p + 1)
        // of the 16-column step; by transposed 2D loads (rows past T read as zero)
        int8_v qb[8];
        {
            const int qw1 = a.qw - 1, th1 = a.tokens - 1;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if constexpr (sizeof(QT) == 4) {
                    #pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        const uint8_v w = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
                            a.qbase, qw1, th1, qw1, int2_v{h * kD + kk * 16 + hf * 8, t0});
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x0 = sycl::bit_cast<float>(w[2 * p]) * (SCALE == 0 ? a.c2 : 1.0f);
                            const float x1 = sycl::bit_cast<float>(w[2 * p + 1]) * (SCALE == 0 ? a.c2 : 1.0f);
                            qb[kk][hf * 4 + p] =
                                static_cast<int>(sycl::bit_cast<uint32_t>(sycl::vec<sycl::half, 2>(x0, x1)));
                        }
                    }
                } else {
                    const uint8_v w = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
                        a.qbase, qw1, th1, qw1, int2_v{(h * kD + kk * 16) / 2, t0});
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        if constexpr (SCALE == 0) {
                            const auto hv = sycl::bit_cast<sycl::vec<sycl::half, 2>>(w[p]);
                            const float x0 = static_cast<float>(hv[0]) * a.c2;
                            const float x1 = static_cast<float>(hv[1]) * a.c2;
                            qb[kk][p] = static_cast<int>(sycl::bit_cast<uint32_t>(sycl::vec<sycl::half, 2>(x0, x1)));
                        } else {
                            qb[kk][p] = static_cast<int>(w[p]);  // q exactly
                        }
                    }
                }
            }
        }

        const int kw1 = a.kw - 1, nh1 = a.keys - 1;
        const int kxh = hk * kD;             // this head's first column of k and v, in halves
        const int vxh = hk * kD + hs * kDc;  // ... of this sub-group's half of v

        float m_run = kNegInf;  // lane n: row n's running maximum (scaled, log2 units)
        float ls = 0.0f;        // lane n: row n's denominator over the keys this sub-group scored
        float8_v o[2][kOt];     // [row tile][column tile]: lane = column, element i = row
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int dt = 0; dt < kOt; ++dt)
                o[rt][dt] = 0.0f;
        }

        // the work-group's share of the next block: K and V, each 2 x 4 pieces of 32 keys x 32 columns (2 KB)
        auto prefetch = [&](int kb) {
            constexpr int kUnits = 2 * (kBc / 32) * 4;
            #pragma unroll
            for (int u0 = 0; u0 < kUnits; u0 += kSgs) {
                const int u = u0 + sgi;
                if (u0 + kSgs <= kUnits || u < kUnits) {
                    const bool isv = u >= kUnits / 2;
                    const int uu = isv ? u - kUnits / 2 : u;
                    const int r = kb + kBc + (uu / 4) * 32, c = (uu % 4) * 32;
                    __builtin_IB_subgroup_block_read_prefetch_u16_m32k16v2(isv ? a.vbase : a.kbase, kw1, nh1, kw1,
                                                                           int2_v{kxh + c, r}, kCacheL1L3);
                }
            }
        };
        // O += P V over block kb, P (both halves) from pb
        auto pv = [&](int kb, const uint16_t* pb) {
            #pragma unroll
            for (int kq = 0; kq < kBc / 32; ++kq) {
                short8_v pa[2][2];  // [row tile][16-key step]
                #pragma unroll
                for (int rt = 0; rt < 2; ++rt) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        pa[rt][u] =
                            __builtin_bit_cast(short8_v, slm_block_read8(pb + (rt * (kBc / 16) + 2 * kq + u) * 128));
                    }
                }
                #pragma unroll
                for (int dp = 0; dp < kOt; dp += 2) {
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint16_v w = __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(
                            a.vbase, kw1, nh1, kw1, int2_v{vxh + dp * 16, kb + kq * 32 + u * 16}, kCacheL1L3);
                        int8_v v0, v1;  // (element copies: a .lo / .hi bit_cast here miscompiled)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            v0[i] = static_cast<int>(w[i]);
                            v1[i] = static_cast<int>(w[8 + i]);
                        }
                        #pragma unroll
                        for (int rt = 0; rt < 2; ++rt) {
                            o[rt][dp] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[rt][dp], pa[rt][u], v0);
                            o[rt][dp + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[rt][dp + 1], pa[rt][u], v1);
                        }
                    }
                }
            }
        };
        // block kb (buffer parity par): its scores, the pair's maxima, P V of the block before, this block's P
        auto step = [&]<bool MASK, bool FIRST>(int kb, int par) {
            prefetch(kb);
            const int k0 = kb + hs * kHalf;  // this sub-group's first key
            // S^T [32 keys x 16 rows]: tile j = keys k0 + 8 j .. + 7, element i = key 8 j + i, lane = row
            float8_v st[kSt];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {  // 32 columns a load
                const ushort64_v kt = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(a.kbase, kw1, nh1, kw1,
                                                                                         int2_v{kxh + c * 32, k0});
                #pragma unroll
                for (int v = 0; v < 2; ++v) {
                    #pragma unroll
                    for (int j = 0; j < kSt; ++j) {
                        short8_v ka;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            ka[i] = static_cast<short>(kt[32 * v + 8 * j + i]);
                        if (c == 0 && v == 0) {
                            st[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(float8_v(0.0f), ka, qb[0]);
                        } else {
                            st[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(st[j], ka, qb[2 * c + v]);
                        }
                    }
                }
            }
            if constexpr (SCALE == 1) {
                #pragma unroll
                for (int j = 0; j < kSt; ++j)
                    st[j] *= a.c2;
            }
            if constexpr (BIAS || MASK) {  // the bias (log2 units); keys past N: -inf
                float bl[kHalf / 16];
                #pragma unroll
                for (int q = 0; q < kHalf / 16; ++q) {
                    const int key = k0 + 16 * q + lane;
                    float add = 0.0f;
                    if constexpr (BIAS) add = a.bias[sycl::min(key, nh1)] * kLog2e;
                    if constexpr (MASK) add = key < a.keys ? add : kNegInf;
                    bl[q] = add;
                }
                #pragma unroll
                for (int j = 0; j < kSt; ++j) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        st[j][i] += sycl::select_from_group(sg, bl[j / 2], (j % 2) * 8 + i);
                }
            }
            // row maxima: this sub-group's, then the pair's through local memory
            float8_v vm = st[0];
            #pragma unroll
            for (int j = 1; j < kSt; ++j)
                vm = XS_VEC_MAX(vm, st[j]);
            float mloc = vm[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i)
                mloc = sycl::fmax(mloc, vm[i]);
            float* xb = xbuf0 + par * 32;
            xb[hs * 16 + lane] = mloc;
            sycl::group_barrier(it.get_group());
            const float mb = sycl::fmax(mloc, xb[(1 - hs) * 16 + lane]);
            if constexpr (!FIRST) pv(kb - kBc, pbuf0 + (1 - par) * (kPBytes / 2));  // the block before's P V
            const float m_new = mb > m_run ? mb : m_run;
            // a row no key has reached yet keeps m -inf: it takes 0 as its reference, so that P and alpha are 0
            const float mref = (BIAS || MASK) && m_new == kNegInf ? 0.0f : m_new;
            const float alpha = sycl::native::exp2(m_run - mref);  // m_run -inf: 0
            const bool resc = sycl::any_of_group(sg, m_new != m_run);
            m_run = m_new;
            // P^T = exp2(S^T - m) as f16 A tiles (8 rows x 16 keys) in local memory: lane n writes row n's 8 keys
            uint16_t* pbuf = pbuf0 + par * (kPBytes / 2);
            float psum = 0.0f;
            #pragma unroll
            for (int j = 0; j < kSt; ++j) {
                sycl::vec<sycl::half, 8> pvv;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float p = sycl::native::exp2(st[j][i] - mref);
                    psum += p;
                    pvv[i] = sycl::half(p);
                }
                const int key = hs * kHalf + 8 * j;  // within the block
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(pbuf + ((lane / 8) * (kBc / 16) + key / 16) * 128 +
                                                             (lane % 8) * 16 + key % 16) = pvv;
            }
            ls = ls * alpha + psum;
            if (!FIRST && resc) {  // O to the new maxima (lane = column: row i's factor from lane i)
                #pragma unroll
                for (int rt = 0; rt < 2; ++rt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float al = sycl::select_from_group(sg, alpha, rt * 8 + i);
                        #pragma unroll
                        for (int dt = 0; dt < kOt; ++dt)
                            o[rt][dt][i] *= al;
                    }
                }
            }
        };

        const int nblocks = (a.keys + kBc - 1) / kBc;
        const bool tail = a.keys % kBc != 0;
        if (nblocks == 1) {
            if (tail) {
                step.template operator()<true, true>(0, 0);
            } else {
                step.template operator()<false, true>(0, 0);
            }
        } else {
            step.template operator()<false, true>(0, 0);
            const int nmain = tail ? nblocks - 1 : nblocks;
            for (int b = 1; b < nmain; ++b)
                step.template operator()<false, false>(b * kBc, b & 1);
            if (tail) step.template operator()<true, false>((nblocks - 1) * kBc, (nblocks - 1) & 1);
        }
        sycl::group_barrier(it.get_group());
        pv((nblocks - 1) * kBc, pbuf0 + ((nblocks - 1) & 1) * (kPBytes / 2));

        // the rows' denominators: both halves' sums (in the maxima buffer the next block would have taken)
        float* lb = xbuf0 + (nblocks & 1) * 32;
        lb[hs * 16 + lane] = ls;
        sycl::group_barrier(it.get_group());
        const float l = ls + lb[(1 - hs) * 16 + lane];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;  // a row no key reaches: zero
        OT* op = static_cast<OT*>(a.out);
        const size_t ldq = size_t(a.q_heads) * kD;
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float iv = sycl::select_from_group(sg, inv, rt * 8 + i);
                const int row = t0 + rt * 8 + i;
                if (row < a.tokens) {
                    #pragma unroll
                    for (int dt = 0; dt < kOt; ++dt) {
                        op[size_t(row) * ldq + h * kD + hs * kDc + dt * 16 + lane] = static_cast<OT>(o[rt][dt][i] * iv);
                    }
                }
            }
        }
    }
};

template <typename QT, typename OT, int SCALE>
void launch(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, const AttentionShape& s) {
    LongArgs a{};
    a.qbase = static_cast<long>(reinterpret_cast<uintptr_t>(qp));
    a.kbase = static_cast<long>(reinterpret_cast<uintptr_t>(k));
    a.vbase = static_cast<long>(reinterpret_cast<uintptr_t>(v));
    a.out = out;
    a.bias = s.key_bias;
    a.qw = static_cast<int>(s.q_heads * kD * static_cast<int64_t>(sizeof(QT)));
    a.kw = static_cast<int>(s.kv_heads * kD * 2);
    a.tokens = static_cast<int>(s.tokens);
    a.keys = static_cast<int>(s.kv_len);
    a.q_heads = static_cast<int>(s.q_heads);
    a.group = static_cast<int>(s.q_heads / s.kv_heads);
    a.c2 = s.scale * kLog2e;
    const auto go = [&]<bool BIAS>() {
        using K = LongAttentionKernel<BIAS, QT, OT, SCALE>;
        a.row_blocks = static_cast<int>((s.tokens + K::kWgRows - 1) / K::kWgRows);
        const size_t wgs = static_cast<size_t>(s.q_heads) * static_cast<size_t>(a.row_blocks);
        syclex::submit(q, [&](sycl::handler& h) {
            K kern{a, sycl::local_accessor<uint8_t, 1>(sycl::range<1>(K::kSlmBytes), h)};
            syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kWg, K::kWg), kern);
        });
    };
    if (s.key_bias != nullptr) {
        go.template operator()<true>();
    } else {
        go.template operator()<false>();
    }
}

}  // namespace

bool long_attention_shape_fits(const AttentionShape& s) {
    constexpr int64_t kMax = int64_t{1} << 24;  // 2D block surfaces: extents below 2^24
    if (s.head_dim != kD || s.causal || s.window > 0 || s.block > 0 || s.anchored || s.softcap != 0.0f) return false;
    if (s.groups != nullptr || s.reach != nullptr || s.rel != nullptr || s.sink != nullptr) return false;
    return s.tokens >= kLongAttentionMinTokens && s.kv_len > 0 && s.kv_heads > 0 && s.q_heads % s.kv_heads == 0 &&
           s.tokens < kMax && s.kv_len < kMax && s.q_heads * kD * 4 < kMax;
}

bool long_attention_fits(const AttentionShape& s, const void* q, const void* k, const void* v) {
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    return long_attention_shape_fits(s) && aligned(q) && aligned(k) && aligned(v);
}

template <typename QT, typename OT>
void long_attention(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, const AttentionShape& s) {
    XS_CHECK(long_attention_fits(s, qp, k, v), "sycl: long_attention does not take this shape");
    launch<QT, OT, std::is_same_v<QT, float> ? 0 : 1>(q, qp, k, v, out, s);
}

template void long_attention<float, float>(sycl::queue&, const float*, const half*, const half*, float*,
                                           const AttentionShape&);
template void long_attention<half, float>(sycl::queue&, const half*, const half*, const half*, float*,
                                          const AttentionShape&);
template void long_attention<float, half>(sycl::queue&, const float*, const half*, const half*, half*,
                                          const AttentionShape&);
template void long_attention<half, half>(sycl::queue&, const half*, const half*, const half*, half*,
                                         const AttentionShape&);

}  // namespace xs::sycl_be

// Attention within blocks of 256 tokens at head_dim 72, 16 heads each with its own K / V head, not causal, no bias:
// a SigLIP So400m tower at 224 x 224 (256 patches an image), several images in one launch (AttentionShape::block).
// q, k, v f16 [T, 16 * 72] row-major (T a multiple of 256); out f32 or f16.
//
// One work-group per (image, head): 16 sub-groups of 16 query rows are the image's 256 rows.
//  - Staging: the pair's K (256 x 72) goes to local memory as 8 x 16 A tiles (d zero-padded to 80) and V as packed
//    (VNNI) 16 x 16 B tiles (two key rows interleaved: one 32-byte store per 2 keys x 8 d). Every work-item issues all
//    its global loads (16-byte row pieces, neighbours on neighbouring pieces) before its stores: one burst of ~72 KB
//    in flight a work-group. Every later tile read is one contiguous block load from local memory.
//  - Scores as S^T = K Q^T: A = K tiles, B = Q^T (5 tiles in registers, read once by transposed 2D block loads whose
//    bounds zero d >= 72). Lane = query row, so the online softmax (max, exp2, sum, rescale) is per lane.
//  - P (f16, normalized to the running maximum) goes through 1 KB of the sub-group's local memory as A tiles; O = P V
//    in 2 x 5 accumulators of 8 rows x 16 d (d 72..79 computed, never stored).
//  - Output: f32 by bounds-checked 2D block stores; f16 through local memory and 16-byte row pieces.
// 98 KB of local memory: one work-group a core. On the Arc B390 at 3 images: 40 us with q, k and v in the cache,
// 105 to 117 from memory; the flash kernel took 194 and 246 (its sub-groups waited out each K / V load in turn).

#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/attention/sycl_attention.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace mxi = sycl::ext::intel::experimental::matrix;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kH = 16;
constexpr int kD = 72;
constexpr int kW = kH * kD;
constexpr int kBlock = 256;
constexpr int kDp = 80;  // the head padded to 5 d-steps of 16 in Q K^T
constexpr int kKk = kDp / 16;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

using Acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16>;
using TileA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, 8, 16, mx::layout::row_major>;
using TileBt = mx::joint_matrix<sycl::sub_group, half, mx::use::b, 16, 16, mx::layout::col_major>;
using TileBp = mx::joint_matrix<sycl::sub_group, half, mx::use::b, 16, 16, mx::layout::ext_intel_packed>;

template <typename T>
auto local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

template <typename T>
auto global_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

// f(x, i) over an accumulator's elements; a lane holds one column, its element i is row i.
template <typename F>
inline void for_elems(sycl::sub_group sg, Acc& c, F&& f) {
    int i = 0;
    mxi::joint_matrix_apply(sg, c, [&](float& x, size_t, size_t) {
        f(x, i);
        ++i;
    });
}

template <typename OT, int BC, int NH>
struct BlockAttentionKernel {
    static constexpr int kSgs = 16;
    static constexpr int KC = kBlock / NH;
    static constexpr int kKsHalves = (KC / 8) * kKk * 128;        // K A tiles (kt, kk)
    static constexpr int kVpHalves = kKk * (KC / 16) * 256;       // V packed B tiles (dt, ks)
    static constexpr int kPbHalves = kSgs * 2 * (BC / 16) * 128;  // P A tiles (mt, s) per sub-group
    static constexpr int kSlmHalves = kKsHalves + kVpHalves + kPbHalves;
    static constexpr int kKt = BC / 8;
    static constexpr int kKs = BC / 16;
    static constexpr int kWg = kSgs * kSg;

    const half* q;
    const half* k;
    const half* v;
    OT* out;
    int64_t T;
    float qk2;
    sycl::local_accessor<half, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const int w = static_cast<int>(it.get_local_linear_id());
        const int64_t pair = static_cast<int64_t>(it.get_group(0));
        const int64_t cam = pair / kH;
        const int h = static_cast<int>(pair % kH);
        const int64_t c0 = cam * kBlock;
        half* base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        half* ks = base;
        half* vp = base + kKsHalves;
        half* pb = base + kKsHalves + kVpHalves + sgi * 2 * kKs * 128;

        // K tiles of d-step 4: columns 8..15 (d 72..79) zero once; staging never writes them
        for (int j = w; j < KC; j += kWg)
            *reinterpret_cast<sycl::vec<half, 8>*>(ks + ((j / 8) * kKk + 4) * 128 + (j % 8) * 16 + 8) =
                sycl::vec<half, 8>(half(0.0f));
        const int64_t r0 = c0 + sgi * 16;
        TileBt qb[kKk];
        #pragma unroll
        for (int kk = 0; kk < kKk; ++kk) {
            mxi::joint_matrix_load_checked(sg, qb[kk], global_ptr(q), kW, static_cast<size_t>(T),
                                           static_cast<size_t>(h * kD + kD), static_cast<size_t>(r0),
                                           static_cast<size_t>(h * kD + kk * 16));
        }
        float m_old = kNegInf, l = 0.0f;  // lane = row
        Acc o[2][kKk];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int dt = 0; dt < kKk; ++dt)
                mx::joint_matrix_fill(sg, o[mt][dt], 0.0f);
        }

        for (int ch = 0; ch < NH; ++ch) {
            if (ch > 0) sycl::group_barrier(it.get_group());
            const int64_t kr0 = c0 + ch * KC;  // first key row of the chunk
            {
                // K: (key j, 16-byte chunk c of 9); V: (key pair jp, chunk c): loads first, then SLM stores
                constexpr int kKTasks = KC * 9, kVTasks = KC / 2 * 9;
                constexpr int kKIt = (kKTasks + kWg - 1) / kWg, kVIt = (kVTasks + kWg - 1) / kWg;
                {  // K: loads, then stores (two phases keep fewer registers live next to O and Q)
                    sycl::vec<half, 8> kr[kKIt];
                    #pragma unroll
                    for (int i = 0; i < kKIt; ++i) {
                        const int f = w + i * kWg;
                        if (f < kKTasks)
                            kr[i] = *reinterpret_cast<const sycl::vec<half, 8>*>(k + (kr0 + f / 9) * kW + h * kD +
                                                                                 (f % 9) * 8);
                    }
                    #pragma unroll
                    for (int i = 0; i < kKIt; ++i) {
                        const int f = w + i * kWg;
                        const int j = f / 9, c = f % 9;
                        if (f < kKTasks)
                            *reinterpret_cast<sycl::vec<half, 8>*>(ks + ((j / 8) * kKk + c / 2) * 128 + (j % 8) * 16 +
                                                                   (c % 2) * 8) = kr[i];
                    }
                }
                {
                    sycl::vec<half, 8> va[kVIt], vb[kVIt];
                    #pragma unroll
                    for (int i = 0; i < kVIt; ++i) {
                        const int f = w + i * kWg;
                        if (f < kVTasks) {
                            const half* src = v + (kr0 + 2 * (f / 9)) * kW + h * kD + (f % 9) * 8;
                            va[i] = *reinterpret_cast<const sycl::vec<half, 8>*>(src);
                            vb[i] = *reinterpret_cast<const sycl::vec<half, 8>*>(src + kW);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < kVIt; ++i) {
                        const int f = w + i * kWg;
                        const int jp = f / 9, c = f % 9;
                        if (f < kVTasks) {
                            sycl::vec<half, 16> pk;
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                pk[2 * e] = va[i][e];
                                pk[2 * e + 1] = vb[i][e];
                            }
                            *reinterpret_cast<sycl::vec<half, 16>*>(vp + ((c / 2) * (KC / 16) + jp / 8) * 256 +
                                                                    (jp % 8) * 32 + (c % 2) * 16) = pk;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());

            for (int blk = 0; blk < KC / BC; ++blk) {
                Acc st[kKt];
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt)
                    mx::joint_matrix_fill(sg, st[kt], 0.0f);
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    #pragma unroll
                    for (int kk = 0; kk < kKk; ++kk) {
                        TileA ka;
                        mx::joint_matrix_load(sg, ka, local_ptr(ks + ((blk * kKt + kt) * kKk + kk) * 128), 16);
                        mx::joint_matrix_mad(sg, st[kt], ka, qb[kk], st[kt]);
                    }
                }
                float mb = kNegInf;
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    for_elems(sg, st[kt], [&](float& x, int) {
                        x *= qk2;
                        mb = sycl::fmax(mb, x);
                    });
                }
                const float m_new = sycl::fmax(m_old, mb);
                const float alpha = sycl::native::exp2(m_old - m_new);
                m_old = m_new;
                l *= alpha;
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    sycl::vec<half, 8> pv;
                    for_elems(sg, st[kt], [&](float& x, int i) {
                        const float p = sycl::native::exp2(x - m_new);
                        l += p;
                        pv[i] = static_cast<half>(p);
                    });
                    *reinterpret_cast<sycl::vec<half, 8>*>(pb + ((lane / 8) * kKs + kt / 2) * 128 + (lane % 8) * 16 +
                                                           (kt % 2) * 8) = pv;
                }
                if (sycl::any_of_group(sg, alpha != 1.0f)) {
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        float al[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i)
                            al[i] = sycl::select_from_group(sg, alpha, mt * 8 + i);
                        #pragma unroll
                        for (int dt = 0; dt < kKk; ++dt)
                            for_elems(sg, o[mt][dt], [&](float& x, int i) { x *= al[i]; });
                    }
                }
                sycl::group_barrier(sg);
                #pragma unroll
                for (int s = 0; s < kKs; ++s) {
                    TileA pa[2];
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        mx::joint_matrix_load(sg, pa[mt], local_ptr(pb + (mt * kKs + s) * 128), 16);
                    #pragma unroll
                    for (int dt = 0; dt < kKk; ++dt) {
                        TileBp vt;
                        mx::joint_matrix_load(sg, vt, local_ptr(vp + (dt * (KC / 16) + blk * kKs + s) * 256), 32);
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt)
                            mx::joint_matrix_mad(sg, o[mt][dt], pa[mt], vt, o[mt][dt]);
                    }
                }
                sycl::group_barrier(sg);
            }
        }
        const float inv = 1.0f / l;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float iv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                iv[i] = sycl::select_from_group(sg, inv, mt * 8 + i);
            #pragma unroll
            for (int dt = 0; dt < kKk; ++dt) {
                for_elems(sg, o[mt][dt], [&](float& x, int i) { x *= iv[i]; });
                if constexpr (std::is_same_v<OT, float>) {
                    mxi::joint_matrix_store_checked(sg, o[mt][dt], global_ptr(out), kW, mx::layout::row_major,
                                                    static_cast<size_t>(T), static_cast<size_t>(h * kD + kD),
                                                    static_cast<size_t>(r0 + mt * 8),
                                                    static_cast<size_t>(h * kD + dt * 16));
                }
            }
        }
        if constexpr (!std::is_same_v<OT, float>) {
            // f16 out: the normalized O through SLM ([16 rows][80] f32 per sub-group, after every sub-group is done
            // with K, V and P), then 16-byte row pieces to global
            static_assert(kSgs * 16 * 80 * 2 <= kSlmHalves, "output staging");
            sycl::group_barrier(it.get_group());
            float* os = reinterpret_cast<float*>(base) + sgi * 16 * 80;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int dt = 0; dt < kKk; ++dt)
                    mx::joint_matrix_store(sg, o[mt][dt], local_ptr(os + mt * 8 * 80 + dt * 16), 80,
                                           mx::layout::row_major);
            }
            sycl::group_barrier(sg);
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int f = i * 16 + lane, row = f / 9, c = f % 9;
                const sycl::vec<float, 8> x = *reinterpret_cast<const sycl::vec<float, 8>*>(os + row * 80 + c * 8);
                *reinterpret_cast<sycl::vec<half, 8>*>(out + (r0 + row) * kW + h * kD + c * 8) =
                    x.template convert<half>();
            }
        }
    }
};

}  // namespace

bool block_attention_d72_fits(const AttentionShape& s, const void* q, const void* k, const void* v, const void* out) {
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    const bool plain = !s.causal && s.window == 0 && !s.anchored && s.softcap == 0.0f && s.rel == nullptr &&
                       s.sink == nullptr && s.reach == nullptr && s.groups == nullptr && s.key_bias == nullptr;
    const bool blocks = s.block == kBlock || (s.block == 0 && s.tokens == kBlock);
    return plain && blocks && s.head_dim == kD && s.q_heads == kH && s.kv_heads == kH && s.tokens == s.kv_len &&
           s.tokens % kBlock == 0 && aligned(q) && aligned(k) && aligned(v) && aligned(out);
}

template <typename OT>
void block_attention_d72(sycl::queue& q, const half* qp, const half* k, const half* v, OT* out,
                         const AttentionShape& s) {
    using K = BlockAttentionKernel<OT, 32, 1>;
    const int64_t pairs = s.tokens / kBlock * kH;
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{
            qp, k, v, out, s.tokens, s.scale * kLog2e, sycl::local_accessor<half, 1>(sycl::range<1>(K::kSlmHalves), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(pairs) * K::kWg, K::kWg), kernel);
    });
}

template void block_attention_d72<float>(sycl::queue&, const half*, const half*, const half*, float*,
                                         const AttentionShape&);
template void block_attention_d72<half>(sycl::queue&, const half*, const half*, const half*, half*,
                                        const AttentionShape&);

}  // namespace xs::sycl_be

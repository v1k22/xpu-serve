// Attention with one key / value head and head_dim 256 on the matrix engines (π0.5's prefix and action expert: eight
// query heads share the head): out[t, h] = softmax_j(scale * q[t, h] . k[j] + key_bias[j]) v[j], not causal.
//
// The T * Hq query rows (row t * Hq + h of q [T, Hq, 256]) all see the same keys: one attention of that many rows. A
// work-group of 4 sub-groups owns 32 rows; per block of 64 keys:
//  - scores: sub-group g computes S^T [its 16 keys x 32 rows] = K Q^T, K tiles by 2D block loads (the A operand), Q
//    staged once per work-group in local memory as packed B tiles. Lane = query row, so a row's maximum and sum are
//    the lane's own.
//  - the four sub-groups' row maxima meet in local memory (barrier 1); P = exp2(s - max), in [0, 1], goes there in
//    f16 as contiguous 8 x 16 A tiles (barrier 2); O is rescaled only where a row's maximum moved.
//  - O [32 rows x its 64 columns] += P [32 x 64] V [64 x 64]: 16 accumulators, every V tile feeding 4 DPAS (a
//    sub-group of 8 rows over the whole head fed one, which is why the flash kernel stops at head_dim 128).
// Loads are issued a step ahead by hand (IGC places a 2D block load just before its DPAS). One P and one maxima buffer
// suffice: a block writes them only after its barrier 1, which every sub-group reaches after its PV reads, so a
// work-group holds 20.5 KB of local memory and six share an Xe core. Few rows (the 50 action tokens): the keys are
// split between work-groups so that one wave of them fills the device, each writes its rows' partial [O, max, sum]
// and mqa_combine merges them. Scores stay in f32 in log2 units (exp2 is the hardware's exponential).
//
// Keys come in two parts (KvSecond: the expert's own keys after the prefix's): k1 / v1 [n1, 256], k2 / v2 [n2, 256].
// Every loop of fixed count is unrolled: IGC 2.43 left arrays of tiles in private memory behind rolled loops.

#include <algorithm>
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

constexpr int kSg = 16;  // the matrix engines' sub-group size (Xe2 and later)
constexpr int kTm = 8;
constexpr int kTn = 16;
constexpr int kTk = 16;
constexpr int kD = 256;  // head_dim
constexpr int kBc = 64;  // keys per block
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

using Acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn>;
using TileA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, kTm, kTk, mx::layout::row_major>;
using TileV = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::row_major>;
using TileQ = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::ext_intel_packed>;

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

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
inline void for_rows(sycl::sub_group sg, Acc& c, F&& f) {
    int i = 0;
    mxi::joint_matrix_apply(sg, c, [&](float& x, size_t, size_t) {
        f(x, i);
        ++i;
    });
}

template <typename OT>
struct MqaArgs {
    const half* q;
    const half* k1;
    const half* v1;
    int64_t n1;
    const half* k2;
    const half* v2;
    int64_t n2;
    const float* bias;
    OT* out;
    float* part;   // [split, rows, D] unnormalized
    float* ml;     // [split, rows, 2]: maximum (log2 units), denominator
    int64_t rows;  // T * Hq
    int64_t split;
    int64_t blocks1;  // key blocks of the first part
    int64_t blocks;
    float qk2;  // scale * log2(e)
};

template <typename OT>
struct MqaKernel {
    static constexpr int kSgs = 4;            // sub-groups a work-group
    static constexpr int kRows = 32;          // query rows a work-group
    static constexpr int kLt = kRows / 16;    // 16-row lane tiles of S^T
    static constexpr int kMt = kRows / kTm;   // 8-row tiles of O
    static constexpr int kKeys = kBc / kSgs;  // keys a sub-group scores per block
    static constexpr int kKt = kKeys / kTm;   // 8-key A tiles of K
    static constexpr int kCols = kD / kSgs;   // columns of O a sub-group accumulates
    static constexpr int kDt = kCols / kTn;
    static constexpr int kPk = kBc / kTk;  // 16-key steps of P V
    static constexpr int kPHalves = kRows * kBc;
    static constexpr int kQHalves = kLt * 16 * kD;
    static constexpr int kSlmFloats = kPHalves / 2 + kSgs * kRows + kQHalves / 2;
    static_assert(kKeys == kSg, "a sub-group's keys are its lanes (the key bias)");

    MqaArgs<OT> a;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int g = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t sp = wg % a.split;
        const int64_t r0 = (wg / a.split) * kRows;
        float* base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        half* pbuf = reinterpret_cast<half*>(base);                 // P: tiles (mt, step) of 8 x 16
        float* smax = base + kPHalves / 2;                          // [kSgs][kRows] maxima, then sums
        half* qslm = reinterpret_cast<half*>(smax + kSgs * kRows);  // Q^T as packed B tiles (lane tile, k step)

        // Q^T: lane tile c, k step kk is the 16 x 16 block of rows r0 + 16 c.., columns 16 kk.., packed in K pairs.
        auto* qw = reinterpret_cast<uint32_t*>(qslm);
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            const int64_t row = r0 + c * 16 + lane;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int kk = g * 4 + t;
                sycl::vec<uint32_t, 8> w(0u);
                if (row < a.rows) w = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(a.q + row * kD + kk * kTk);
                #pragma unroll
                for (int p = 0; p < 8; ++p)
                    qw[(c * 16 + kk) * 128 + p * 16 + lane] = w[p];
            }
        }
        sycl::group_barrier(it.get_group());

        const int64_t per = ceil_div(a.blocks, a.split);
        const int64_t b_begin = std::min(a.blocks, sp * per);
        const int64_t b_end = std::min(a.blocks, b_begin + per);

        float m_old[kLt];
        float ls[kLt];
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            m_old[c] = kNegInf;
            ls[c] = 0.0f;
        }
        Acc o[kMt][kDt];
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt)
                mx::joint_matrix_fill(sg, o[mt][dt], 0.0f);
        }

        for (int64_t b = b_begin; b < b_end; ++b) {
            const bool first = b < a.blocks1;
            const half* kp = first ? a.k1 : a.k2;
            const half* vp = first ? a.v1 : a.v2;
            const int64_t n = first ? a.n1 : a.n2;
            const int64_t kb = first ? b * kBc : (b - a.blocks1) * kBc;  // the block's first key in its part
            const int64_t jb = first ? kb : a.n1 + kb;                   // ... and among all keys
            const auto kg = global_ptr(kp);
            const auto vg = global_ptr(vp);
            const int64_t k0 = kb + g * kKeys;  // this sub-group's first key

            // S^T = K Q^T over keys [k0, k0 + 16) and rows [r0, r0 + 32)
            Acc st[kKt][kLt];
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                #pragma unroll
                for (int c = 0; c < kLt; ++c)
                    mx::joint_matrix_fill(sg, st[kt][c], 0.0f);
            }
            {
                TileA ka[2][kKt];
                TileQ qb[2][kLt];
                const auto load = [&](int kk, int buf) {
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        mxi::joint_matrix_load_checked(sg, ka[buf][kt], kg, kD, static_cast<size_t>(n), kD,
                                                       static_cast<size_t>(k0 + kt * kTm),
                                                       static_cast<size_t>(kk * kTk));
                    }
                    #pragma unroll
                    for (int c = 0; c < kLt; ++c) {
                        mx::joint_matrix_load(sg, qb[buf][c], local_ptr(qslm + (c * 16 + kk) * 256), 32);
                    }
                };
                load(0, 0);
                #pragma unroll
                for (int kk = 0; kk < kD / kTk; ++kk) {
                    if (kk + 1 < kD / kTk) load(kk + 1, (kk + 1) & 1);
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        #pragma unroll
                        for (int c = 0; c < kLt; ++c) {
                            mx::joint_matrix_mad(sg, st[kt][c], ka[kk & 1][kt], qb[kk & 1][c], st[kt][c]);
                        }
                    }
                }
            }
            // scores in log2 units with the key's bias; this sub-group's row maxima
            const int64_t key = k0 + lane;
            const float bias = key < n ? (a.bias != nullptr ? a.bias[jb + g * kKeys + lane] * kLog2e : 0.0f) : kNegInf;
            float mloc[kLt];
            #pragma unroll
            for (int c = 0; c < kLt; ++c)
                mloc[c] = kNegInf;
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                float bk[kTm];
                #pragma unroll
                for (int i = 0; i < kTm; ++i)
                    bk[i] = sycl::select_from_group(sg, bias, kt * kTm + i);
                #pragma unroll
                for (int c = 0; c < kLt; ++c) {
                    for_rows(sg, st[kt][c], [&](float& x, int i) {
                        x = x * a.qk2 + bk[i];
                        mloc[c] = sycl::fmax(mloc[c], x);
                    });
                }
            }
            #pragma unroll
            for (int c = 0; c < kLt; ++c)
                smax[g * kRows + c * 16 + lane] = mloc[c];
            sycl::group_barrier(it.get_group());
            float m_new[kLt];
            float alpha[kLt];
            bool rescale = false;
            #pragma unroll
            for (int c = 0; c < kLt; ++c) {
                float mb = smax[c * 16 + lane];
                #pragma unroll
                for (int s = 1; s < kSgs; ++s)
                    mb = sycl::fmax(mb, smax[s * kRows + c * 16 + lane]);
                m_new[c] = sycl::fmax(m_old[c], mb);
                alpha[c] = m_new[c] == kNegInf ? 1.0f : sycl::native::exp2(m_old[c] - m_new[c]);
                rescale = rescale || alpha[c] != 1.0f;
                m_old[c] = m_new[c];
                ls[c] *= alpha[c];
            }
// P = exp2(s - max) to local memory in f16
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                #pragma unroll
                for (int c = 0; c < kLt; ++c) {
                    sycl::vec<half, 8> pv;
                    const float mc = m_new[c];
                    for_rows(sg, st[kt][c], [&](float& x, int i) {
                        const float p = mc == kNegInf ? 0.0f : sycl::native::exp2(x - mc);
                        ls[c] += p;
                        pv[i] = static_cast<half>(p);
                    });
                    const int row = c * 16 + lane;
                    const int col = g * kKeys + kt * kTm;
                    *reinterpret_cast<sycl::vec<half, 8>*>(pbuf + ((row / kTm) * kPk + col / kTk) * 128 +
                                                           (row % kTm) * kTk + col % kTk) = pv;
                }
            }
            if (sycl::any_of_group(sg, rescale)) {
                #pragma unroll
                for (int mt = 0; mt < kMt; ++mt) {
                    float al[kTm];
                    #pragma unroll
                    for (int i = 0; i < kTm; ++i)
                        al[i] = sycl::select_from_group(sg, alpha[mt / 2], (mt % 2) * kTm + i);
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt)
                        for_rows(sg, o[mt][dt], [&](float& x, int i) { x *= al[i]; });
                }
            }
            sycl::group_barrier(it.get_group());
            // O [32 x 64 columns] += P [32 x 64 keys] V [64 keys x 64 columns]. V: plain loads inside the part,
            // bounds-checked ones past its end (checked VNNI loads gave wrong tiles on Xe2 in the flash kernel's
            // one-row-tile variants; plain ones are right on Xe2 and Xe3).
            {
                const bool interior = kb + kBc <= n;
                TileA pa[kMt];
                TileV vb[2][kDt];
                const auto load_v = [&](int kt, int buf) {
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int64_t row = kb + kt * kTk;
                        const int64_t col = g * kCols + dt * kTn;
                        if (interior) {
                            mx::joint_matrix_load(sg, vb[buf][dt], global_ptr(vp + row * kD + col), kD);
                        } else {
                            mxi::joint_matrix_load_checked(sg, vb[buf][dt], vg, kD, static_cast<size_t>(n), kD,
                                                           static_cast<size_t>(row), static_cast<size_t>(col));
                        }
                    }
                };
                load_v(0, 0);
                #pragma unroll
                for (int kt = 0; kt < kPk; ++kt) {
                    if (kt + 1 < kPk) load_v(kt + 1, (kt + 1) & 1);
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        mx::joint_matrix_load(sg, pa[mt], local_ptr(pbuf + (mt * kPk + kt) * 128), kTk);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        #pragma unroll
                        for (int dt = 0; dt < kDt; ++dt) {
                            mx::joint_matrix_mad(sg, o[mt][dt], pa[mt], vb[kt & 1][dt], o[mt][dt]);
                        }
                    }
                }
            }
        }
        // the rows' denominators: the four sub-groups' sums (the maxima buffer, once every sub-group has read it)
        sycl::group_barrier(it.get_group());
        #pragma unroll
        for (int c = 0; c < kLt; ++c)
            smax[g * kRows + c * 16 + lane] = ls[c];
        sycl::group_barrier(it.get_group());
        float l[kLt];
        #pragma unroll
        for (int c = 0; c < kLt; ++c) {
            l[c] = 0.0f;
            #pragma unroll
            for (int s = 0; s < kSgs; ++s)
                l[c] += smax[s * kRows + c * 16 + lane];
        }
        if (a.split == 1) {
            #pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                if (r0 + mt * kTm >= a.rows) break;
                float inv[kTm];
                #pragma unroll
                for (int i = 0; i < kTm; ++i) {
                    const float li = sycl::select_from_group(sg, l[mt / 2], (mt % 2) * kTm + i);
                    inv[i] = li > 0.0f ? 1.0f / li : 0.0f;
                }
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    OT* dst = a.out + (r0 + mt * kTm) * kD + g * kCols + dt * kTn;
                    if constexpr (std::is_same_v<OT, float>) {
                        for_rows(sg, o[mt][dt], [&](float& x, int i) { x *= inv[i]; });
                        mx::joint_matrix_store(sg, o[mt][dt], global_ptr(dst), kD, mx::layout::row_major);
                    } else {  // element i of lane l: row i, column l
                        for_rows(sg, o[mt][dt],
                                 [&](float& x, int i) { dst[i * kD + lane] = static_cast<OT>(x * inv[i]); });
                    }
                }
            }
            return;
        }
        float* dst = a.part + (sp * a.rows + r0) * kD + g * kCols;
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            if (r0 + mt * kTm >= a.rows) break;
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                mx::joint_matrix_store(sg, o[mt][dt], global_ptr(dst + mt * kTm * kD + dt * kTn), kD,
                                       mx::layout::row_major);
            }
        }
        if (g == 0) {
            #pragma unroll
            for (int c = 0; c < kLt; ++c) {
                const int64_t r = r0 + c * 16 + lane;
                if (r < a.rows) {
                    a.ml[(sp * a.rows + r) * 2] = m_old[c];
                    a.ml[(sp * a.rows + r) * 2 + 1] = l[c];
                }
            }
        }
    }
};

// out[r] = sum_s w_s part[s, r] / sum_s w_s l_s with w_s = exp2(m_s - max_s m_s); a row no key reaches is zero.
template <typename OT>
void mqa_combine(sycl::queue& q, const float* part, const float* ml, OT* out, int64_t rows, int64_t split) {
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * 64, 64), [=](sycl::nd_item<1> it) {
        const auto r = static_cast<int64_t>(it.get_group(0));
        const int d = static_cast<int>(it.get_local_id(0)) * 4;
        float mm = kNegInf;
        for (int64_t s = 0; s < split; ++s)
            mm = sycl::fmax(mm, ml[(s * rows + r) * 2]);
        sycl::float4 acc(0.0f);
        float den = 0.0f;
        for (int64_t s = 0; s < split; ++s) {
            const float ms = ml[(s * rows + r) * 2];
            if (ms == kNegInf) continue;
            const float w = sycl::native::exp2(ms - mm);
            den += w * ml[(s * rows + r) * 2 + 1];
            acc += w * *reinterpret_cast<const sycl::float4*>(part + (s * rows + r) * kD + d);
        }
        const sycl::float4 o = den > 0.0f ? acc / den : sycl::float4(0.0f);
        if constexpr (std::is_same_v<OT, float>) {
            *reinterpret_cast<sycl::float4*>(out + r * kD + d) = o;
        } else {
            *reinterpret_cast<sycl::vec<half, 4>*>(out + r * kD + d) = o.convert<half>();
        }
    });
}

}  // namespace

bool mqa_attention_shape_fits(const AttentionShape& s) {
    const bool plain = !s.causal && s.window == 0 && s.block == 0 && !s.anchored && s.softcap == 0.0f &&
                       s.rel == nullptr && s.sink == nullptr && s.reach == nullptr && s.groups == nullptr;
    // whole 8-row tiles of the T * Hq query rows (the accumulators are stored whole)
    return plain && s.kv_heads == 1 && s.head_dim == kD && s.kv_len > 0 && s.kv_len < (int64_t{1} << 24) &&
           (s.tokens * s.q_heads) % kTm == 0;
}

bool mqa_attention_fits(const AttentionShape& s, const void* q, const void* k, const void* v, const void* k2,
                        const void* v2) {
    const auto aligned = [](const void* p, uintptr_t to) { return reinterpret_cast<uintptr_t>(p) % to == 0; };
    return mqa_attention_shape_fits(s) && aligned(q, 32) && aligned(k, 64) && aligned(v, 64) &&
           (k2 == nullptr || (aligned(k2, 64) && aligned(v2, 64)));
}

int64_t mqa_attention_split(const AttentionShape& s, int64_t first_len, int64_t compute_units, int64_t local_bytes) {
    // One wave of work-groups (six to an Xe core of 128 KB of local memory): the blocks of keys of all row blocks
    // shared out evenly between them.
    const int64_t row_blocks = ceil_div(s.tokens * s.q_heads, MqaKernel<float>::kRows);
    const int64_t blocks = ceil_div(first_len, kBc) + ceil_div(s.kv_len - first_len, kBc);
    const int64_t per_core = std::clamp<int64_t>(local_bytes / (MqaKernel<float>::kSlmFloats * 4), 1, 8);
    const int64_t wave = std::max<int64_t>(1, compute_units / 8) * per_core;
    const int64_t per = std::max<int64_t>(1, (blocks * row_blocks + wave / 2) / wave);
    return per >= blocks ? 1 : ceil_div(blocks, per);
}

size_t mqa_attention_scratch_bytes(const AttentionShape& s, int64_t split) {
    return split > 1 ? static_cast<size_t>(split * s.tokens * s.q_heads * (kD + 2)) * sizeof(float) : 0;
}

template <typename OT>
void mqa_attention(sycl::queue& q, const half* qp, const half* k1, const half* v1, int64_t n1, const half* k2,
                   const half* v2, OT* out, const AttentionShape& s, int64_t split, float* scratch) {
    using K = MqaKernel<OT>;
    MqaArgs<OT> a{};
    const int64_t n2 = s.kv_len - n1;
    a.q = qp;
    a.k1 = k1;
    a.v1 = v1;
    a.n1 = n1;
    a.k2 = n2 > 0 ? k2 : k1;
    a.v2 = n2 > 0 ? v2 : v1;
    a.n2 = n2;
    a.bias = s.key_bias;
    a.out = out;
    a.rows = s.tokens * s.q_heads;
    a.blocks1 = ceil_div(n1, kBc);
    a.blocks = a.blocks1 + ceil_div(n2, kBc);
    a.split = std::clamp<int64_t>(split, 1, a.blocks);
    a.qk2 = s.scale * kLog2e;
    a.part = scratch;
    a.ml = scratch != nullptr ? scratch + a.split * a.rows * kD : nullptr;
    XS_CHECK(a.split == 1 || scratch != nullptr, "mqa_attention: a split needs scratch");
    const auto wgs = static_cast<size_t>(ceil_div(a.rows, K::kRows) * a.split);
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{a, sycl::local_accessor<float, 1>(sycl::range<1>(K::kSlmFloats), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kSgs * kSg, K::kSgs * kSg), kernel);
    });
    if (a.split > 1) mqa_combine(q, a.part, a.ml, out, a.rows, a.split);
}

template void mqa_attention<float>(sycl::queue&, const half*, const half*, const half*, int64_t, const half*,
                                   const half*, float*, const AttentionShape&, int64_t, float*);
template void mqa_attention<half>(sycl::queue&, const half*, const half*, const half*, int64_t, const half*,
                                  const half*, half*, const AttentionShape&, int64_t, float*);

}  // namespace xs::sycl_be

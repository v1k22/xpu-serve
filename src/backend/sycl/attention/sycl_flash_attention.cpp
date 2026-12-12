// Fused attention on the matrix engines (XMX through sycl_ext_oneapi_matrix): one pass over the keys with an online
// softmax; scores and probabilities stay in registers.
//
// A sub-group owns MT tiles of 8 consecutive tokens of one query head (MT * 8 rows) and a share of their keys
// (`split` > 1 divides the keys between work-groups; attention_combine merges the shares). Q is staged once through
// local memory, zero-padded to DP columns, and held in registers. Per block of BC keys: S = Q K^T with K tiles read
// straight from global memory by bounds-checked 2D block loads (rows past the cache and columns past the tensor read
// as zero), each tile feeding all MT row tiles; the softmax update on the accumulators (lane = column, element i =
// row i); P converted to A tiles; O = O * alpha + P V. Any head_dim up to 128 that is a multiple of 8 works: columns
// of a K or V tile past head_dim belong to the next head, Q's zero padding cancels them in S, and O's columns past
// head_dim are never written. Attention within blocks of tokens (AttentionShape::block) is the same pass over the
// keys of the tile's own block, every block in one launch. A relative bias (by how far back a key sits) is added to
// the scores within its extent; a sink starts a row's softmax as its maximum with a denominator of 1, in the first
// split alone (attention_combine merges it with the rest). At 256 the accumulators of 8 rows fill the registers and
// every tile would feed one DPAS: oneMKL's GEMMs match that, so those shapes take the GEMM path (one KV head:
// sycl_mqa_attention.cpp, whose sub-groups split the head's columns instead).

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_xmx.h"
#include "util/error.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace mxi = sycl::ext::intel::experimental::matrix;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;  // the matrix engines' sub-group size (Xe2 and later)
constexpr int kTm = 8;   // rows of an A or accumulator tile
constexpr int kTn = 16;  // columns of a B or accumulator tile
constexpr int kTk = 16;  // depth of a tile (f16)

using Acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, kTm, kTn>;
using TileA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, kTm, kTk, mx::layout::row_major>;
using TileKt = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::col_major>;
using TileV = mx::joint_matrix<sycl::sub_group, half, mx::use::b, kTk, kTn, mx::layout::row_major>;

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

// f(x, row) over an accumulator's elements; a lane holds one column, its element i is row i.
template <typename F>
inline void for_rows(sycl::sub_group sg, Acc& c, F&& f) {
    int i = 0;
    mxi::joint_matrix_apply(sg, c, [&](float& x, size_t, size_t) {
        f(x, i);
        ++i;
    });
}

// Padded head width, keys per block and 8-row tiles per sub-group, per head_dim; dp 0: not covered.
struct FlashConfig {
    int dp = 0;
    int bc = 0;
    int mt = 0;
};

FlashConfig flash_config(int64_t head_dim) {
    if (head_dim <= 64) return {64, 32, 2};
    if (head_dim <= 80) return {80, 32, 2};
    if (head_dim <= 128) return {128, 32, 1};
    return {};
}

struct FlashArgs {
    int64_t tiles_per_head = 0;  // ceil(T / (8 * MT))
    int64_t tiles = 0;           // per KV head: G * tiles_per_head
    int64_t row_blocks = 0;      // work-groups per KV head and split
    int64_t split = 1;
    int64_t group = 1;
    int64_t q_heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    int64_t tokens = 0;
    int64_t kv_len = 0;
    int64_t window = 0;
    int64_t block = 0;
    float scale = 1.0f;
    float softcap = 0.0f;
    bool causal = false;
    const float* key_bias = nullptr;
    const int32_t* groups = nullptr;
    const float* rel = nullptr;  // [T, Hq, rel_extent]
    int64_t rel_extent = 0;
    const float* sink = nullptr;  // [T, Hq]
    const int32_t* reach = nullptr;  // [T, 2], causal: (back, ahead) of each row
    int64_t key_begin = 0;  // k and v hold keys [key_begin, key_stop) (FlashKeys)
    int64_t key_stop = 0;
    bool partial = false;  // partial rows to `part`, not `out`
};

template <int DP, int BC, int MT, int SGS, typename QT, typename OT>
struct FlashKernel {
    static constexpr int kRows = MT * kTm;  // query rows per sub-group
    static constexpr int kWg = SGS * kSg;
    static constexpr int kQs = DP + 8;      // Q row stride in local memory (f16), off the bank period
    static constexpr int kDt = DP / kTn;    // tiles across the head
    static constexpr int kKt = BC / kTn;    // tiles across a key block
    // per sub-group: Q [kRows, kQs] f16 while loading, then the output [kRows, DP] f32
    static constexpr size_t kSgFloats = std::max<size_t>(kRows * kQs / 2, size_t{kRows} * DP);
    static constexpr size_t kSlmFloats = SGS * kSgFloats;
    static_assert(DP % kTn == 0 && BC % kTn == 0);

    const QT* qp;
    const half* kp;
    const half* vp;
    OT* out;
    float* part;
    FlashArgs a;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgi = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t sp = wg % a.split;
        const int64_t rb = (wg / a.split) % a.row_blocks;
        const int64_t hk = wg / (a.split * a.row_blocks);
        const int64_t tile = rb * SGS + sgi;
        if (tile >= a.tiles) return;
        const int64_t h = hk * a.group + tile / a.tiles_per_head;  // query head
        const int64_t t0 = (tile % a.tiles_per_head) * kRows;      // first token
        const int64_t d_n = a.head_dim;
        const int64_t q_stride = a.q_heads * d_n;  // q and out as [T, Hq * D] matrices
        const int64_t past = a.kv_len - a.tokens;
        float* sg_slm = slm.template get_multi_ptr<sycl::access::decorated::no>().get() + sgi * kSgFloats;

        TileA qa[MT][kDt];
        {
            half* q_s = reinterpret_cast<half*>(sg_slm);
            for (int i = lane; i < kRows * (DP / 8); i += kSg) {
                const int rr = i / (DP / 8);
                const int c = (i % (DP / 8)) * 8;
                sycl::vec<half, 8> val(half(0.0f));
                if (t0 + rr < a.tokens && c < d_n) {
                    const QT* src = qp + (t0 + rr) * q_stride + h * d_n + c;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) val[e] = static_cast<half>(src[e]);
                }
                *reinterpret_cast<sycl::vec<half, 8>*>(q_s + rr * kQs + c) = val;
            }
            sycl::group_barrier(sg);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int i = 0; i < kDt; ++i) {
                    mx::joint_matrix_load(sg, qa[mt][i], local_ptr(q_s + mt * kTm * kQs + i * kTk), kQs);
                }
            }
            sycl::group_barrier(sg);
        }

        // Row r is token t0 + r; the tile's span of visible keys; its split's share in whole blocks.
        const int64_t last = std::min<int64_t>(a.tokens - 1, t0 + kRows - 1);
        int64_t hi = a.causal && a.reach == nullptr ? past + last + 1 : a.kv_len;  // reaching: the step's keys
        int64_t lo = 0;
        if (a.window > 0) {
            lo = a.reach != nullptr ? 0 : std::max<int64_t>(0, past + t0 - a.window + 1);  // reaching: from the start
            if (!a.causal) hi = std::min<int64_t>(hi, past + last + a.window);
        }
        if (a.block > 0) {  // the tile's rows share a block (flash_attention_fits): its keys
            lo = t0 / a.block * a.block;
            hi = lo + a.block;
        }
        lo = std::max(lo, a.key_begin);
        hi = std::max(lo, std::min(hi, a.key_stop));
        const int key_end = static_cast<int>(std::min<int64_t>(a.block > 0 ? hi : a.kv_len, a.key_stop));
        const int pos0 = static_cast<int>(past + t0);
        const int rows_valid = static_cast<int>(last - t0 + 1);
        const int64_t blocks = ceil_div(hi - lo, BC);
        const int64_t per = ceil_div(blocks, a.split);
        const int64_t b_begin = sp * per;
        const int64_t b_end = std::min(blocks, b_begin + per);

        // Scores in log2 units (exp2 is the hardware's exponential): s2 = log2(e) * softcap(scale * q.k) + bias.
        // Row maxima and rescale factors are uniform across lanes: in m2[mt], lane i holds row mt * 8 + i's.
        constexpr float kLog2e = 1.4426950408889634f;
        float m2[MT];
        float ls[MT][kTm];  // this lane's share of each row's denominator
        Acc o[MT][kDt];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            m2[mt] = kNegInf;
            #pragma unroll
            for (int i = 0; i < kTm; ++i) ls[mt][i] = 0.0f;
            #pragma unroll
            for (int i = 0; i < kDt; ++i) mx::joint_matrix_fill(sg, o[mt][i], 0.0f);
            if (a.sink != nullptr && sp == 0) {  // exp2(sink - max) = 1 in the denominator, held by lane 0
                const int64_t t = t0 + mt * kTm + lane;
                if (lane < kTm && t < a.tokens) m2[mt] = a.sink[t * a.q_heads + h] * kLog2e;
                #pragma unroll
                for (int i = 0; i < kTm; ++i) ls[mt][i] = lane == 0 && t0 + mt * kTm + i < a.tokens ? 1.0f : 0.0f;
            }
        }

        const auto kg = global_ptr(kp);
        const auto vg = global_ptr(vp);
        const size_t width = static_cast<size_t>(a.kv_heads * d_n);  // K and V as [kv_len, Hkv * D] matrices
        const size_t height = static_cast<size_t>(a.key_stop - a.key_begin);  // rows of k and v
        const size_t col0 = static_cast<size_t>(hk * d_n);
        const float qk_scale = a.softcap > 0.0f ? a.scale / a.softcap : a.scale * kLog2e;
        const float cap2 = a.softcap * kLog2e;

        for (int64_t b = b_begin; b < b_end; ++b) {
            const int64_t kb = lo + b * BC;
            Acc sc[MT][kKt];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < kKt; ++nt) mx::joint_matrix_fill(sg, sc[mt][nt], 0.0f);
            }
            #pragma unroll
            for (int kk = 0; kk < kDt; ++kk) {
                #pragma unroll
                for (int nt = 0; nt < kKt; ++nt) {
                    TileKt kt;
                    mxi::joint_matrix_load_checked(sg, kt, kg, width, height, width,
                                                   static_cast<size_t>(kb - a.key_begin + nt * kTn), col0 + kk * kTk);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mx::joint_matrix_mad(sg, sc[mt][nt], qa[mt][kk], kt, sc[mt][nt]);
                }
            }

            TileA pa[MT][kKt];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r0 = mt * kTm;
                float mb[kTm];
                #pragma unroll
                for (int i = 0; i < kTm; ++i) mb[i] = kNegInf;
                #pragma unroll
                for (int nt = 0; nt < kKt; ++nt) {
                    const int j = static_cast<int>(kb) + nt * kTn + lane;
                    const bool key_ok = j < key_end;
                    const float bias = a.key_bias != nullptr && key_ok ? a.key_bias[j] * kLog2e : 0.0f;
                    for_rows(sg, sc[mt][nt], [&](float& x, int i) {
                        float y = x * qk_scale;
                        if (a.softcap > 0.0f) y = cap2 * (1.0f - 2.0f / (sycl::native::exp2(2.0f * kLog2e * y) + 1.0f));
                        const int pos = pos0 + r0 + i;
                        bool ok = key_ok && r0 + i < rows_valid;
                        const bool reaches = a.reach != nullptr && ok;
                        const int back = reaches ? a.reach[2 * (t0 + r0 + i)] : 0;
                        const int ahead = reaches ? a.reach[2 * (t0 + r0 + i) + 1] : 0;
                        ok = ok && (!a.causal || j <= pos + ahead) &&
                             (a.window <= 0 || ((j > pos - a.window || j >= pos - back) &&
                                                (a.causal || j < pos + a.window))) &&
                             (a.groups == nullptr || group_sees(a.groups, t0 + r0 + i, j));
                        float back_bias = 0.0f;  // the relative bias of a key pos - j back
                        if (ok && a.rel != nullptr && j <= pos && pos - j < a.rel_extent) {
                            back_bias = a.rel[((t0 + r0 + i) * a.q_heads + h) * a.rel_extent + (pos - j)] * kLog2e;
                        }
                        y = ok ? y + bias + back_bias : kNegInf;
                        x = y;
                        mb[i] = sycl::fmax(mb[i], y);
                    });
                }
                float m_blk = kNegInf;  // lane i: row r0 + i's block maximum
                #pragma unroll
                for (int i = 0; i < kTm; ++i) {
                    const float r = sycl::reduce_over_group(sg, mb[i], sycl::maximum<float>());
                    m_blk = lane == i ? r : m_blk;
                }
                const float m_new = sycl::fmax(m2[mt], m_blk);
                const float alpha = m_new == kNegInf ? 1.0f : sycl::native::exp2(m2[mt] - m_new);
                m2[mt] = m_new;
                if (sycl::any_of_group(sg, lane < kTm && alpha != 1.0f)) {
                    #pragma unroll
                    for (int i = 0; i < kTm; ++i) ls[mt][i] *= sycl::select_from_group(sg, alpha, i);
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        for_rows(sg, o[mt][dt], [&](float& x, int i) { x *= sycl::select_from_group(sg, alpha, i); });
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < kKt; ++nt) {
                    for_rows(sg, sc[mt][nt], [&](float& x, int i) {
                        const float mi = sycl::select_from_group(sg, m2[mt], i);
                        const float p = mi == kNegInf ? 0.0f : sycl::native::exp2(x - mi);
                        x = p;
                        ls[mt][i] += p;
                    });
                    mx::joint_matrix_copy(sg, sc[mt][nt], pa[mt][nt]);
                }
            }
            // V: plain loads inside the cache, bounds-checked ones for the last block only. Checked VNNI loads of
            // V gave wrong tiles on Xe2 (Arc B60) in the one-row-tile kernels; plain ones are right on Xe2 and Xe3.
            const bool interior = kb + BC <= a.key_stop;
            const int64_t vr = kb - a.key_begin;  // the block's first row of v
            #pragma unroll
            for (int kt = 0; kt < kKt; ++kt) {
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    TileV vt;
                    if (interior) {
                        const half* row = vp + (vr + kt * kTk) * width + col0 + dt * kTn;
                        mx::joint_matrix_load(sg, vt, global_ptr(row), width);
                    } else {
                        mxi::joint_matrix_load_checked(sg, vt, vg, width, height, width,
                                                       static_cast<size_t>(vr + kt * kTk), col0 + dt * kTn);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mx::joint_matrix_mad(sg, o[mt][dt], pa[mt][kt], vt, o[mt][dt]);
                }
            }
        }

        float l[MT];  // lane i: row mt * 8 + i's denominator
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            l[mt] = 0.0f;
            #pragma unroll
            for (int i = 0; i < kTm; ++i) {
                const float r = sycl::reduce_over_group(sg, ls[mt][i], sycl::plus<float>());
                l[mt] = lane == i ? r : l[mt];
            }
            if (!a.partial) {
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    for_rows(sg, o[mt][dt], [&](float& x, int i) {
                        const float li = sycl::select_from_group(sg, l[mt], i);
                        x = li > 0.0f ? x / li : 0.0f;
                    });
                }
            }
        }
        // Stage O through this sub-group's local memory, then write the valid rows.
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                mx::joint_matrix_store(sg, o[mt][dt], local_ptr(sg_slm + mt * kTm * DP + dt * kTn), DP,
                                       mx::layout::row_major);
            }
        }
        sycl::group_barrier(sg);
        for (int r = 0; r < kRows; ++r) {
            if (r >= rows_valid) break;
            const int64_t row_out = (t0 + r) * a.q_heads + h;
            const float* src = sg_slm + r * DP;
            if (!a.partial) {
                for (int64_t d = lane; d < d_n; d += kSg) out[row_out * d_n + d] = static_cast<OT>(src[d]);
            } else {
                float* dst = part + (row_out * a.split + sp) * (d_n + 2);
                for (int64_t d = lane; d < d_n; d += kSg) dst[d] = src[d];
                const float mi = sycl::select_from_group(sg, m2[r / kTm], r % kTm) / kLog2e;
                const float li = sycl::select_from_group(sg, l[r / kTm], r % kTm);
                if (lane == 0) {
                    dst[d_n] = mi;
                    dst[d_n + 1] = li;
                }
            }
        }
    }
};

template <int DP, int BC, int MT, int SGS, typename QT, typename OT>
void flash_t(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, float* part,
             const AttentionShape& s, int64_t split, const FlashKeys& keys) {
    using K = FlashKernel<DP, BC, MT, SGS, QT, OT>;
    FlashArgs a;
    a.group = s.q_heads / s.kv_heads;
    a.tiles_per_head = ceil_div(s.tokens, K::kRows);
    a.tiles = a.group * a.tiles_per_head;
    a.row_blocks = ceil_div(a.tiles, SGS);
    a.split = split;
    a.q_heads = s.q_heads;
    a.kv_heads = s.kv_heads;
    a.head_dim = s.head_dim;
    a.tokens = s.tokens;
    a.kv_len = s.kv_len;
    a.window = s.window;
    a.block = s.block;
    a.scale = s.scale;
    a.softcap = s.softcap;
    a.causal = s.causal;
    a.key_bias = s.key_bias;
    a.groups = s.groups;
    a.rel = s.rel;
    a.rel_extent = s.rel_extent;
    a.sink = s.sink;
    a.reach = s.reach;
    a.key_begin = keys.begin;
    a.key_stop = keys.end < 0 ? s.kv_len : keys.end;
    a.partial = split > 1 || keys.partial;
    const auto wgs = static_cast<size_t>(s.kv_heads * a.row_blocks * split);
    syclex::submit(q, [&](sycl::handler& h) {
        K kernel{qp, k, v, out, part, a, sycl::local_accessor<float, 1>(sycl::range<1>(K::kSlmFloats), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * K::kWg, K::kWg), kernel);
    });
}

// Fast SLM-tiled prefill kernel (128 query rows/WG across 8 sub-groups, transposed K^T + V staged in SLM,
// reverse causal block order, native Xe2 fdpas_8_8): 1.86-3.45x faster than FlashKernel on plain causal prefill.
inline short8_v u4_to_s8(const sycl::uint4& u) {
    const uint4_v w = {u.x(), u.y(), u.z(), u.w()};
    return __builtin_bit_cast(short8_v, w);
}

inline uint32_t half_bits(half x) {
    return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(x));
}

template <typename T>
inline void load8_to_h16_words(const T* row, bool ok, int d0, int D, bool vec8_aligned, uint32_t (&o)[4]) {
    o[0] = 0u;
    o[1] = 0u;
    o[2] = 0u;
    o[3] = 0u;
    if (!ok) return;
    if constexpr (std::is_same_v<T, half>) {
        if (vec8_aligned) {
            if (d0 < D) {
                const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(row + d0);
                o[0] = v.x();
                o[1] = v.y();
                o[2] = v.z();
                o[3] = v.w();
            }
            return;
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int da = d0 + 2 * m;
        const uint32_t lo = (da < D) ? half_bits(static_cast<half>(row[da])) : 0u;
        const uint32_t hi = (da + 1 < D) ? half_bits(static_cast<half>(row[da + 1])) : 0u;
        o[m] = lo | (hi << 16);
    }
}

template <int DP, typename QT, typename OT>
struct FlashPrefillKernel {
    static constexpr int kSgs = 8;
    static constexpr int kBq = kSgs * kSg;         // 128 query rows per WG
    static constexpr int kWgThreads = kSgs * kSg;  // 128
    static constexpr int kBs = 32;                 // keys staged in SLM per tile
    static constexpr int kChunks = DP / 8;
    static constexpr int kDt = DP / 16;
    static constexpr int kE = DP / 8;
    static constexpr int kLdk4 = kBs / 8 + 1;  // padded uint4 stride per K^T row
    static constexpr int kLdkW = kLdk4 * 4;
    static constexpr int kLdv4 = kChunks + 1;  // padded uint4 stride per V row
    static constexpr int kKTot = (kBs / 2) * kChunks;
    static constexpr int kKIters = (kKTot + kWgThreads - 1) / kWgThreads;
    static constexpr int kVTot = kBs * kChunks;
    static constexpr int kVIters = (kVTot + kWgThreads - 1) / kWgThreads;

    const QT* __restrict__ Q;
    const half* __restrict__ K;
    const half* __restrict__ V;
    OT* __restrict__ Out;
    int T, N, Hq, Hkv, D;
    float scale;
    bool causal;
    bool q_vec8;
    bool kv_vec8;
    bool out_vec4;
    sycl::local_accessor<sycl::uint4, 1> sKT;
    sycl::local_accessor<sycl::uint4, 1> sV;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sgid * kSg + lane;

        const int nq = (T + kBq - 1) / kBq;
        const int g0 = static_cast<int>(it.get_group(0));
        const int q_blk = causal ? (nq - 1 - g0) : g0;
        const int h = static_cast<int>(it.get_group(1));
        const int kh = h / (Hq / Hkv);
        const int past = N - T;

        const int wg_t0 = q_blk * kBq;
        const int sg_t0 = wg_t0 + sgid * kSg;
        const int t = sg_t0 + lane;
        const bool active = sg_t0 < T;

        int8_v qb[kDt];
        {
            const QT* qrow = Q + (static_cast<size_t>(t) * Hq + h) * D;
            const bool ok = active && (t < T);
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                uint32_t a[4], b[4];
                load8_to_h16_words(qrow, ok, dt * 16, D, q_vec8, a);
                load8_to_h16_words(qrow, ok, dt * 16 + 8, D, q_vec8, b);
                int8_v v;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] = static_cast<int>(a[j]);
                    v[4 + j] = static_cast<int>(b[j]);
                }
                qb[dt] = v;
            }
        }

        const float8_v zero8 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float8_v acc[kE];
        #pragma unroll
        for (int e = 0; e < kE; ++e) acc[e] = zero8;

        constexpr float kNegInf = -1e30f;
        constexpr float kLog2e = 1.4426950408889634f;
        constexpr float kThr = 8.0f;
        const float sl = scale * kLog2e;

        float m = kNegInf;
        float l = 0.0f;

        const int wg_last_t = sycl::min(wg_t0 + kBq - 1, T - 1);
        const int wg_k_end = causal ? (past + wg_last_t + 1) : N;
        const int sg_k_end = causal ? (past + sycl::min(sg_t0 + kSg - 1, T - 1) + 1) : N;
        uint32_t* sKTw = reinterpret_cast<uint32_t*>(&sKT[0]);

        for (int kb = 0; kb < wg_k_end; kb += kBs) {
            uint32_t ka[kKIters][4], kc[kKIters][4];
            uint32_t va[kVIters][4];
            #pragma unroll
            for (int i = 0; i < kKIters; ++i) {
                const int idx = tid + i * kWgThreads;
                #pragma unroll
                for (int q2 = 0; q2 < 4; ++q2) {
                    ka[i][q2] = 0u;
                    kc[i][q2] = 0u;
                }
                if (idx < kKTot) {
                    const int kp = idx & 15;
                    const int c = idx >> 4;
                    const int gk0 = kb + 2 * kp;
                    const int gk1 = gk0 + 1;
                    load8_to_h16_words(K + (static_cast<size_t>(gk0) * Hkv + kh) * D, gk0 < N, c * 8, D, kv_vec8,
                                       ka[i]);
                    load8_to_h16_words(K + (static_cast<size_t>(gk1) * Hkv + kh) * D, gk1 < N, c * 8, D, kv_vec8,
                                       kc[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < kVIters; ++i) {
                const int idx = tid + i * kWgThreads;
                #pragma unroll
                for (int q2 = 0; q2 < 4; ++q2) va[i][q2] = 0u;
                if (idx < kVTot) {
                    const int c = idx % kChunks;
                    const int key = idx / kChunks;
                    const int gk = kb + key;
                    load8_to_h16_words(V + (static_cast<size_t>(gk) * Hkv + kh) * D, gk < N, c * 8, D, kv_vec8, va[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < kKIters; ++i) {
                const int idx = tid + i * kWgThreads;
                if (idx < kKTot) {
                    const int kp = idx & 15;
                    const int c = idx >> 4;
                    uint32_t* dst = sKTw + (c * 8) * kLdkW + kp;
                    #pragma unroll
                    for (int mm = 0; mm < 4; ++mm) {
                        dst[(2 * mm) * kLdkW] = (ka[i][mm] & 0xffffu) | (kc[i][mm] << 16);
                        dst[(2 * mm + 1) * kLdkW] = (ka[i][mm] >> 16) | (kc[i][mm] & 0xffff0000u);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < kVIters; ++i) {
                const int idx = tid + i * kWgThreads;
                if (idx < kVTot) {
                    const int c = idx % kChunks;
                    const int key = idx / kChunks;
                    sV[key * kLdv4 + c] = sycl::uint4(va[i][0], va[i][1], va[i][2], va[i][3]);
                }
            }
            sycl::group_barrier(it.get_group());

            if (active) {
                #pragma unroll 1
                for (int j = 0; j < kBs / 16; ++j) {
                    const int kbs = kb + 16 * j;
                    if (kbs >= sg_k_end) break;

                    float8_v s0 = zero8, s1 = zero8;
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        const int row = (dt * 16 + lane) * kLdk4 + 2 * j;
                        const sycl::uint4 u0 = sKT[row];
                        const sycl::uint4 u1 = sKT[row + 1];
                        s0 = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(s0, u4_to_s8(u0), qb[dt]);
                        s1 = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(s1, u4_to_s8(u1), qb[dt]);
                    }

                    float v[16];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = s0[i] * sl;
                        v[8 + i] = s1[i] * sl;
                    }

                    const bool need_mask = (kbs + 16 > N) || (causal && (kbs + 15 > past + sg_t0));
                    if (need_mask) {
                        int lim = N - 1;
                        if (causal) lim = sycl::min(lim, past + t);
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if (kbs + i > lim) v[i] = kNegInf;
                        }
                    }

                    float bm = v[0];
                    #pragma unroll
                    for (int i = 1; i < 16; ++i) bm = sycl::fmax(bm, v[i]);

                    const bool upd = bm > (m + kThr);
                    if (sycl::any_of_group(sg, upd)) {
                        const float mn = upd ? bm : m;
                        const float alpha = upd ? sycl::native::exp2(m - mn) : 1.0f;
                        m = mn;
                        l *= alpha;
                        #pragma unroll
                        for (int e = 0; e < kE; ++e) acc[e] = acc[e] * alpha;
                    }

                    float ps = 0.0f;
                    uint32_t hb[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float p = (v[i] <= -1e29f) ? 0.0f : sycl::native::exp2(v[i] - m);
                        ps += p;
                        hb[i] = half_bits(static_cast<half>(p));
                    }
                    l += ps;

                    int8_v pb;
                    #pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        pb[jj] = static_cast<int>(hb[2 * jj] | (hb[2 * jj + 1] << 16));
                    }

                    #pragma unroll
                    for (int e = 0; e < kE; ++e) {
                        const sycl::uint4 u = sV[(16 * j + lane) * kLdv4 + e];
                        acc[e] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[e], u4_to_s8(u), pb);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        if (!active || t >= T) return;

        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        OT* orow = Out + (static_cast<size_t>(t) * Hq + h) * D;
        #pragma unroll
        for (int e = 0; e < kE; ++e) {
            const int d0 = e * 8;
            if (d0 >= D) continue;
            const float8_v o = acc[e] * inv;
            if constexpr (std::is_same_v<OT, float>) {
                if (out_vec4) {
                    *reinterpret_cast<sycl::float4*>(orow + d0) = sycl::float4(o[0], o[1], o[2], o[3]);
                    *reinterpret_cast<sycl::float4*>(orow + d0 + 4) = sycl::float4(o[4], o[5], o[6], o[7]);
                    continue;
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (d0 + i < D) orow[d0 + i] = static_cast<OT>(o[i]);
            }
        }
    }
};

bool flash_prefill_fast_fits(const AttentionShape& s, int64_t split, const FlashKeys& keys) {
    if (split != 1 || keys.partial || keys.begin != 0) return false;
    if (keys.end >= 0 && keys.end != s.kv_len) return false;
    if (s.tokens < 64 || s.kv_len <= 0 || s.head_dim <= 0 || s.head_dim > 128) return false;
    return s.window <= 0 && s.block <= 0 && s.softcap == 0.0f && s.key_bias == nullptr && s.groups == nullptr &&
           s.rel == nullptr && s.sink == nullptr && s.reach == nullptr && !s.anchored;
}

template <int DP, typename QT, typename OT>
void flash_prefill_fast_t(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out,
                          const AttentionShape& s) {
    using K = FlashPrefillKernel<DP, QT, OT>;
    const int T = static_cast<int>(s.tokens);
    const int N = static_cast<int>(s.kv_len);
    const int Hq = static_cast<int>(s.q_heads);
    const int Hkv = static_cast<int>(s.kv_heads);
    const int D = static_cast<int>(s.head_dim);
    const int q_blocks = (T + K::kBq - 1) / K::kBq;
    const bool d_mult8 = (D & 7) == 0;
    const bool q_vec8 = std::is_same_v<QT, half> && d_mult8 && (reinterpret_cast<uintptr_t>(qp) % 16 == 0);
    const bool kv_vec8 = d_mult8 && (reinterpret_cast<uintptr_t>(k) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(v) % 16 == 0);
    const bool out_vec4 = std::is_same_v<OT, float> && d_mult8 && (reinterpret_cast<uintptr_t>(out) % 16 == 0);
    const sycl::nd_range<2> ndr(
        sycl::range<2>(static_cast<size_t>(q_blocks) * K::kWgThreads, static_cast<size_t>(Hq)),
        sycl::range<2>(K::kWgThreads, 1));
    syclex::submit(q, [&](sycl::handler& hd) {
        sycl::local_accessor<sycl::uint4, 1> sKT(sycl::range<1>(static_cast<size_t>(DP) * K::kLdk4), hd);
        sycl::local_accessor<sycl::uint4, 1> sV(sycl::range<1>(static_cast<size_t>(K::kBs) * K::kLdv4), hd);
        syclex::nd_launch(hd, ndr,
                          K{qp, k, v, out, T, N, Hq, Hkv, D, s.scale, s.causal, q_vec8, kv_vec8, out_vec4, sKT, sV});
    });
}

}  // namespace

bool xmx_device(const sycl::device& d) {
    using mx::matrix_type;
    try {
        for (const auto& c : d.get_info<syclex::info::device::matrix_combinations>()) {
            if (c.atype == matrix_type::fp16 && c.btype == matrix_type::fp16 && c.ctype == matrix_type::fp32 &&
                c.dtype == matrix_type::fp32 && c.nsize == kTn && c.ksize == kTk &&
                (c.msize == kTm || c.max_msize >= kTm)) {
                return true;
            }
        }
    } catch (const sycl::exception&) {
    }
    return false;
}

bool flash_attention_shape_fits(const AttentionShape& s) {
    const FlashConfig c = flash_config(s.head_dim);
    if (c.dp == 0 || s.head_dim % 8 != 0) return false;
    if (s.anchored) return false;  // a window from the step's start: the GEMM path's softmax
    if (s.block % (int64_t{kTm} * c.mt) != 0) return false;  // a sub-group's rows in one block
    // 2D block loads: rows of at least 64 bytes, extents below 2^24
    const int64_t row_bytes = s.kv_heads * s.head_dim * 2;
    return row_bytes >= 64 && row_bytes < (int64_t{1} << 24) && s.kv_len < (int64_t{1} << 24) &&
           s.q_heads * s.head_dim * 2 < (int64_t{1} << 24) && s.tokens < (int64_t{1} << 24);
}

bool flash_attention_fits(const AttentionShape& s, const void* k, const void* v) {
    // 2D block loads: 64-byte aligned bases
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    return flash_attention_shape_fits(s) && aligned(k) && aligned(v);
}

int64_t flash_attention_split(const AttentionShape& s, int64_t compute_units) {
    const FlashConfig c = flash_config(s.head_dim);
    const int64_t tiles = s.q_heads * ceil_div(s.tokens, int64_t{kTm} * c.mt);
    const int64_t blocks = ceil_div(attention_visible_keys(s), c.bc);
    // about 2.5 sub-groups per execution unit in flight (4 threads each in the large register file)
    const int64_t want = compute_units * 5 / 2 / std::max<int64_t>(tiles, 1);
    return std::clamp<int64_t>(std::min(want, blocks / 2), 1, 64);
}

template <typename QT, typename OT>
void flash_attention(sycl::queue& q, const QT* qp, const half* k, const half* v, OT* out, const AttentionShape& s,
                     int64_t split, float* part, const FlashKeys& keys) {
    if (flash_prefill_fast_fits(s, split, keys)) {
        if (s.head_dim <= 64) return flash_prefill_fast_t<64, QT, OT>(q, qp, k, v, out, s);
        if (s.head_dim <= 96) return flash_prefill_fast_t<96, QT, OT>(q, qp, k, v, out, s);
        return flash_prefill_fast_t<128, QT, OT>(q, qp, k, v, out, s);
    }
    switch (flash_config(s.head_dim).dp) {  // the configurations of flash_config
        case 64: return flash_t<64, 32, 2, 4, QT, OT>(q, qp, k, v, out, part, s, split, keys);
        case 80: return flash_t<80, 32, 2, 4, QT, OT>(q, qp, k, v, out, part, s, split, keys);
        case 128: return flash_t<128, 32, 1, 4, QT, OT>(q, qp, k, v, out, part, s, split, keys);
        default: fail("flash_attention: head_dim ", s.head_dim, " is not covered (flash_attention_fits)");
    }
}

template void flash_attention<float, float>(sycl::queue&, const float*, const half*, const half*, float*,
                                            const AttentionShape&, int64_t, float*, const FlashKeys&);
template void flash_attention<half, float>(sycl::queue&, const half*, const half*, const half*, float*,
                                           const AttentionShape&, int64_t, float*, const FlashKeys&);
template void flash_attention<half, half>(sycl::queue&, const half*, const half*, const half*, half*,
                                          const AttentionShape&, int64_t, float*, const FlashKeys&);

}  // namespace xs::sycl_be

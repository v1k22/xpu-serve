// The per-row attention kernel (attention_rows): few queries over a float or quantized cache (sycl_kv_rows.h), a
// work-group for the rows that share a KV head, the keys split between work-groups over a long cache; and the merge
// of the splits' partial rows (attention_combine, attention_merge).

#include "backend/sycl/attention/sycl_attention.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "backend/sycl/attention/sycl_kv_rows.h"
#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

static_assert(kSubGroup == kRowLanes);

// attention_rows' kernel. K and V: the readers of the cache's keys and values (sycl_kv_rows.h), DPL values of a row
// per lane. A work-group serves G rows that share a KV head, `heads` query heads of each of G / heads tokens (row g:
// token t0 + g / heads, head h0 + g % heads), over its share of the keys any of them sees: each sub-group takes every
// kSubGroups-th key, reads the key and the value once, and keeps an online softmax per row. The sub-groups' partial
// sums meet in local memory.
template <typename K, typename V, int DPL, int G>
struct AttentionRowsKernel {
    static constexpr int64_t D = static_cast<int64_t>(DPL) * kSubGroup;
    static constexpr int kSlot = static_cast<int>(D) + 2;  // a (sub-group, row)'s D sums, its max and denominator
    // As many sub-groups as keep their slots within a work-group's local memory.
    static constexpr int kSubGroups = 16 * G * kSlot * static_cast<int>(sizeof(float)) <= (64 << 10) ? 16 : 8;
    static constexpr int kWg = kSubGroups * kSubGroup;
    // The queries and sums of several rows beside a row's values: past the default register file.
    static constexpr bool kLargeRegisterFile = G * DPL > 32;

    const float* qp;
    K k;
    V v;
    float* out;
    float* part;
    sycl::local_accessor<float, 1> slm;  // [sub-group][row][kSlot]
    int64_t hq_n, hkv_n, n, tokens, window, split, heads;
    float scale, softcap;
    bool causal;
    const float* key_bias;
    const int32_t* groups;
    const float* rel;
    int64_t rel_extent;
    const float* sink;
    bool anchored;
    const int32_t* reach;
    const AttentionSegment* segs;  // not null: segments of a step over several sequences (attention_rows_segments)
    int64_t seg_units;             // a segment's units (attention_rows_units of the launch's shape)

    auto get(syclex::properties_tag) const {
        if constexpr (kLargeRegisterFile) {
            return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<256>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSubGroup>};
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr float kMasked = -std::numeric_limits<float>::infinity();
        int64_t wg = static_cast<int64_t>(it.get_group(0));
        // The queries, keys and outputs this work-group reads: the launch's, or its segment's (`segs`: a group of
        // seg_units * split work-groups a segment).
        K kr = k;
        V vr = v;
        const float* q_rows = qp;
        float* out_rows = out;
        float* part_rows = part;
        const float* rel_rows = rel;
        const float* sink_rows = sink;
        int64_t keys = n, toks = tokens;
        if (segs != nullptr) {
            const AttentionSegment seg = segs[wg / (seg_units * split)];
            wg %= seg_units * split;
            kr = k.rebased(seg.k, seg.k_scales);
            vr = v.rebased(seg.v, seg.v_scales);
            const int64_t row0 = seg.first * hq_n;
            q_rows += row0 * D;
            out_rows += row0 * D;
            if (part != nullptr) part_rows += row0 * split * kSlot;
            if (rel != nullptr) rel_rows += row0 * rel_extent;
            if (sink != nullptr) sink_rows += row0;
            keys = seg.kv_len;
            toks = seg.tokens;
        }
        const int64_t unit = wg / split;  // G / heads tokens' chunk of `heads` heads
        const int64_t sp = wg % split;
        const int64_t chunks = hq_n / heads;
        const int64_t t0 = unit / chunks * (G / heads);
        const int64_t h0 = (unit % chunks) * heads;
        const int64_t kh = h0 / (hq_n / hkv_n);
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        // Each row's token, the keys it sees [first, last] (none past the step's tokens), and its row of the output.
        int64_t tk[G], pos[G], first[G], last[G], head_row[G];
        int64_t lo_all = keys, hi_all = -1;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            tk[g] = t0 + g / heads;
            pos[g] = keys - toks + tk[g];
            head_row[g] = tk[g] * hq_n + h0 + g % heads;
            const bool reaches = reach != nullptr && tk[g] < toks;
            first[g] = anchored ? std::max<int64_t>(0, keys - toks - window)
                                : window > 0 ? std::max<int64_t>(0, pos[g] - window + 1) : 0;
            if (reaches) first[g] = std::max<int64_t>(0, std::min<int64_t>(first[g], pos[g] - reach[2 * tk[g]]));
            // Causal: the row's own position and its reach ahead (which no window bounds); else the keys or the window.
            last[g] = anchored  ? keys - 1
                      : causal  ? pos[g] + (reaches ? reach[2 * tk[g] + 1] : 0)
                      : window > 0 ? std::min<int64_t>(keys - 1, pos[g] + window - 1)
                                   : keys - 1;
            if (tk[g] >= toks) last[g] = -1;
            if (last[g] >= first[g]) {
                lo_all = std::min(lo_all, first[g]);
                hi_all = std::max(hi_all, last[g]);
            }
        }
        // This work-group's share of the keys [lo_all, hi_all].
        const int64_t share = hi_all >= lo_all ? (hi_all - lo_all + split) / split : 0;
        const int64_t lo = lo_all + sp * share;
        const int64_t hi = std::min<int64_t>(hi_all, lo + share - 1);

        // Loops over the rows are unrolled by request: left rolled, a row's arrays would leave the registers.
        float qv[G][DPL];
        float o[G][DPL];
        float m[G];
        float l[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float* qr = q_rows + std::min(head_row[g], toks * hq_n - 1) * D;
            for (int e = 0; e < DPL; ++e) {
                qv[g][e] = qr[K::dim(lane, e)];
                o[g][e] = 0.0f;
            }
            K::to_cache(sg, lane, qv[g]);
            m[g] = kMasked;
            l[g] = 0.0f;
        }
        for (int64_t j = lo + sgid; j <= hi; j += kSubGroups) {
            // Whether a key is masked is the same for every lane and row.
            if (key_bias != nullptr && key_bias[j] == kMasked) continue;
            const int64_t row = j * hkv_n + kh;
            float x[DPL];
            const float k_factor = kr.load(row, lane, x) * scale;
            float p[G];
            float corr[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float dot = 0.0f;
                for (int e = 0; e < DPL; ++e)
                    dot += qv[g][e] * x[e];
                float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * k_factor;
                const bool sees = j >= first[g] && j <= last[g] && (groups == nullptr || group_sees(groups, tk[g], j));
                if (!sees) {
                    p[g] = 0.0f;
                    corr[g] = 1.0f;
                    continue;
                }
                if (softcap > 0.0f) sc = softcap * sycl::tanh(sc / softcap);
                if (key_bias != nullptr) sc += key_bias[j];
                if (rel_rows != nullptr && pos[g] - j < rel_extent) {
                    sc += rel_rows[head_row[g] * rel_extent + (pos[g] - j)];
                }
                const float m_new = sycl::fmax(m[g], sc);
                corr[g] = sycl::exp(m[g] - m_new);
                p[g] = sycl::exp(sc - m_new);
                l[g] = l[g] * corr[g] + p[g];
                m[g] = m_new;
            }
            const float v_factor = vr.load(row, lane, x);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float pv = p[g] * v_factor;
                for (int e = 0; e < DPL; ++e)
                    o[g][e] = o[g][e] * corr[g] + pv * x[e];
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            V::from_cache(sg, lane, o[g]);
            const int64_t base = static_cast<int64_t>(sgid * G + g) * kSlot;
            for (int e = 0; e < DPL; ++e)
                slm[base + V::dim(lane, e)] = o[g][e];
            if (lane == 0) {
                slm[base + D] = m[g];
                slm[base + D + 1] = l[g];
            }
        }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (tk[g] >= toks) continue;
            float m_all = kMasked;
            for (int sgi = 0; sgi < kSubGroups; ++sgi)
                m_all = sycl::fmax(m_all, slm[(sgi * G + g) * kSlot + D]);
            // The sink is a logit without a value: it only adds to the denominator, in the first split's share.
            float sunk = 0.0f;
            if (sink_rows != nullptr && sp == 0) {
                m_all = sycl::fmax(m_all, sink_rows[head_row[g]]);
                sunk = sycl::exp(sink_rows[head_row[g]] - m_all);
            }
            for (int64_t d = static_cast<int64_t>(it.get_local_linear_id()); d < D; d += kWg) {
                float acc = 0.0f;
                float denom = sunk;
                for (int sgi = 0; sgi < kSubGroups; ++sgi) {
                    const int64_t base = static_cast<int64_t>(sgi * G + g) * kSlot;
                    const float ms = slm[base + D];
                    if (ms == kMasked) continue;
                    const float w = sycl::exp(ms - m_all);
                    denom += slm[base + D + 1] * w;
                    acc += slm[base + d] * w;
                }
                if (part_rows == nullptr) {
                    out_rows[head_row[g] * D + d] = acc / denom;
                } else {  // unnormalized, relative to m_all; attention_combine merges the splits
                    float* pr = part_rows + (head_row[g] * split + sp) * kSlot;
                    pr[d] = acc;
                    if (d == 0) {
                        pr[D] = m_all;
                        pr[D + 1] = denom;
                    }
                }
            }
        }
    }
};

// The most row values a lane keeps for the rows of one work-group (their queries, and as many sums).
constexpr int kRowsSharedValues = 64;
// The rows a work-group may serve (RowsLayout::rows): a kernel each, within kRowsSharedValues.
constexpr int kRowsCounts[] = {8, 6, 4, 3, 2, 1};

template <typename K, typename V, int DPL, int G>
void attention_rows_launch(sycl::queue& q, const float* qp, const K& k, const V& v, float* out, const AttentionShape& s,
                           int64_t split, float* part, const RowsLayout& layout, const AttentionSegment* segs,
                           int64_t count) {
    using Kernel = AttentionRowsKernel<K, V, DPL, G>;
    const int64_t units = attention_rows_units(s, layout);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(Kernel::kSubGroups * G * Kernel::kSlot), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(count * units * split * Kernel::kWg), Kernel::kWg),
                          Kernel{qp, k, v, out, part, slm, s.q_heads, s.kv_heads, s.kv_len, s.tokens, s.window, split,
                                 layout.heads, s.scale, s.softcap, s.causal, s.key_bias, s.groups, s.rel, s.rel_extent,
                                 s.sink, s.anchored, s.reach, segs, units});
    });
}

// The kernel for this shape's head_dim and attention_rows_layout: K and V are templates over DPL.
template <template <int> class K, template <int> class V, typename MakeK, typename MakeV>
void attention_rows_dispatch(sycl::queue& q, const float* qp, float* out, const AttentionShape& s, int64_t split,
                             float* part, MakeK make_k, MakeV make_v, const AttentionSegment* segs, int64_t count) {
    const RowsLayout layout = attention_rows_layout(s);
    const auto run = [&]<int DPL>() {
        const K<DPL> k = make_k.template operator()<DPL>();
        const V<DPL> v = make_v.template operator()<DPL>();
        const auto with = [&]<int G>() {
            if constexpr (G * DPL <= kRowsSharedValues) {
                if (layout.rows == G) {
                    attention_rows_launch<K<DPL>, V<DPL>, DPL, G>(q, qp, k, v, out, s, split, part, layout, segs,
                                                                  count);
                    return true;
                }
            }
            return false;
        };
        const bool launched = with.template operator()<8>() || with.template operator()<6>() ||
                              with.template operator()<4>() || with.template operator()<3>() ||
                              with.template operator()<2>() || with.template operator()<1>();
        XS_CHECK(launched, "sycl attention_rows: no kernel for ", layout.rows, " rows of ", s.head_dim, " values");
    };
    switch (s.head_dim / kSubGroup) {
        case 1: return run.template operator()<1>();
        case 2: return run.template operator()<2>();
        case 4: return run.template operator()<4>();
        case 8: return run.template operator()<8>();
        case 12: return run.template operator()<12>();
        case 16: return run.template operator()<16>();
        case 32: return run.template operator()<32>();
        default: fail("sycl attention_rows: head_dim ", s.head_dim, " has no per-row kernel");
    }
}

template <typename T>
struct FloatRowsOf {
    template <int DPL>
    using Rows = FloatRows<T, DPL>;
};
template <int Bits>
struct TurboRowsOf {
    template <int DPL>
    using Rows = TurboRows<Bits, DPL>;
};

// Fast GQA decode/verify attention kernel for plain FP16 or per-row I8 KV caches (no window/softcap/bias/segments):
// batches KB keys per sub-group step with coalesced vector loads, transposed butterfly XOR reduction across all
// G * KB dot products simultaneously, cache-adjacent WG ordering, and rounded SLM merge (2.18-4.46x faster on B60).
template <bool KV_I8, int DPL, int G, int kSgs = 8>
struct DecodeRowsFastKernel {
    static constexpr int D = DPL * kSubGroup;
    static constexpr int kSlot = D + 2;
    static constexpr int kWg = kSgs * kSubGroup;
    static constexpr int GR = (G >= 8) ? 4 : G;
    static constexpr int KB = (G >= 4) ? 2 : 4;
    static constexpr int LOGKB = (KB == 2) ? 1 : 2;
    static constexpr int P = G * KB;
    static constexpr int LOGP = (P == 2) ? 1 : (P == 4) ? 2 : (P == 8) ? 3 : 4;
    static constexpr int SH = 4 - LOGP;
    static constexpr int W = (DPL % 8 == 0) ? 8 : ((DPL % 4 == 0) ? 4 : ((DPL % 2 == 0) ? 2 : 1));

    const float* __restrict__ q_in;
    const half* __restrict__ k_fp16;
    const half* __restrict__ v_fp16;
    const int8_t* __restrict__ k_i8;
    const int8_t* __restrict__ v_i8;
    const float* __restrict__ k_scales;
    const float* __restrict__ v_scales;
    float* __restrict__ out;
    float* __restrict__ part;
    sycl::local_accessor<float, 1> slm;
    int T, Hq, Hkv, N, split, heads_per_wg;
    float scale;
    bool causal;

    auto get(syclex::properties_tag) const {
        if constexpr (G * DPL >= 24) {
            return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<256>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSubGroup>};
        }
    }

    static inline int dim_idx(int lane, int e) {
        return (e / W) * (W * kSubGroup) + lane * W + (e % W);
    }

    static inline void load_row(const half* fp, const int8_t* i8p, size_t row, int lane, float (&x)[DPL]) {
        if constexpr (!KV_I8) {
            const half* r = fp + row * D;
            using HV = sycl::vec<half, W>;
            #pragma unroll
            for (int b = 0; b < DPL / W; ++b) {
                const HV hv = *reinterpret_cast<const HV*>(r + b * (W * kSubGroup) + lane * W);
                #pragma unroll
                for (int i = 0; i < W; ++i) x[b * W + i] = static_cast<float>(hv[i]);
            }
        } else {
            const int8_t* r = i8p + row * D;
            using IV = sycl::vec<int8_t, W>;
            #pragma unroll
            for (int b = 0; b < DPL / W; ++b) {
                const IV iv = *reinterpret_cast<const IV*>(r + b * (W * kSubGroup) + lane * W);
                #pragma unroll
                for (int i = 0; i < W; ++i) x[b * W + i] = static_cast<float>(iv[i]);
            }
        }
    }

    static inline float transpose_reduce(sycl::sub_group sg, int lane, float (&v)[P]) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int mask = 8 >> st;
            if (st < LOGP) {
                const int half_p = P >> (st + 1);
                const bool hb = (lane & mask) != 0;
                #pragma unroll
                for (int i = 0; i < half_p; ++i) {
                    const float a = v[i];
                    const float b = v[i + half_p];
                    const float send = hb ? a : b;
                    const float keep = hb ? b : a;
                    v[i] = keep + sycl::permute_group_by_xor(sg, send, static_cast<uint32_t>(mask));
                }
            } else {
                v[0] += sycl::permute_group_by_xor(sg, v[0], static_cast<uint32_t>(mask));
            }
        }
        return v[0];
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const int wg = static_cast<int>(it.get_group_linear_id());

        const int tw = G / heads_per_wg;
        const int tgroups = (T + tw - 1) / tw;
        const int rr = (Hq / Hkv) / heads_per_wg;
        const int inner = tgroups * rr;
        const int wg_in = wg % inner;
        const int rest = wg / inner;
        const int sp = rest % split;
        const int kh = rest / split;
        const int tg = wg_in % tgroups;
        const int cr = wg_in / tgroups;
        const int t0 = tg * tw;
        const int h0 = (kh * rr + cr) * heads_per_wg;

        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        int tk[G], last_j[G], head_row[G];
        int hi_all = -1;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            tk[g] = t0 + g / heads_per_wg;
            head_row[g] = tk[g] * Hq + h0 + (g % heads_per_wg);
            last_j[g] = (tk[g] < T) ? (causal ? (N - T + tk[g]) : (N - 1)) : -1;
            if (last_j[g] > hi_all) hi_all = last_j[g];
        }

        const int total_keys = hi_all + 1;
        const int share = (total_keys > 0) ? ((total_keys + split - 1) / split) : 0;
        const int lo = sp * share;
        const int hi = sycl::min(hi_all, lo + share - 1);

        const int idx = lane >> SH;
        const int g_l = idx >> LOGKB;
        const int kb_l = idx & (KB - 1);
        int my_last = -1;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g == g_l) my_last = last_j[g];
        }
        my_last = sycl::min(my_last, hi);

        float qv[G][DPL];
        float o[G][DPL];
        const int max_row = T * Hq - 1;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float* qr = q_in + static_cast<size_t>(sycl::min(head_row[g], max_row)) * D;
            #pragma unroll
            for (int e = 0; e < DPL; ++e) {
                qv[g][e] = qr[dim_idx(lane, e)];
                o[g][e] = 0.0f;
            }
        }
        float m_run = kNegInf;
        float l_run = 0.0f;

        const int step = kSgs * KB;
        for (int j0 = lo + sgid * KB; j0 <= hi; j0 += step) {
            float kx[KB][DPL];
            float vx[KB][DPL];
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                const int jj = sycl::min(j0 + kb, hi);
                const size_t row = static_cast<size_t>(jj) * Hkv + kh;
                load_row(k_fp16, k_i8, row, lane, kx[kb]);
                load_row(v_fp16, v_i8, row, lane, vx[kb]);
            }
            float kf = scale;
            float vs = 1.0f;
            if constexpr (KV_I8) {
                const int jl = sycl::min(j0 + kb_l, hi);
                const size_t rl = static_cast<size_t>(jl) * Hkv + kh;
                kf = k_scales[rl] * scale;
                vs = v_scales[rl];
            }

            float pd[P];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < DPL; ++e) d = sycl::fma(qv[g][e], kx[kb][e], d);
                    pd[g * KB + kb] = d;
                }
            }
            float sc = transpose_reduce(sg, lane, pd) * kf;
            const int jk = j0 + kb_l;
            sc = (jk <= my_last) ? sc : kNegInf;

            float bm = sc;
            #pragma unroll
            for (int b = 0; b < LOGKB; ++b) {
                bm = sycl::fmax(bm, sycl::permute_group_by_xor(sg, bm, static_cast<uint32_t>((1 << SH) << b)));
            }
            const float m_new = sycl::fmax(m_run, bm);
            const float corr = (m_new == m_run) ? 1.0f
                               : ((m_run == kNegInf) ? 0.0f : sycl::native::exp(m_run - m_new));
            const float p = (sc == kNegInf) ? 0.0f : sycl::native::exp(sc - m_new);
            float lb = p;
            #pragma unroll
            for (int b = 0; b < LOGKB; ++b) {
                lb += sycl::permute_group_by_xor(sg, lb, static_cast<uint32_t>((1 << SH) << b));
            }
            l_run = l_run * corr + lb;
            m_run = m_new;
            const float pvs = p * vs;

            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float cg = sycl::group_broadcast(sg, corr, static_cast<uint32_t>((g * KB) << SH));
                if (cg != 1.0f) {
                    #pragma unroll
                    for (int e = 0; e < DPL; ++e) o[g][e] *= cg;
                }
            }
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float pb = sycl::group_broadcast(sg, pvs, static_cast<uint32_t>((g * KB + kb) << SH));
                    #pragma unroll
                    for (int e = 0; e < DPL; ++e) {
                        o[g][e] = sycl::fma(pb, vx[kb][e], o[g][e]);
                    }
                }
            }
        }

        const int lid = static_cast<int>(it.get_local_linear_id());
        const bool ml_writer = (kb_l == 0) && ((lane & ((1 << SH) - 1)) == 0);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int gi = g % GR;
            const int rd = g / GR;
            {
                const size_t base = static_cast<size_t>(sgid * GR + gi) * kSlot;
                #pragma unroll
                for (int e = 0; e < DPL; ++e) {
                    slm[base + dim_idx(lane, e)] = o[g][e];
                }
            }
            if (gi == 0) {
                if (ml_writer && (g_l / GR) == rd) {
                    const size_t base = static_cast<size_t>(sgid * GR + (g_l % GR)) * kSlot;
                    slm[base + D] = m_run;
                    slm[base + D + 1] = l_run;
                }
            }
            if (gi == GR - 1) {
                sycl::group_barrier(it.get_group());
                #pragma unroll
                for (int gj = 0; gj < GR; ++gj) {
                    const int gg = g - GR + 1 + gj;
                    if (tk[gg] >= T) continue;
                    float m_all = kNegInf;
                    for (int sgi = 0; sgi < kSgs; ++sgi) {
                        m_all = sycl::fmax(m_all, slm[static_cast<size_t>(sgi * GR + gj) * kSlot + D]);
                    }
                    for (int d = lid; d < D; d += kWg) {
                        float acc = 0.0f;
                        float denom = 0.0f;
                        for (int sgi = 0; sgi < kSgs; ++sgi) {
                            const size_t base = static_cast<size_t>(sgi * GR + gj) * kSlot;
                            const float ms = slm[base + D];
                            if (ms == kNegInf) continue;
                            const float w = sycl::exp(ms - m_all);
                            denom += slm[base + D + 1] * w;
                            acc += slm[base + d] * w;
                        }
                        if (part == nullptr) {
                            out[static_cast<size_t>(head_row[gg]) * D + d] = denom > 0.0f ? acc / denom : 0.0f;
                        } else {
                            float* pr = part + static_cast<size_t>(head_row[gg] * split + sp) * kSlot;
                            pr[d] = acc;
                            if (d == 0) {
                                pr[D] = m_all;
                                pr[D + 1] = denom;
                            }
                        }
                    }
                }
                if (g != G - 1) {
                    sycl::group_barrier(it.get_group());
                }
            }
        }
    }
};

bool attention_rows_fast_fits(const AttentionShape& s, const AttentionSegment* segs, int64_t count, const void* k,
                              const void* v) {
    if (segs != nullptr || count != 1) return false;
    if (s.tokens <= 0 || s.kv_len <= 0 || s.q_heads <= 0 || s.kv_heads <= 0) return false;
    if (s.head_dim != 32 && s.head_dim != 64 && s.head_dim != 128) return false;
    if (reinterpret_cast<uintptr_t>(k) % 16 != 0 || reinterpret_cast<uintptr_t>(v) % 16 != 0) return false;
    return s.window <= 0 && s.block <= 0 && s.softcap == 0.0f && s.key_bias == nullptr && s.groups == nullptr &&
           s.rel == nullptr && s.sink == nullptr && !s.anchored && s.reach == nullptr;
}

template <bool KV_I8, int DPL, int G>
void launch_decode_rows_fast_g(sycl::queue& q, const float* qp, const half* kf, const half* vf, const int8_t* ki,
                               const int8_t* vi, const float* ks, const float* vs, float* out, float* part,
                               const AttentionShape& s, int64_t split, const RowsLayout& layout) {
    using Kernel = DecodeRowsFastKernel<KV_I8, DPL, G, 8>;
    const int64_t units = attention_rows_units(s, layout);
    const size_t total_wgs = static_cast<size_t>(units * split);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(8) * Kernel::GR * Kernel::kSlot), h);
        syclex::nd_launch(h, sycl::nd_range<1>(total_wgs * Kernel::kWg, Kernel::kWg),
                          Kernel{qp, kf, vf, ki, vi, ks, vs, out, part, slm, static_cast<int>(s.tokens),
                                 static_cast<int>(s.q_heads), static_cast<int>(s.kv_heads), static_cast<int>(s.kv_len),
                                 static_cast<int>(split), layout.heads, s.scale, s.causal});
    });
}

template <bool KV_I8>
bool try_attention_rows_fast(sycl::queue& q, const float* qp, const half* kf, const half* vf, const int8_t* ki,
                             const int8_t* vi, const float* ks, const float* vs, float* out, const AttentionShape& s,
                             int64_t split, float* part) {
    const RowsLayout layout = attention_rows_layout(s);
    if (layout.rows != 1 && layout.rows != 2 && layout.rows != 4 && layout.rows != 8) return false;
    const auto dispatch_d = [&]<int DPL>() -> bool {
        if (layout.rows * DPL > kRowsSharedValues) return false;
        switch (layout.rows) {
            case 8:
                launch_decode_rows_fast_g<KV_I8, DPL, 8>(q, qp, kf, vf, ki, vi, ks, vs, out, part, s, split, layout);
                return true;
            case 4:
                launch_decode_rows_fast_g<KV_I8, DPL, 4>(q, qp, kf, vf, ki, vi, ks, vs, out, part, s, split, layout);
                return true;
            case 2:
                launch_decode_rows_fast_g<KV_I8, DPL, 2>(q, qp, kf, vf, ki, vi, ks, vs, out, part, s, split, layout);
                return true;
            case 1:
                launch_decode_rows_fast_g<KV_I8, DPL, 1>(q, qp, kf, vf, ki, vi, ks, vs, out, part, s, split, layout);
                return true;
            default: return false;
        }
    };
    switch (s.head_dim / kSubGroup) {
        case 2: return dispatch_d.template operator()<2>();
        case 4: return dispatch_d.template operator()<4>();
        case 8: return dispatch_d.template operator()<8>();
        default: return false;
    }
}

}  // namespace

RowsLayout attention_rows_layout(const AttentionShape& s) {
    const int64_t per_kv_head = s.q_heads / s.kv_heads;
    const int dpl = static_cast<int>(s.head_dim / kSubGroup);
    const int slot_bytes = static_cast<int>(s.head_dim + 2) * static_cast<int>(sizeof(float));
    const auto finish = [&](RowsLayout l) {
        l.sub_groups = 16 * l.rows * slot_bytes <= (64 << 10) ? 16 : 8;
        return l;
    };
    // One token's heads that share a KV head, two or four of them a work-group.
    RowsLayout one_token;
    for (const int heads : {4, 2}) {
        if (per_kv_head % heads == 0 && heads * dpl <= kRowsSharedValues) {
            one_token.rows = one_token.heads = heads;
            break;
        }
    }
    // The fewest reads of each KV head's keys: ceil(T / tokens a work-group) * (heads sharing it / heads a work-group),
    // then the fewest rows.
    RowsLayout fewest = one_token;
    int64_t reads = s.tokens * (per_kv_head / one_token.heads);
    for (const int rows : kRowsCounts) {
        if (rows * dpl > kRowsSharedValues) continue;
        for (int heads = rows; heads >= 1; --heads) {
            const int64_t tokens = rows / heads;
            if (rows % heads != 0 || per_kv_head % heads != 0 || tokens > s.tokens) continue;
            const int64_t r = (s.tokens + tokens - 1) / tokens * (per_kv_head / heads);
            if (r < reads || (r == reads && rows < fewest.rows)) {
                reads = r;
                fewest.rows = rows;
                fewest.heads = heads;
            }
        }
    }
    // Rows that read a key once leave fewer work-groups; it pays where the keys split between enough of them to make up
    // for it (a short cache gives one split: its reads come from the cache, and the work-groups set the time).
    const int64_t splits = attention_visible_keys(s) / kAttentionMinSplitKeys;
    return finish(splits * one_token.rows >= fewest.rows ? fewest : one_token);
}

int64_t attention_rows_units(const AttentionShape& s, const RowsLayout& layout) {
    const int64_t tokens = layout.rows / layout.heads;
    return (s.tokens + tokens - 1) / tokens * (s.q_heads / layout.heads);
}

template <typename KV>
void attention_rows(sycl::queue& q, const float* qp, const KV* k, const KV* v, float* out, const AttentionShape& s,
                    int64_t split, float* part, const AttentionSegment* segs, int64_t count) {
    if constexpr (std::is_same_v<KV, half>) {
        if (attention_rows_fast_fits(s, segs, count, k, v) &&
            try_attention_rows_fast<false>(q, qp, k, v, nullptr, nullptr, nullptr, nullptr, out, s, split, part)) {
            return;
        }
    }
    attention_rows_dispatch<FloatRowsOf<KV>::template Rows, FloatRowsOf<KV>::template Rows>(
        q, qp, out, s, split, part, [k]<int DPL>() { return FloatRows<KV, DPL>{k}; },
        [v]<int DPL>() { return FloatRows<KV, DPL>{v}; }, segs, count);
}

void attention_rows_quantized(sycl::queue& q, const float* qp, const KvQuantized& kv, float* out,
                              const AttentionShape& s, int64_t split, float* part, const AttentionSegment* segs,
                              int64_t count) {
    XS_CHECK(kv_formats_supported({kv.k.format, kv.v.format}) && kv.k.format != quant::KvFormat::Float,
             "sycl attention_rows: keys in ", quant::kv_format_name(kv.k.format), " with values in ",
             quant::kv_format_name(kv.v.format));
    const auto i8 = [](const KvStream& stream) {
        return [stream]<int DPL>() {
            return I8Rows<DPL>{reinterpret_cast<const int8_t*>(stream.codes),
                               reinterpret_cast<const float*>(stream.scales)};
        };
    };
    if (kv.v.format == quant::KvFormat::I8) {
        if (kv.k.format == quant::KvFormat::I8 && attention_rows_fast_fits(s, segs, count, kv.k.codes, kv.v.codes) &&
            try_attention_rows_fast<true>(q, qp, nullptr, nullptr, reinterpret_cast<const int8_t*>(kv.k.codes),
                                          reinterpret_cast<const int8_t*>(kv.v.codes),
                                          reinterpret_cast<const float*>(kv.k.scales),
                                          reinterpret_cast<const float*>(kv.v.scales), out, s, split, part)) {
            return;
        }
        return attention_rows_dispatch<I8Rows, I8Rows>(q, qp, out, s, split, part, i8(kv.k), i8(kv.v), segs, count);
    }
    XS_CHECK(s.head_dim % turbo::kGroup == 0, "sycl attention_rows: a TurboQuant KV format needs a head_dim that is a ",
             "multiple of ", turbo::kGroup, ", got ", s.head_dim);
    // The values in a TurboQuant format, the keys in the same one or in int8.
    const auto with_bits = [&]<int Bits>() {
        const auto turbo_rows = [](const KvStream& stream) {
            return [stream]<int DPL>() {
                return TurboRows<Bits, DPL>{stream.codes, reinterpret_cast<const half*>(stream.scales)};
            };
        };
        if (kv.k.format == kv.v.format) {
            attention_rows_dispatch<TurboRowsOf<Bits>::template Rows, TurboRowsOf<Bits>::template Rows>(
                q, qp, out, s, split, part, turbo_rows(kv.k), turbo_rows(kv.v), segs, count);
        } else {
            attention_rows_dispatch<I8Rows, TurboRowsOf<Bits>::template Rows>(q, qp, out, s, split, part, i8(kv.k),
                                                                               turbo_rows(kv.v), segs, count);
        }
    };
    switch (quant::turbo_bits(kv.v.format)) {
        case 4: return with_bits.template operator()<4>();
        case 3: return with_bits.template operator()<3>();
        default: return with_bits.template operator()<2>();
    }
}

template <typename OT>
void attention_combine(sycl::queue& q, const float* part, OT* out, int64_t rows, int64_t split, int64_t head_dim) {
    const int64_t d_n = head_dim;
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(d_n)), [=](sycl::item<2> it) {
        const int64_t r = static_cast<int64_t>(it[0]);
        const int64_t d = static_cast<int64_t>(it[1]);
        const float* pr = part + r * split * (d_n + 2);
        float m_all = -std::numeric_limits<float>::infinity();
        for (int64_t sp = 0; sp < split; ++sp)
            m_all = sycl::fmax(m_all, pr[sp * (d_n + 2) + d_n]);
        float acc = 0.0f;
        float denom = 0.0f;
        for (int64_t sp = 0; sp < split; ++sp) {
            const float ms = pr[sp * (d_n + 2) + d_n];
            if (ms == -std::numeric_limits<float>::infinity()) continue;
            const float w = sycl::exp(ms - m_all);
            acc += pr[sp * (d_n + 2) + d] * w;
            denom += pr[sp * (d_n + 2) + d_n + 1] * w;
        }
        out[r * d_n + d] = static_cast<OT>(acc / denom);
    });
}

template void attention_combine<float>(sycl::queue&, const float*, float*, int64_t, int64_t, int64_t);
template void attention_combine<half>(sycl::queue&, const float*, half*, int64_t, int64_t, int64_t);

void attention_merge(sycl::queue& q, const float* part, float* acc, int64_t rows, int64_t split, int64_t head_dim,
                     bool first) {
    const int64_t d_n = head_dim;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::item<1> it) {
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const int64_t r = static_cast<int64_t>(it[0]);
        const float* pr = part + r * split * (d_n + 2);
        float* ar = acc + r * (d_n + 2);
        const float m_acc = first ? kNegInf : ar[d_n];
        float m_all = m_acc;
        for (int64_t sp = 0; sp < split; ++sp)
            m_all = sycl::fmax(m_all, pr[sp * (d_n + 2) + d_n]);
        if (m_all == kNegInf) {  // nothing seen yet
            if (first) {
                for (int64_t d = 0; d < d_n; ++d) ar[d] = 0.0f;
                ar[d_n] = kNegInf;
                ar[d_n + 1] = 0.0f;
            }
            return;
        }
        const float w_acc = m_acc == kNegInf ? 0.0f : sycl::exp(m_acc - m_all);
        float denom = m_acc == kNegInf ? 0.0f : ar[d_n + 1] * w_acc;
        for (int64_t d = 0; d < d_n; ++d) ar[d] = m_acc == kNegInf ? 0.0f : ar[d] * w_acc;
        for (int64_t sp = 0; sp < split; ++sp) {
            const float* ps = pr + sp * (d_n + 2);
            if (ps[d_n] == kNegInf) continue;
            const float w = sycl::exp(ps[d_n] - m_all);
            for (int64_t d = 0; d < d_n; ++d) ar[d] += ps[d] * w;
            denom += ps[d_n + 1] * w;
        }
        ar[d_n] = m_all;
        ar[d_n + 1] = denom;
    });
}

template void attention_rows<half>(sycl::queue&, const float*, const half*, const half*, float*, const AttentionShape&,
                                   int64_t, float*, const AttentionSegment*, int64_t);
template void attention_rows<float>(sycl::queue&, const float*, const float*, const float*, float*,
                                    const AttentionShape&, int64_t, float*, const AttentionSegment*, int64_t);

}  // namespace xs::sycl_be

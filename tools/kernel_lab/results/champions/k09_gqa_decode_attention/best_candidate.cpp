#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kSgsPerWg = 8;

// Combine `split` partial rows [total_rows, split, D + 2] into `out` [total_rows, D].
void launch_combine(
    sycl::queue& q,
    const float* __restrict__ part,
    float* __restrict__ out,
    int total_rows,
    int split,
    int D) {
    const int kSlot = D + 2;
    const int wg = (D <= 128) ? D : 128;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * wg), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const int row = static_cast<int>(it.get_group_linear_id());
            const int lid = static_cast<int>(it.get_local_linear_id());
            const float* rp = part + static_cast<size_t>(row) * split * kSlot;
            float m_all = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < split; ++s) {
                m_all = sycl::fmax(m_all, rp[static_cast<size_t>(s) * kSlot + D]);
            }
            for (int d = lid; d < D; d += wg) {
                float acc = 0.0f;
                float denom = 0.0f;
                for (int s = 0; s < split; ++s) {
                    const float* sp = rp + static_cast<size_t>(s) * kSlot;
                    const float ms = sp[D];
                    if (ms == -std::numeric_limits<float>::infinity()) continue;
                    const float w = sycl::exp(ms - m_all);
                    denom += sp[D + 1] * w;
                    acc += sp[d] * w;
                }
                out[static_cast<size_t>(row) * D + d] = acc / denom;
            }
        });
}

template <bool KV_I8, int DPL, int G, int kSgs>
struct DecodeRowsKernel {
    static constexpr int D = DPL * kSg;
    static constexpr int kSlot = D + 2;
    static constexpr int kWg = kSgs * kSg;
    // rows handled per SLM merge round (limits SLM footprint)
    static constexpr int GR = (G >= 8) ? 4 : G;
    // keys per sub-group iteration; P = G*KB values reduced together (power of two, <= 16)
    static constexpr int KB = (G >= 4) ? 2 : 4;
    static constexpr int LOGKB = (KB == 2) ? 1 : 2;
    static constexpr int P = G * KB;
    static constexpr int LOGP = (P == 2) ? 1 : (P == 4) ? 2 : (P == 8) ? 3 : 4;
    static constexpr int SH = 4 - LOGP;  // idx = lane >> SH
    static constexpr int W = (DPL % 8 == 0) ? 8 : ((DPL % 4 == 0) ? 4 : ((DPL % 2 == 0) ? 2 : 1));

    const float* __restrict__ q_in;
    const sycl::half* __restrict__ k_fp16;
    const sycl::half* __restrict__ v_fp16;
    const int8_t* __restrict__ k_i8;
    const int8_t* __restrict__ v_i8;
    const float* __restrict__ k_scales;
    const float* __restrict__ v_scales;
    float* __restrict__ out;
    float* __restrict__ part;
    sycl::local_accessor<float, 1> slm;  // [kSgs * GR * kSlot]
    int T, Hq, Hkv, N, split, heads_per_wg;
    float scale;
    bool causal;

    auto get(syclex::properties_tag) const {
        if constexpr (G * DPL >= 24) {
            return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSg>};
        }
    }

    static inline int dim_idx(int lane, int e) {
        return (e / W) * (W * kSg) + lane * W + (e % W);
    }

    static inline void load_row(const sycl::half* fp, const int8_t* i8p, size_t row,
                                int lane, float (&x)[DPL]) {
        if constexpr (!KV_I8) {
            const sycl::half* r = fp + row * D;
            using HV = sycl::vec<sycl::half, W>;
            #pragma unroll
            for (int b = 0; b < DPL / W; ++b) {
                const HV hv = *reinterpret_cast<const HV*>(r + b * (W * kSg) + lane * W);
                #pragma unroll
                for (int i = 0; i < W; ++i) x[b * W + i] = static_cast<float>(hv[i]);
            }
        } else {
            const int8_t* r = i8p + row * D;
            using IV = sycl::vec<int8_t, W>;
            #pragma unroll
            for (int b = 0; b < DPL / W; ++b) {
                const IV iv = *reinterpret_cast<const IV*>(r + b * (W * kSg) + lane * W);
                #pragma unroll
                for (int i = 0; i < W; ++i) x[b * W + i] = static_cast<float>(iv[i]);
            }
        }
    }

    // Transposed butterfly reduction: lane L ends with the sum over all 16 lanes of v[L >> SH].
    static inline float transpose_reduce(sycl::sub_group sg, int lane, float (&v)[P]) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int mask = 8 >> st;
            if (st < LOGP) {
                const int half = P >> (st + 1);
                const bool hb = (lane & mask) != 0;
                #pragma unroll
                for (int i = 0; i < half; ++i) {
                    const float a = v[i];
                    const float b = v[i + half];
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

        // Work-group mapping: WGs sharing the same KV head and the same key range are adjacent.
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

        auto sg = it.get_sub_group();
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

        // lane's role in the transposed layout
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

        // Merge the per-sub-group partials through SLM, GR query rows per round.
        const int lid = static_cast<int>(it.get_local_linear_id());
        const bool ml_writer = (kb_l == 0) && ((lane & ((1 << SH) - 1)) == 0);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            constexpr int dummy = 0;
            (void)dummy;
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
                            out[static_cast<size_t>(head_row[gg]) * D + d] = acc / denom;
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

template <bool KV_I8, int DPL, int G>
void run_decode_rows(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T, int Hq, int Hkv, int N,
    int heads_per_wg, float scale, bool causal) {
    constexpr int D = DPL * kSg;
    constexpr int kSlot = D + 2;
    constexpr int kSgs = kSgsPerWg;
    using Kernel = DecodeRowsKernel<KV_I8, DPL, G, kSgs>;

    const int toks_per_wg = G / heads_per_wg;
    const int units = ((T + toks_per_wg - 1) / toks_per_wg) * (Hq / heads_per_wg);
    const int max_splits_cap = static_cast<int>(scratch_floats / (static_cast<size_t>(T) * Hq * kSlot));
    int split = 1;
    if (N >= 256 && max_splits_cap >= 2) {
        const int target_wgs = 160;
        const int desired = std::max(1, (target_wgs + units - 1) / units);
        const int by_keys = std::max(1, N / 128);
        split = std::min({desired, by_keys, max_splits_cap, 64});
    }

    float* part = (split > 1) ? scratch : nullptr;
    const size_t total_wgs = static_cast<size_t>(units) * split;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(
            sycl::range<1>(static_cast<size_t>(kSgs) * Kernel::GR * kSlot), h);
        syclex::nd_launch(
            h,
            sycl::nd_range<1>(total_wgs * Kernel::kWg, Kernel::kWg),
            Kernel{q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales, out, part, slm,
                   T, Hq, Hkv, N, split, heads_per_wg, scale, causal});
    });
    if (split > 1) {
        launch_combine(q, scratch, out, T * Hq, split, D);
    }
}

template <bool KV_I8, int DPL>
void dispatch_gqa_group(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T, int Hq, int Hkv, int N, float scale, bool causal) {
    const int gqa = Hq / Hkv;
    int best_g = 1;
    int best_h = 1;
    int best_reads = T * gqa;
    for (int g : {8, 4, 2, 1}) {
        if (g * DPL > 64) continue;
        for (int h = g; h >= 1; --h) {
            const int tw = g / h;
            if (g % h != 0 || gqa % h != 0 || tw > T) continue;
            const int reads = ((T + tw - 1) / tw) * (gqa / h);
            if (reads < best_reads || (reads == best_reads && g < best_g)) {
                best_reads = reads;
                best_g = g;
                best_h = h;
            }
        }
    }
    if (best_g == 8) {
        run_decode_rows<KV_I8, DPL, 8>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                       out, scratch, scratch_floats, T, Hq, Hkv, N, best_h, scale, causal);
    } else if (best_g == 4) {
        run_decode_rows<KV_I8, DPL, 4>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                       out, scratch, scratch_floats, T, Hq, Hkv, N, best_h, scale, causal);
    } else if (best_g == 2) {
        run_decode_rows<KV_I8, DPL, 2>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                       out, scratch, scratch_floats, T, Hq, Hkv, N, best_h, scale, causal);
    } else {
        run_decode_rows<KV_I8, DPL, 1>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                       out, scratch, scratch_floats, T, Hq, Hkv, N, best_h, scale, causal);
    }
}

template <int DPL>
void dispatch_kv(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T, int Hq, int Hkv, int N, float scale, bool causal, bool kv_i8) {
    if (kv_i8) {
        dispatch_gqa_group<true, DPL>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                      out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
    } else {
        dispatch_gqa_group<false, DPL>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                       out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
    }
}

void launch_general_fallback(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    int T, int Hq, int Hkv, int D, int N, float scale, bool causal, bool kv_i8) {
    const int total_rows = T * Hq;
    const int gqa = Hq / Hkv;
    constexpr int kWg = 128;
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
            const int row = static_cast<int>(it.get_group_linear_id());
            const int lid = static_cast<int>(it.get_local_linear_id());
            const int t = row / Hq;
            const int hq = row % Hq;
            const int kh = hq / gqa;
            const int j_end = causal ? (N - T + t + 1) : N;
            const float* qr = q_in + static_cast<size_t>(row) * D;
            float* orow = out + static_cast<size_t>(row) * D;

            float m = -std::numeric_limits<float>::infinity();
            float l = 0.0f;
            for (int d = lid; d < D; d += kWg) orow[d] = 0.0f;

            for (int j = 0; j < j_end; ++j) {
                const size_t kv_row = static_cast<size_t>(j) * Hkv + kh;
                float dot = 0.0f;
                if (!kv_i8) {
                    const sycl::half* kr = k_fp16 + kv_row * D;
                    for (int d = lid; d < D; d += kWg) dot += qr[d] * static_cast<float>(kr[d]);
                } else {
                    const int8_t* kr = k_i8 + kv_row * D;
                    const float ks = k_scales[kv_row];
                    for (int d = lid; d < D; d += kWg) dot += qr[d] * (static_cast<float>(kr[d]) * ks);
                }
                const float sc = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * scale;
                const float m_new = sycl::fmax(m, sc);
                const float corr = (m > -std::numeric_limits<float>::infinity()) ? sycl::exp(m - m_new) : 0.0f;
                const float p = sycl::exp(sc - m_new);
                l = l * corr + p;
                m = m_new;
                if (!kv_i8) {
                    const sycl::half* vr = v_fp16 + kv_row * D;
                    for (int d = lid; d < D; d += kWg) orow[d] = orow[d] * corr + p * static_cast<float>(vr[d]);
                } else {
                    const int8_t* vr = v_i8 + kv_row * D;
                    const float pv = p * v_scales[kv_row];
                    for (int d = lid; d < D; d += kWg) orow[d] = orow[d] * corr + pv * static_cast<float>(vr[d]);
                }
            }
            const float inv_l = 1.0f / l;
            for (int d = lid; d < D; d += kWg) orow[d] *= inv_l;
        });
}

}  // namespace

void launch_gqa_decode_attention(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    int Hkv,
    int D,
    int N,
    float scale,
    bool causal,
    bool kv_i8) {
    if (T <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || N <= 0) return;
    switch (D) {
        case 128:
            dispatch_kv<8>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                           out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal, kv_i8);
            return;
        case 96:
            dispatch_kv<6>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                           out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal, kv_i8);
            return;
        case 64:
            dispatch_kv<4>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                           out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal, kv_i8);
            return;
        case 32:
            dispatch_kv<2>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                           out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal, kv_i8);
            return;
        default:
            break;
    }
    launch_general_fallback(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                            out, T, Hq, Hkv, D, N, scale, causal, kv_i8);
}

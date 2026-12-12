#include "kernel_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Hand-tuned Intel Xe2 (Arc Pro B60) SYCL 2020 Reference Kernel (mirrors xpu-serve attention_rows + attention_combine):
// - GQA + multi-token KV reuse: each work-group handles G query rows sharing a single KV head
//   so each K and V row is loaded ONCE from GDDR6 and reused across all G queries in registers!
// - Split-K Flash-Decoding: splits the N keys across `split` work-groups per KV-head unit to saturate
//   all 20 Xe2 cores on B60 even when T=1, Hkv=4..8; writes unnormalized [acc[D], max, denom] partials
//   to `scratch` and merges them deterministically in a fast combine pass.
// - Coalesced vectorized loads (half4 / int8x4) per 16-wide sub-group, 16 sub-groups striding keys.
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;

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

    const float* __restrict__ q_in;
    const sycl::half* __restrict__ k_fp16;
    const sycl::half* __restrict__ v_fp16;
    const int8_t* __restrict__ k_i8;
    const int8_t* __restrict__ v_i8;
    const float* __restrict__ k_scales;
    const float* __restrict__ v_scales;
    float* __restrict__ out;
    float* __restrict__ part;
    sycl::local_accessor<float, 1> slm;  // [kSgs * G * kSlot]
    int T, Hq, Hkv, N, split, heads_per_wg;
    float scale;
    bool causal;

    auto get(syclex::properties_tag) const {
        if constexpr (G * DPL > 32) {
            return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSg>};
        }
    }

    static inline int dim_idx(int lane, int e) {
        if constexpr (DPL % 4 == 0) {
            return (e / 4) * (4 * kSg) + lane * 4 + (e % 4);
        } else {
            return lane + kSg * e;
        }
    }

    inline float load_kv(const sycl::half* fp, const int8_t* i8p, const float* scp,
                         size_t row, int lane, float (&x)[DPL]) const {
        if constexpr (!KV_I8) {
            const sycl::half* r = fp + row * D;
            if constexpr (DPL % 4 == 0) {
                using H4 = sycl::vec<sycl::half, 4>;
                #pragma unroll
                for (int b = 0; b < DPL / 4; ++b) {
                    const H4 hv = *reinterpret_cast<const H4*>(r + b * (4 * kSg) + lane * 4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) x[b * 4 + i] = static_cast<float>(hv[i]);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < DPL; ++e) x[e] = static_cast<float>(r[lane + kSg * e]);
            }
            return 1.0f;
        } else {
            const int8_t* r = i8p + row * D;
            if constexpr (DPL % 4 == 0) {
                using I4 = sycl::vec<int8_t, 4>;
                #pragma unroll
                for (int b = 0; b < DPL / 4; ++b) {
                    const I4 iv = *reinterpret_cast<const I4*>(r + b * (4 * kSg) + lane * 4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) x[b * 4 + i] = static_cast<float>(iv[i]);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < DPL; ++e) x[e] = static_cast<float>(r[lane + kSg * e]);
            }
            return scp[row];
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const int wg = static_cast<int>(it.get_group_linear_id());
        const int unit = wg / split;
        const int sp = wg % split;

        const int chunks = Hq / heads_per_wg;
        const int toks_per_wg = G / heads_per_wg;
        const int t0 = (unit / chunks) * toks_per_wg;
        const int h0 = (unit % chunks) * heads_per_wg;
        const int kh = h0 / (Hq / Hkv);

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

        float qv[G][DPL];
        float o[G][DPL];
        float m[G];
        float l[G];
        const int max_row = T * Hq - 1;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float* qr = q_in + static_cast<size_t>(sycl::min(head_row[g], max_row)) * D;
            #pragma unroll
            for (int e = 0; e < DPL; ++e) {
                qv[g][e] = qr[dim_idx(lane, e)];
                o[g][e] = 0.0f;
            }
            m[g] = kNegInf;
            l[g] = 0.0f;
        }

        for (int j = lo + sgid; j <= hi; j += kSgs) {
            const size_t kv_row = static_cast<size_t>(j) * Hkv + kh;
            float x[DPL];
            const float k_factor = load_kv(k_fp16, k_i8, k_scales, kv_row, lane, x) * scale;
            float p[G];
            float corr[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < DPL; ++e) dot = sycl::fma(qv[g][e], x[e], dot);
                const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * k_factor;
                if (j > last_j[g]) {
                    p[g] = 0.0f;
                    corr[g] = 1.0f;
                } else {
                    const float m_new = sycl::fmax(m[g], sc);
                    corr[g] = (m[g] > kNegInf) ? sycl::native::exp(m[g] - m_new) : 0.0f;
                    p[g] = sycl::native::exp(sc - m_new);
                    l[g] = l[g] * corr[g] + p[g];
                    m[g] = m_new;
                }
            }
            const float v_factor = load_kv(v_fp16, v_i8, v_scales, kv_row, lane, x);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const float pv = p[g] * v_factor;
                #pragma unroll
                for (int e = 0; e < DPL; ++e) {
                    o[g][e] = sycl::fma(pv, x[e], o[g][e] * corr[g]);
                }
            }
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const size_t base = static_cast<size_t>(sgid * G + g) * kSlot;
            #pragma unroll
            for (int e = 0; e < DPL; ++e) {
                slm[base + dim_idx(lane, e)] = o[g][e];
            }
            if (lane == 0) {
                slm[base + D] = m[g];
                slm[base + D + 1] = l[g];
            }
        }
        sycl::group_barrier(it.get_group());

        const int lid = static_cast<int>(it.get_local_linear_id());
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            if (tk[g] >= T) continue;
            float m_all = kNegInf;
            for (int sgi = 0; sgi < kSgs; ++sgi) {
                m_all = sycl::fmax(m_all, slm[static_cast<size_t>(sgi * G + g) * kSlot + D]);
            }
            for (int d = lid; d < D; d += kWg) {
                float acc = 0.0f;
                float denom = 0.0f;
                for (int sgi = 0; sgi < kSgs; ++sgi) {
                    const size_t base = static_cast<size_t>(sgi * G + g) * kSlot;
                    const float ms = slm[base + D];
                    if (ms == kNegInf) continue;
                    const float w = sycl::exp(ms - m_all);
                    denom += slm[base + D + 1] * w;
                    acc += slm[base + d] * w;
                }
                if (part == nullptr) {
                    out[static_cast<size_t>(head_row[g]) * D + d] = acc / denom;
                } else {
                    float* pr = part + static_cast<size_t>(head_row[g] * split + sp) * kSlot;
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
    constexpr int kSgs = (16 * G * kSlot * static_cast<int>(sizeof(float)) <= (64 << 10)) ? 16 : 8;
    using Kernel = DecodeRowsKernel<KV_I8, DPL, G, kSgs>;

    const int toks_per_wg = G / heads_per_wg;
    const int units = ((T + toks_per_wg - 1) / toks_per_wg) * (Hq / heads_per_wg);
    const int max_splits_cap = static_cast<int>(scratch_floats / (static_cast<size_t>(T) * Hq * kSlot));
    int split = 1;
    if (N >= 1024 && max_splits_cap >= 2) {
        // Target ~160-256 WGs to saturate B60's 20 Xe2 cores, with at least 256 keys/split
        const int target_wgs = 160;
        const int desired = std::max(1, (target_wgs + units - 1) / units);
        const int by_keys = std::max(1, N / 256);
        split = std::min({desired, by_keys, max_splits_cap, 64});
    }

    float* part = (split > 1) ? scratch : nullptr;
    const size_t total_wgs = static_cast<size_t>(units) * split;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(static_cast<size_t>(kSgs) * G * kSlot), h);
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
    // Choose G (rows per WG) & heads_per_wg to maximize KV reuse within G * DPL <= 32
    // (keeps 16 sub-groups/WG and avoids register spills on Xe2: max G=4 at D=128, G=8 at D=64)
    int best_g = 1;
    int best_h = 1;
    int best_reads = T * gqa;
    for (int g : {8, 4, 2, 1}) {
        if (g * DPL > 32) continue;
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
    if (D == 128) {
        if (kv_i8) {
            dispatch_gqa_group<true, 8>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                        out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
        } else {
            dispatch_gqa_group<false, 8>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                         out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
        }
        return;
    }
    if (D == 64) {
        if (kv_i8) {
            dispatch_gqa_group<true, 4>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                        out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
        } else {
            dispatch_gqa_group<false, 4>(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                                         out, scratch, scratch_floats, T, Hq, Hkv, N, scale, causal);
        }
        return;
    }
    launch_general_fallback(q, q_in, k_fp16, v_fp16, k_i8, v_i8, k_scales, v_scales,
                            out, T, Hq, Hkv, D, N, scale, causal, kv_i8);
}

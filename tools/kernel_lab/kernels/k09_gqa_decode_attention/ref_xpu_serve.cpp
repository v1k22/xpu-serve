#include "kernel_api.hpp"
#include "backend/sycl/attention/sycl_attention.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k09_gqa_decode_attention).
// Mirrors sycl_attention_paths.cpp: flash_attention for T >= 2 FP16 caches when it fits, else
// attention_rows / attention_rows_quantized with split-K + attention_combine. Falls back to a
// scalar kernel only for non-supported edge head_dims (e.g. D=96).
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
    xs::sycl_be::AttentionShape s;
    s.tokens = T;
    s.q_heads = Hq;
    s.kv_heads = Hkv;
    s.head_dim = D;
    s.kv_len = N;
    s.scale = scale;
    s.causal = causal;

    const int64_t rows = int64_t{T} * Hq;

    if (!kv_i8 && T >= 2 && xs::sycl_be::flash_attention_fits(s, k_fp16, v_fp16)) {
        const auto cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        const int64_t split = xs::sycl_be::flash_attention_split(s, cu);
        if (split <= 1) {
            xs::sycl_be::flash_attention<float, float>(q, q_in, k_fp16, v_fp16, out, s, 1, nullptr);
        } else {
            xs::sycl_be::flash_attention<float, float>(q, q_in, k_fp16, v_fp16, out, s, split, scratch);
            xs::sycl_be::attention_combine<float>(q, scratch, out, rows, split, D);
        }
        return;
    }

    if (xs::sycl_be::attention_rows_head_dim(D)) {
        constexpr int64_t kTargetSubGroups = 2560;
        const int64_t keys = xs::sycl_be::attention_visible_keys(s);
        const xs::sycl_be::RowsLayout layout = xs::sycl_be::attention_rows_layout(s);
        const int64_t sub_groups = xs::sycl_be::attention_rows_units(s, layout) * layout.sub_groups;
        int64_t split = std::clamp<int64_t>(
            std::min(kTargetSubGroups / std::max<int64_t>(sub_groups, 1), keys / xs::sycl_be::kAttentionMinSplitKeys),
            1, 64);
        const size_t max_split_by_scratch = scratch_floats / static_cast<size_t>(rows * (D + 2));
        if (static_cast<size_t>(split) > max_split_by_scratch) {
            split = std::max<int64_t>(1, static_cast<int64_t>(max_split_by_scratch));
        }

        float* part = (split > 1) ? scratch : nullptr;
        if (!kv_i8) {
            xs::sycl_be::attention_rows<sycl::half>(q, q_in, k_fp16, v_fp16, out, s, split, part);
        } else {
            xs::sycl_be::KvQuantized kv;
            kv.k = {xs::quant::KvFormat::I8, reinterpret_cast<const uint8_t*>(k_i8),
                    reinterpret_cast<const uint8_t*>(k_scales)};
            kv.v = {xs::quant::KvFormat::I8, reinterpret_cast<const uint8_t*>(v_i8),
                    reinterpret_cast<const uint8_t*>(v_scales)};
            xs::sycl_be::attention_rows_quantized(q, q_in, kv, out, s, split, part);
        }
        if (split > 1) {
            xs::sycl_be::attention_combine<float>(q, part, out, rows, split, D);
        }
        return;
    }

    const int group = Hq / Hkv;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(Hq)), [=](sycl::id<2> idx) {
        const int t = static_cast<int>(idx[0]);
        const int hq = static_cast<int>(idx[1]);
        const int kh = hq / group;
        const int k_end = causal ? ((N - T) + t + 1) : N;
        const float* qrow = q_in + (static_cast<size_t>(t) * Hq + hq) * D;
        float* orow = out + (static_cast<size_t>(t) * Hq + hq) * D;

        float acc[256];
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        for (int j = 0; j < k_end; ++j) {
            const size_t base = (static_cast<size_t>(j) * Hkv + kh) * D;
            float dot = 0.0f;
            if (!kv_i8) {
                for (int d = 0; d < D; ++d) dot += qrow[d] * static_cast<float>(k_fp16[base + d]);
            } else {
                const float ks = k_scales[static_cast<size_t>(j) * Hkv + kh];
                for (int d = 0; d < D; ++d) dot += qrow[d] * (static_cast<float>(k_i8[base + d]) * ks);
            }
            const float sc = dot * scale;
            const float nm = sycl::fmax(m, sc);
            const float alpha = (l == 0.0f) ? 0.0f : sycl::exp(m - nm);
            const float p = sycl::exp(sc - nm);
            if (!kv_i8) {
                for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * static_cast<float>(v_fp16[base + d]);
            } else {
                const float vs = v_scales[static_cast<size_t>(j) * Hkv + kh];
                for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * (static_cast<float>(v_i8[base + d]) * vs);
            }
            l = l * alpha + p;
            m = nm;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < D; ++d) orow[d] = acc[d] * inv_l;
    });
}

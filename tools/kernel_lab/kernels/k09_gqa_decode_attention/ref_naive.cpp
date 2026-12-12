#include "kernel_api.hpp"
#include <cmath>
#include <limits>

// Naive scalar baseline (20-pt anchor):
// 1 work-group per (t, hq) query row, no split-K across long context, no GQA KV reuse.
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
    float* /*scratch*/,
    size_t /*scratch_floats*/,
    int T,
    int Hq,
    int Hkv,
    int D,
    int N,
    float scale,
    bool causal,
    bool kv_i8) {
    const int total_rows = T * Hq;
    if (total_rows <= 0 || D <= 0 || N <= 0) return;

    const int gqa = Hq / Hkv;
    constexpr int kWg = 128;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kWg), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_rows) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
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
                        for (int d = lid; d < D; d += kWg) {
                            dot += qr[d] * static_cast<float>(kr[d]);
                        }
                    } else {
                        const int8_t* kr = k_i8 + kv_row * D;
                        const float ks = k_scales[kv_row];
                        for (int d = lid; d < D; d += kWg) {
                            dot += qr[d] * (static_cast<float>(kr[d]) * ks);
                        }
                    }
                    const float sc = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * scale;
                    const float m_new = sycl::fmax(m, sc);
                    const float corr = (m > -std::numeric_limits<float>::infinity()) ? sycl::exp(m - m_new) : 0.0f;
                    const float p = sycl::exp(sc - m_new);
                    l = l * corr + p;
                    m = m_new;

                    if (!kv_i8) {
                        const sycl::half* vr = v_fp16 + kv_row * D;
                        for (int d = lid; d < D; d += kWg) {
                            orow[d] = orow[d] * corr + p * static_cast<float>(vr[d]);
                        }
                    } else {
                        const int8_t* vr = v_i8 + kv_row * D;
                        const float pv = p * v_scales[kv_row];
                        for (int d = lid; d < D; d += kWg) {
                            orow[d] = orow[d] * corr + pv * static_cast<float>(vr[d]);
                        }
                    }
                }

                const float inv_l = 1.0f / l;
                for (int d = lid; d < D; d += kWg) {
                    orow[d] *= inv_l;
                }
            });
    });
}

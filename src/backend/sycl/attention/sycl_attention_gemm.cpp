// The steps of attention's GEMM path around oneMKL's GEMMs (sycl_attention_paths.cpp): the queries packed by KV
// head, the scores' masked softmax into probabilities, the output unpacked.

#include "backend/sycl/attention/sycl_attention.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "backend/sycl/core/sycl_launch.h"

namespace xs::sycl_be {

template <typename CT, typename QT>
void attention_pack_q(sycl::queue& q, const QT* qp, CT* packed, const AttentionShape& s, int64_t t0, int64_t tc) {
    const int64_t d_n = s.head_dim;
    const int64_t group = s.q_heads / s.kv_heads;
    const int64_t hq_n = s.q_heads;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(s.kv_heads * tc * group * d_n)), [=](sycl::id<1> idx) {
        const int64_t i = static_cast<int64_t>(idx[0]);
        const int64_t d = i % d_n;
        const int64_t g = (i / d_n) % group;
        const int64_t tl = (i / (d_n * group)) % tc;
        const int64_t kh = i / (d_n * group * tc);
        packed[i] = static_cast<CT>(static_cast<float>(qp[((t0 + tl) * hq_n + kh * group + g) * d_n + d]));
    });
}

template <typename CT>
void attention_softmax(sycl::queue& q, const float* scores, CT* probs, const AttentionShape& s, int64_t t0, int64_t tc,
                       int64_t k_lo, int64_t keys) {
    const int64_t group = s.q_heads / s.kv_heads;
    const int64_t rows = s.kv_heads * tc * group;
    const int64_t past = s.kv_len - s.tokens;
    const float softcap = s.softcap;
    const int64_t window = s.window;
    const bool causal = s.causal;
    const float* key_bias = s.key_bias;
    const int32_t* groups = s.groups;
    const float* rel = s.rel;
    const int64_t rel_extent = s.rel_extent;
    const float* sink = s.sink;
    const int64_t hq = s.q_heads;
    const bool anchored = s.anchored;
    const int32_t* reach = s.reach;
    constexpr size_t kWg = 256;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const int64_t tl = (r / group) % tc;
        const int64_t pos = past + t0 + tl;
        // the row's query head: rows run KV head, token, head of the KV head's group
        const int64_t head_row = (t0 + tl) * hq + r / (tc * group) * group + r % group;
        // visible keys, relative to k_lo: [lo, hi]
        int64_t lo = 0;
        int64_t hi = keys - 1;
        if (causal) hi = std::min<int64_t>(hi, pos + (reach != nullptr ? reach[2 * (t0 + tl) + 1] : 0) - k_lo);
        if (window > 0 && !anchored) {  // an anchored window is the chunk's keys, every one
            const int64_t back = reach != nullptr ? std::max<int64_t>(window - 1, reach[2 * (t0 + tl)]) : window - 1;
            lo = std::max<int64_t>(lo, pos - back - k_lo);
            if (!causal) hi = std::min<int64_t>(hi, pos + window - 1 - k_lo);  // keys ahead of a causal row: its reach
        }
        const float* sr = scores + r * keys;
        CT* pr = probs + r * keys;
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        auto score = [&](int64_t j) {
            if (groups != nullptr && !group_sees(groups, t0 + tl, k_lo + j)) {
                return -std::numeric_limits<float>::infinity();
            }
            const float v = sr[j];
            float c = softcap > 0.0f ? softcap * sycl::tanh(v / softcap) : v;
            if (rel != nullptr && pos - (k_lo + j) < rel_extent) c += rel[head_row * rel_extent + pos - (k_lo + j)];
            return key_bias != nullptr ? c + key_bias[k_lo + j] : c;
        };
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = lo + lid; j <= hi; j += static_cast<int64_t>(kWg))
            mx = sycl::fmax(mx, score(j));
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        if (sink != nullptr) mx = sycl::fmax(mx, sink[head_row]);
        float sum = 0.0f;
        for (int64_t j = lo + lid; j <= hi; j += static_cast<int64_t>(kWg))
            sum += sycl::exp(score(j) - mx);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (sink != nullptr) sum += sycl::exp(sink[head_row] - mx);  // a logit without a value
        const float inv = 1.0f / sum;
        for (int64_t j = lid; j < keys; j += static_cast<int64_t>(kWg))
            pr[j] = static_cast<CT>(j >= lo && j <= hi ? sycl::exp(score(j) - mx) * inv : 0.0f);
    });
}

void attention_unpack(sycl::queue& q, const float* packed, float* out, const AttentionShape& s, int64_t t0,
                      int64_t tc) {
    const int64_t d_n = s.head_dim;
    const int64_t group = s.q_heads / s.kv_heads;
    const int64_t hq_n = s.q_heads;
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(s.kv_heads * tc * group * d_n)), [=](sycl::id<1> idx) {
        const int64_t i = static_cast<int64_t>(idx[0]);
        const int64_t d = i % d_n;
        const int64_t g = (i / d_n) % group;
        const int64_t tl = (i / (d_n * group)) % tc;
        const int64_t kh = i / (d_n * group * tc);
        out[((t0 + tl) * hq_n + kh * group + g) * d_n + d] = packed[i];
    });
}

template void attention_pack_q<half, float>(sycl::queue&, const float*, half*, const AttentionShape&, int64_t, int64_t);
template void attention_pack_q<float, float>(sycl::queue&, const float*, float*, const AttentionShape&, int64_t,
                                             int64_t);
template void attention_pack_q<half, half>(sycl::queue&, const half*, half*, const AttentionShape&, int64_t, int64_t);
template void attention_pack_q<float, half>(sycl::queue&, const half*, float*, const AttentionShape&, int64_t, int64_t);
template void attention_softmax<half>(sycl::queue&, const float*, half*, const AttentionShape&, int64_t, int64_t,
                                      int64_t, int64_t);
template void attention_softmax<float>(sycl::queue&, const float*, float*, const AttentionShape&, int64_t, int64_t,
                                       int64_t, int64_t);

}  // namespace xs::sycl_be

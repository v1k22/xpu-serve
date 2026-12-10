// Fused block-drafter candidate selector and pairwise dot product (models/drafters/dflash.cpp):
//   dflash_selector  computes scores[i][j][c] = unary[i][c] + sum_d pred[sender(i, j)][d] * hidden[i][d] *
//                    succ[cand[i][c]][d] in one launch from the codebooks directly (f32, f16, q8 or q4), replacing the
//                    concat, two gathers, broadcast products (the materialized [n, k, k, r] tensor), reduce_sum and
//                    add.
//   pair_dot         computes out[i][j][c] = sum_d a[i][j][d] * b[i][c][d] in one launch without materializing
//                    [n, k, k, r] (used by DSpine's last-write refinement).

#include "backend/sycl/head/sycl_head.h"

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

constexpr int64_t kSelectorMaxK = 32;
constexpr int64_t kSelectorMaxSlm = 98304;  // 96 KiB cap (128 KiB SLM on Xe2)

// Cooperative load of one row of `t` (width `r`) across a 16-lane sub-group into `dst` (multiplied by `scale` when
// non-null). The dtype branch sits outside the loop.
inline void load_table_row(const SelectorTable& t, int64_t row, int64_t r, int lane, float* dst, const float* scale) {
    if (t.dtype == DType::F32) {
        const float* src = static_cast<const float*>(t.data) + row * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float v = src[d];
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    if (t.dtype == DType::F16) {
        const half* src = static_cast<const half*>(t.data) + row * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float v = static_cast<float>(src[d]);
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    const QuantWeight& w = t.quant;
    const int64_t groups = r / w.group;
    if (!w.q4) {
        const uint8_t* codes = w.codes + row * r;
        const half* scales = w.scales + row * groups;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float s = static_cast<float>(scales[d / w.group]);
            const float in = w.input_scales != nullptr ? w.input_scales[d] : 1.0f;
            const float v = s * static_cast<float>(static_cast<int8_t>(codes[d])) * in;
            dst[d] = scale != nullptr ? v * scale[d] : v;
        }
        return;
    }
    const uint8_t* codes = w.codes + (row * r) / 2;
    const half* scales = w.scales + row * groups;
    const half* biases = w.biases != nullptr ? w.biases + row * groups : nullptr;
    for (int64_t d = lane; d < r; d += kSubGroup) {
        const int64_t g = d / w.group;
        const float s = static_cast<float>(scales[g]);
        const float in = w.input_scales != nullptr ? w.input_scales[d] : 1.0f;
        const uint8_t byte = codes[d / 2];
        const int code = (d & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
        const float v = biases == nullptr ? s * static_cast<float>(code - 8) * in
                                          : (s * static_cast<float>(code) + static_cast<float>(biases[g])) * in;
        dst[d] = scale != nullptr ? v * scale[d] : v;
    }
}

// One sub-group computes out_row[0..k-1] = dot(a_row, b_mat[c]) + bias[c] (bias optional) from SLM rows of width `r`.
inline void dot_rows(const sycl::sub_group& sg, int lane, const float* a_row, const float* b_mat, const float* bias,
                     float* out_row, int64_t k, int64_t r) {
    int64_t c = 0;
    for (; c + 4 <= k; c += 4) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const float* b0 = b_mat + (c + 0) * r;
        const float* b1 = b_mat + (c + 1) * r;
        const float* b2 = b_mat + (c + 2) * r;
        const float* b3 = b_mat + (c + 3) * r;
        for (int64_t d = lane; d < r; d += kSubGroup) {
            const float a = a_row[d];
            acc0 += a * b0[d];
            acc1 += a * b1[d];
            acc2 += a * b2[d];
            acc3 += a * b3[d];
        }
        const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
        const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
        const float s2 = sycl::reduce_over_group(sg, acc2, sycl::plus<float>());
        const float s3 = sycl::reduce_over_group(sg, acc3, sycl::plus<float>());
        if (lane == 0) {
            out_row[c + 0] = bias != nullptr ? s0 + bias[c + 0] : s0;
            out_row[c + 1] = bias != nullptr ? s1 + bias[c + 1] : s1;
            out_row[c + 2] = bias != nullptr ? s2 + bias[c + 2] : s2;
            out_row[c + 3] = bias != nullptr ? s3 + bias[c + 3] : s3;
        }
    }
    for (; c < k; ++c) {
        float acc = 0.0f;
        const float* bc = b_mat + c * r;
        for (int64_t d = lane; d < r; d += kSubGroup) acc += a_row[d] * bc[d];
        const float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out_row[c] = bias != nullptr ? s + bias[c] : s;
    }
}

}  // namespace

bool dflash_selector_fits(int64_t k, int64_t r, int64_t local_bytes) {
    if (k < 1 || k > kSelectorMaxK || r < 1) return false;
    const int64_t slm = 2 * k * r * static_cast<int64_t>(sizeof(float));
    return slm <= std::min(local_bytes, kSelectorMaxSlm);
}

void dflash_selector(sycl::queue& q, const float* unary, const int32_t* cand, const int32_t* anchor,
                     const float* hidden, const SelectorTable& pred, const SelectorTable& succ, float* scores,
                     int64_t n, int64_t k, int64_t r) {
    XS_CHECK(n >= 1 && k >= 1 && k <= kSelectorMaxK && r >= 1, "dflash_selector: bad shape n=", n, " k=", k, " r=", r);
    const size_t wg = static_cast<size_t>(k * kSubGroup);
    const size_t slm_floats = static_cast<size_t>(2 * k * r);
    const SelectorTable p_tbl = pred;
    const SelectorTable s_tbl = succ;
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(n) * wg, wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const auto j = static_cast<int64_t>(sg.get_group_linear_id());
            const auto i = static_cast<int64_t>(it.get_group(0));
            float* pred_s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* succ_s = pred_s + k * r;
            const int32_t sender_id = i == 0 ? anchor[j] : cand[(i - 1) * k + j];
            const int32_t cand_id = cand[i * k + j];
            load_table_row(p_tbl, sender_id, r, lane, pred_s + j * r, nullptr);
            load_table_row(s_tbl, cand_id, r, lane, succ_s + j * r, hidden + i * r);
            sycl::group_barrier(it.get_group());
            dot_rows(sg, lane, pred_s + j * r, succ_s, unary + i * k, scores + (i * k + j) * k, k, r);
        });
    });
}

bool pair_dot_fits(int64_t k, int64_t r, int64_t local_bytes) { return dflash_selector_fits(k, r, local_bytes); }

void pair_dot(sycl::queue& q, const float* a, const float* b, float* out, int64_t n, int64_t k, int64_t r) {
    XS_CHECK(n >= 1 && k >= 1 && k <= kSelectorMaxK && r >= 1, "pair_dot: bad shape n=", n, " k=", k, " r=", r);
    const size_t wg = static_cast<size_t>(k * kSubGroup);
    const size_t slm_floats = static_cast<size_t>(2 * k * r);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(n) * wg, wg),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const auto j = static_cast<int64_t>(sg.get_group_linear_id());
            const auto i = static_cast<int64_t>(it.get_group(0));
            float* a_s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
            float* b_s = a_s + k * r;
            const float* a_src = a + (i * k + j) * r;
            const float* b_src = b + (i * k + j) * r;
            for (int64_t d = lane; d < r; d += kSubGroup) {
                a_s[j * r + d] = a_src[d];
                b_s[j * r + d] = b_src[d];
            }
            sycl::group_barrier(it.get_group());
            dot_rows(sg, lane, a_s + j * r, b_s, nullptr, out + (i * k + j) * k, k, r);
        });
    });
}

namespace {

template <QuantCode QC, bool AWQ>
void gather_dot_quant_t(sycl::queue& q, const float* x, const QuantWeight& w, const int32_t* ids, float* out,
                        int64_t m, int64_t s, int64_t k) {
    using Shape = QuantGemvShape<quant_nibbles(QC), 1, AWQ>;
    constexpr int R = Shape::kRows;
    const int64_t units = ceil_div(s, R);
    const int64_t wgs = ceil_div(units, kQSgPerWg);
    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(wgs * kQSgPerWg * kSubGroup)},
                                           {1, static_cast<size_t>(kQSgPerWg * kSubGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int64_t c0 = (static_cast<int64_t>(it.get_group(1)) * kQSgPerWg + sg.get_group_linear_id()) * R;
        if (c0 >= s) return;
        int64_t rows[R];
        for (int r = 0; r < R; ++r) rows[r] = ids[mm * s + sycl::min<int64_t>(c0 + r, s - 1)];
        const float* xs[1] = {x + mm * k};
        float acc[R][1] = {};
        quant_rows_dot<QC, AWQ, 1, R, Shape::kBytes>(w, rows, xs, lane, k, 0, k, acc);
        for (int r = 0; r < R; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && c0 + r < s) out[mm * s + c0 + r] = sum;
        }
    });
}

template <typename T>
void gather_dot_float_t(sycl::queue& q, const float* x, const T* w, const int32_t* ids, float* out, int64_t m,
                        int64_t s, int64_t k) {
    const int64_t wgs = ceil_div(s, kQSgPerWg);
    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(m), static_cast<size_t>(wgs * kQSgPerWg * kSubGroup)},
                                           {1, static_cast<size_t>(kQSgPerWg * kSubGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const auto mm = static_cast<int64_t>(it.get_group(0));
        const int64_t c = static_cast<int64_t>(it.get_group(1)) * kQSgPerWg + sg.get_group_linear_id();
        if (c >= s) return;
        const float* xr = x + mm * k;
        const T* wr = w + static_cast<int64_t>(ids[mm * s + c]) * k;
        float acc = 0.0f;
        for (int64_t d = lane; d < k; d += kSubGroup) acc += xr[d] * static_cast<float>(wr[d]);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[mm * s + c] = sum;
    });
}

}  // namespace

void gather_dot(sycl::queue& q, const float* x, const SelectorTable& w, const int32_t* ids, float* out, int64_t m,
                int64_t s, int64_t k) {
    XS_CHECK(m >= 1 && s >= 1 && k >= 1, "gather_dot: bad shape m=", m, " s=", s, " k=", k);
    if (w.dtype == DType::F32) {
        gather_dot_float_t<float>(q, x, static_cast<const float*>(w.data), ids, out, m, s, k);
        return;
    }
    if (w.dtype == DType::F16) {
        gather_dot_float_t<half>(q, x, static_cast<const half*>(w.data), ids, out, m, s, k);
        return;
    }
    const QuantWeight& qw = w.quant;
    XS_CHECK(qw.block == nullptr && k % 32 == 0 && qw.group >= 32 && k % qw.group == 0,
             "gather_dot: unsupported quantized weight group=", qw.group, " k=", k);
    const bool awq = qw.input_scales != nullptr;
    if (!qw.q4) {
        awq ? gather_dot_quant_t<QuantCode::Q8, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q8, false>(q, x, qw, ids, out, m, s, k);
    } else if (qw.biases != nullptr) {
        awq ? gather_dot_quant_t<QuantCode::Q4, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q4, false>(q, x, qw, ids, out, m, s, k);
    } else {
        awq ? gather_dot_quant_t<QuantCode::Q4Sym, true>(q, x, qw, ids, out, m, s, k)
            : gather_dot_quant_t<QuantCode::Q4Sym, false>(q, x, qw, ids, out, m, s, k);
    }
}

}  // namespace xs::sycl_be

// GEMVs: up to kGemvMaxRows rows of x times a weight read once, f16 or f32 (gemv) or a pack's q8 / q4 (gemv_quant;
// several weights of one x in a launch, gemv_quant_parts; a gated MLP's gate and up with act(gate) * up in one,
// gemv_quant_glu). A GGUF block format's weight goes to its own kernels.

#include "backend/sycl/gemm/sycl_gemm.h"

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/core/sycl_unary.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

template <typename W, int M, bool Vec, int KS>
struct GemvDenseKernel {
    static constexpr int kSets = kGemvSgPerWg / KS;
    const float* x;
    const W* w;
    float* y;
    int64_t n, k;
    sycl::local_accessor<float, 1> partial;

    auto get(syclex::properties_tag) const {
        if constexpr (M == 1) {
            return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSubGroup>};
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int set = sgid / KS;
        const int slice = sgid % KS;
        const int64_t row0 = (static_cast<int64_t>(it.get_group(0)) * kSets + set) * kGemvRows;
        int64_t rows[kGemvRows];
        for (int r = 0; r < kGemvRows; ++r)
            rows[r] = std::min<int64_t>(row0 + r, n - 1);
        float acc[kGemvRows][M];
        for (int r = 0; r < kGemvRows; ++r)
            for (int mm = 0; mm < M; ++mm)
                acc[r][mm] = 0.0f;
        const int64_t first = static_cast<int64_t>(slice) * kSubGroup + lane;  // this lane's first chunk
        if constexpr (Vec) {
            for (int64_t k0 = first * 8; k0 < k; k0 += KS * kSubGroup * 8) {
                sycl::vec<float, 8> wf[kGemvRows];
                for (int r = 0; r < kGemvRows; ++r) {
                    const auto wv = *reinterpret_cast<const sycl::vec<W, 8>*>(w + rows[r] * k + k0);
                    wf[r] = wv.template convert<float>();
                }
                for (int mm = 0; mm < M; ++mm) {
                    const sycl::vec<float, 8> xv = *reinterpret_cast<const sycl::vec<float, 8>*>(x + mm * k + k0);
                    for (int r = 0; r < kGemvRows; ++r) {
                        const sycl::vec<float, 8> p = wf[r] * xv;
                        acc[r][mm] += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                    }
                }
            }
        } else {
            for (int64_t kk = first; kk < k; kk += KS * kSubGroup) {
                for (int r = 0; r < kGemvRows; ++r) {
                    const float wv = static_cast<float>(w[rows[r] * k + kk]);
                    for (int mm = 0; mm < M; ++mm)
                        acc[r][mm] += wv * x[mm * k + kk];
                }
            }
        }
        for (int r = 0; r < kGemvRows; ++r) {
            for (int mm = 0; mm < M; ++mm) {
                const float sum = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                if constexpr (KS == 1) {
                    if (lane == 0 && row0 + r < n) y[mm * n + row0 + r] = sum;
                } else if (lane == 0) {
                    partial[(sgid * kGemvRows + r) * M + mm] = sum;
                }
            }
        }
        if constexpr (KS > 1) {
            sycl::group_barrier(it.get_group());
            if (slice == 0 && lane < kGemvRows * M) {
                const int r = lane / M;
                const int mm = lane % M;
                float sum = 0.0f;
                for (int j = 0; j < KS; ++j)
                    sum += partial[((set * KS + j) * kGemvRows + r) * M + mm];
                if (row0 + r < n) y[mm * n + row0 + r] = sum;
            }
        }
    }
};

template <typename W, int M, bool Vec, int KS>
void gemv_t(sycl::queue& q, const float* x, const W* w, float* y, int64_t n, int64_t k) {
    constexpr int kSets = kGemvSgPerWg / KS;
    constexpr int64_t kRowsPerWg = kSets * kGemvRows;
    const int64_t wgs = ceil_div(n, kRowsPerWg);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(KS > 1 ? kGemvSgPerWg * kGemvRows * M : 1), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs * kGemvSgPerWg * kSubGroup),
                                               kGemvSgPerWg * kSubGroup),
                          GemvDenseKernel<W, M, Vec, KS>{x, w, y, n, k, partial});
    });
}

// The parts of a GEMV launch and where each one's work-groups start (a work-group's rows lie in one part).
struct QuantParts {
    QuantWeight w[kQuantGemvParts];
    float* y[kQuantGemvParts];
    int64_t n[kQuantGemvParts];
    int64_t wg_begin[kQuantGemvParts + 1];
    int count = 0;
};

// Under kQuantSplitRows rows in all a work-group takes R rows, its sub-groups split K (in whole strides of the lanes)
// and add up in local memory, as gemv_t does. At M = 1 the kernel asks for 128 registers a thread (higher occupancy
// and no register-file switch beside adjacent 128-register ops).
template <QuantCode QC, bool AWQ, int M, int R, int CB>
struct GemvQuantKernel {
    const float* x;
    QuantParts parts;
    int64_t k, k_slice;
    bool split;
    sycl::local_accessor<float, 1> partial;

    auto get(syclex::properties_tag) const {
        if constexpr (M == 1) {
            return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
        } else {
            return syclex::properties{syclex::sub_group_size<kSubGroup>};
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        int part = 0;  // uniform across the work-group; selected without indexing the argument arrays
        for (int j = 1; j < kQuantGemvParts; ++j)
            part += j < parts.count && wg >= parts.wg_begin[j] ? 1 : 0;
        QuantWeight w = parts.w[0];
        float* y = parts.y[0];
        int64_t n = parts.n[0];
        int64_t begin = 0;
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (part == j) {
                w = parts.w[j];
                y = parts.y[j];
                n = parts.n[j];
                begin = parts.wg_begin[j];
            }
        }
        const int64_t row0 = split ? (wg - begin) * R : ((wg - begin) * kQSgPerWg + sgid) * R;
        const int64_t k_lo = split ? std::min(k, sgid * k_slice) : 0;
        const int64_t k_hi = std::min(k, k_lo + k_slice);
        int64_t rows[R];
        for (int r = 0; r < R; ++r)
            rows[r] = std::min<int64_t>(row0 + r, n - 1);
        const float* xs[M];
        for (int mm = 0; mm < M; ++mm)
            xs[mm] = x + mm * k;
        float acc[R][M] = {};
        quant_rows_dot<QC, AWQ, M, R, CB>(w, rows, xs, lane, k, k_lo, k_hi, acc);
        for (int r = 0; r < R; ++r) {
            for (int mm = 0; mm < M; ++mm) {
                const float sum = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                if (lane != 0) continue;
                if (split) {
                    partial[(sgid * R + r) * M + mm] = sum;
                } else if (row0 + r < n) {
                    y[mm * n + row0 + r] = sum;
                }
            }
        }
        if (split) {
            sycl::group_barrier(it.get_group());
            if (sgid == 0 && lane < R * M) {  // a lane per (row, input): R * M <= 16
                const int r = lane / M;
                const int mm = lane % M;
                float sum = 0.0f;
                for (int j = 0; j < kQSgPerWg; ++j)
                    sum += partial[(j * R + r) * M + mm];
                if (row0 + r < n) y[mm * n + row0 + r] = sum;
            }
        }
    }
};

// Single-row unsplit GEMV (no local memory, no barrier, 128 registers): a single weight (lm_head, out_proj) avoids
// the QuantParts array and its selection loop, keeping maximum occupancy on integrated GPUs.
template <QuantCode QC, bool AWQ, int R, int CB>
struct GemvQuantSingle1Kernel {
    const float* x;
    QuantWeight w;
    float* y;
    int64_t n, k;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t row0 = (static_cast<int64_t>(it.get_group(0)) * kQSgPerWg + sgid) * R;
        int64_t rows[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) rows[r] = std::min<int64_t>(row0 + r, n - 1);
        const float* const xs[1] = {x};
        float acc[R][1] = {};
        quant_rows_dot<QC, AWQ, 1, R, CB>(w, rows, xs, lane, k, 0, k, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && row0 + r < n) y[row0 + r] = sum;
        }
    }
};

template <QuantCode QC, bool AWQ, int R, int CB>
struct GemvQuantParts1Kernel {
    const float* x;
    QuantParts parts;
    int64_t k;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSubGroup>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        int part = 0;
        for (int j = 1; j < kQuantGemvParts; ++j)
            part += j < parts.count && wg >= parts.wg_begin[j] ? 1 : 0;
        QuantWeight w = parts.w[0];
        float* y = parts.y[0];
        int64_t n = parts.n[0];
        int64_t begin = 0;
        for (int j = 1; j < kQuantGemvParts; ++j) {
            if (part == j) {
                w = parts.w[j];
                y = parts.y[j];
                n = parts.n[j];
                begin = parts.wg_begin[j];
            }
        }
        const int64_t row0 = ((wg - begin) * kQSgPerWg + sgid) * R;
        int64_t rows[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) rows[r] = std::min<int64_t>(row0 + r, n - 1);
        const float* const xs[1] = {x};
        float acc[R][1] = {};
        quant_rows_dot<QC, AWQ, 1, R, CB>(w, rows, xs, lane, k, 0, k, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && row0 + r < n) y[row0 + r] = sum;
        }
    }
};

template <QuantCode QC, bool AWQ, int M>
void gemv_quant_t(sycl::queue& q, const float* x, QuantParts parts, int64_t k) {
    using Shape = QuantGemvShape<quant_nibbles(QC), M, AWQ>;
    constexpr int R = Shape::kRows;
    constexpr int kStride = kSubGroup * (quant_nibbles(QC) ? 2 : 1) * Shape::kBytes;
    int64_t rows = 0;
    for (int j = 0; j < parts.count; ++j)
        rows += parts.n[j];
    const bool split = rows < kQuantSplitRows && k >= 2 * kQSgPerWg * kStride;
    const int64_t wg_rows = split ? R : kQSgPerWg * R;
    const int64_t k_slice = split ? ceil_div(ceil_div(k, kQSgPerWg), kStride) * kStride : k;
    for (int j = 0; j < kQuantGemvParts; ++j)
        parts.wg_begin[j + 1] = parts.wg_begin[j] + (j < parts.count ? ceil_div(parts.n[j], wg_rows) : 0);
    const int64_t wgs = parts.wg_begin[parts.count];
    constexpr size_t local = kQSgPerWg * kSubGroup;
    if constexpr (M == 1) {
        if (!split) {
            if (parts.count == 1) {
                syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                                  GemvQuantSingle1Kernel<QC, AWQ, R, Shape::kBytes>{x, parts.w[0], parts.y[0],
                                                                                    parts.n[0], k});
            } else {
                syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                                  GemvQuantParts1Kernel<QC, AWQ, R, Shape::kBytes>{x, parts, k});
            }
            return;
        }
    }
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(split ? kQSgPerWg * R * M : 1), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs) * local, local),
                          GemvQuantKernel<QC, AWQ, M, R, Shape::kBytes>{x, parts, k, k_slice, split, partial});
    });
}

template <QuantCode QC, bool AWQ>
void gemv_quant_q(sycl::queue& q, const float* x, const QuantParts& parts, int64_t m, int64_t k) {
    switch (m) {
        case 1: return gemv_quant_t<QC, AWQ, 1>(q, x, parts, k);
        case 2: return gemv_quant_t<QC, AWQ, 2>(q, x, parts, k);
        case 3: return gemv_quant_t<QC, AWQ, 3>(q, x, parts, k);
        case 4: return gemv_quant_t<QC, AWQ, 4>(q, x, parts, k);
        case 5: return gemv_quant_t<QC, AWQ, 5>(q, x, parts, k);
        case 6: return gemv_quant_t<QC, AWQ, 6>(q, x, parts, k);
        case 7: return gemv_quant_t<QC, AWQ, 7>(q, x, parts, k);
        default: return gemv_quant_t<QC, AWQ, 8>(q, x, parts, k);
    }
}

inline float glu_act(UnaryOp op, float g) {
    switch (op) {
        case UnaryOp::Silu: return apply_unary<UnaryOp::Silu>(g, 0.0f, 0.0f);
        case UnaryOp::GeluTanh: return apply_unary<UnaryOp::GeluTanh>(g, 0.0f, 0.0f);
        default: return apply_unary<UnaryOp::Sigmoid>(g, 0.0f, 0.0f);
    }
}

// The GLU on the GEMV (gemv_quant_glu): a sub-group per feature reads its gate row and its up row as two of the rows
// gemv_quant_t's sub-groups take, with its chunks, sums and split of K at the same rows in all (2 N), so g and u are
// the bits the parts launch gives them, and act(g) * u act_mul's. (No AWQ input scales: gate and up may carry their
// own.)
template <QuantCode QC, int M>
void gemv_quant_glu_t(sycl::queue& q, const float* x, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act,
                      float* y, int64_t n, int64_t k) {
    using Shape = QuantGemvShape<quant_nibbles(QC), M, false>;
    constexpr int kStride = kSubGroup * (quant_nibbles(QC) ? 2 : 1) * Shape::kBytes;
    const bool split = 2 * n < kQuantSplitRows && k >= 2 * kQSgPerWg * kStride;
    const int64_t wg_features = split ? 1 : kQSgPerWg;
    const int64_t k_slice = split ? ceil_div(ceil_div(k, kQSgPerWg), kStride) * kStride : k;
    const int64_t wgs = ceil_div(n, wg_features);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(split ? kQSgPerWg * 2 * M : 1), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(wgs * kQSgPerWg * kSubGroup),
                                               kQSgPerWg * kSubGroup),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const auto wgi = static_cast<int64_t>(it.get_group(0));
            const int64_t f = split ? wgi : wgi * kQSgPerWg + sgid;
            const int64_t k_lo = split ? std::min(k, sgid * k_slice) : 0;
            const int64_t k_hi = std::min(k, k_lo + k_slice);
            const int64_t row = std::min<int64_t>(f, n - 1);
            const int64_t rows[2] = {row, row};
            const float* xs[M];
            for (int mm = 0; mm < M; ++mm)
                xs[mm] = x + mm * k;
            float acc[2][M] = {};
            const auto weight_of = [&](int r) -> const QuantWeight& { return r == 0 ? wg : wu; };
            quant_rows_dot_of<QC, false, M, 2, Shape::kBytes>(weight_of, rows, xs, lane, k, k_lo, k_hi, acc);
            for (int mm = 0; mm < M; ++mm) {
                const float g = sycl::reduce_over_group(sg, acc[0][mm], sycl::plus<float>());
                const float u = sycl::reduce_over_group(sg, acc[1][mm], sycl::plus<float>());
                if (lane != 0) continue;
                if (split) {
                    partial[(sgid * 2) * M + mm] = g;
                    partial[(sgid * 2 + 1) * M + mm] = u;
                } else if (f < n) {
                    y[mm * n + f] = glu_act(act, g) * u;
                }
            }
            if (split) {
                sycl::group_barrier(it.get_group());
                if (sgid == 0 && lane < M) {
                    float g = 0.0f;
                    float u = 0.0f;
                    for (int j = 0; j < kQSgPerWg; ++j) {
                        g += partial[(j * 2) * M + lane];
                        u += partial[(j * 2 + 1) * M + lane];
                    }
                    y[lane * n + f] = glu_act(act, g) * u;
                }
            }
        });
    });
}

template <typename W, int M>
void gemv_m(sycl::queue& q, const float* x, const W* w, float* y, int64_t n, int64_t k) {
    const bool vec = k % 8 == 0 && reinterpret_cast<uintptr_t>(x) % 32 == 0 &&
                     reinterpret_cast<uintptr_t>(w) % (8 * sizeof(W)) == 0;
    // Under a few hundred rows the sub-groups would not fill the device: split K over a work-group's eight.
    const bool split = n < 512 && k >= 8 * kSubGroup * 8;
    if (vec) {
        split ? gemv_t<W, M, true, 8>(q, x, w, y, n, k) : gemv_t<W, M, true, 1>(q, x, w, y, n, k);
    } else {
        split ? gemv_t<W, M, false, 8>(q, x, w, y, n, k) : gemv_t<W, M, false, 1>(q, x, w, y, n, k);
    }
}

}  // namespace

template <typename W>
void gemv(sycl::queue& q, const float* x, const W* w, float* y, int64_t m, int64_t n, int64_t k) {
    switch (m) {
        case 1: return gemv_m<W, 1>(q, x, w, y, n, k);
        case 2: return gemv_m<W, 2>(q, x, w, y, n, k);
        case 3: return gemv_m<W, 3>(q, x, w, y, n, k);
        case 4: return gemv_m<W, 4>(q, x, w, y, n, k);
        case 5: return gemv_m<W, 5>(q, x, w, y, n, k);
        case 6: return gemv_m<W, 6>(q, x, w, y, n, k);
        case 7: return gemv_m<W, 7>(q, x, w, y, n, k);
        default: return gemv_m<W, 8>(q, x, w, y, n, k);
    }
}

bool quant_gemv_parts_match(const QuantWeight& a, const QuantWeight& b) {
    return a.block == nullptr && b.block == nullptr && quant_code(a) == quant_code(b) &&
           (a.input_scales == nullptr) == (b.input_scales == nullptr);
}

void gemv_quant_parts(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k) {
    XS_CHECK(count >= 1 && count <= kQuantGemvParts, "gemv_quant_parts: ", count, " parts");
    QuantParts qp;
    qp.count = count;
    qp.wg_begin[0] = 0;
    for (int j = 0; j < kQuantGemvParts; ++j) {
        const QuantGemvPart& part = parts[std::min(j, count - 1)];  // unused slots repeat the last part
        XS_CHECK(quant_gemv_parts_match(part.w, parts[0].w), "gemv_quant_parts: parts differ in format");
        qp.w[j] = part.w;
        qp.y[j] = part.y;
        qp.n[j] = part.n;
    }
    quant_dispatch(parts[0].w, [&]<QuantCode QC, bool AWQ>() { gemv_quant_q<QC, AWQ>(q, x, qp, m, k); });
}

bool gemv_quant_glu_fits(const QuantWeight& wg, const QuantWeight& wu) {
    return wg.block == nullptr && quant_gemv_parts_match(wg, wu) && wg.input_scales == nullptr &&
           wg.group == wu.group;
}

void gemv_quant_glu(sycl::queue& q, const float* x, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act,
                    float* y, int64_t m, int64_t n, int64_t k) {
    XS_CHECK(m >= 1 && m <= kGemvMaxRows && gemv_quant_glu_fits(wg, wu), "gemv_quant_glu: [", n, ", ", k, "] at ", m,
             " rows");
    const auto run = [&]<QuantCode QC>() {
        switch (m) {
            case 1: return gemv_quant_glu_t<QC, 1>(q, x, wg, wu, act, y, n, k);
            case 2: return gemv_quant_glu_t<QC, 2>(q, x, wg, wu, act, y, n, k);
            case 3: return gemv_quant_glu_t<QC, 3>(q, x, wg, wu, act, y, n, k);
            case 4: return gemv_quant_glu_t<QC, 4>(q, x, wg, wu, act, y, n, k);
            case 5: return gemv_quant_glu_t<QC, 5>(q, x, wg, wu, act, y, n, k);
            case 6: return gemv_quant_glu_t<QC, 6>(q, x, wg, wu, act, y, n, k);
            case 7: return gemv_quant_glu_t<QC, 7>(q, x, wg, wu, act, y, n, k);
            default: return gemv_quant_glu_t<QC, 8>(q, x, wg, wu, act, y, n, k);
        }
    };
    switch (quant_code(wg)) {
        case QuantCode::Q8: return run.template operator()<QuantCode::Q8>();
        case QuantCode::Q4: return run.template operator()<QuantCode::Q4>();
        case QuantCode::Q4Sym: return run.template operator()<QuantCode::Q4Sym>();
    }
}

void gemv_quant(sycl::queue& q, const float* x, const QuantWeight& w, float* y, int64_t m, int64_t n, int64_t k) {
    if (w.block != nullptr) return gemv_block(q, x, *w.block, y, m, n, k);
    const QuantGemvPart part{w, y, n};
    gemv_quant_parts(q, x, &part, 1, m, k);
}

template void gemv<half>(sycl::queue&, const float*, const half*, float*, int64_t, int64_t, int64_t);
template void gemv<float>(sycl::queue&, const float*, const float*, float*, int64_t, int64_t, int64_t);

}  // namespace xs::sycl_be

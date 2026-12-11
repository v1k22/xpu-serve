#include "backend/sycl/gemm/sycl_matmul.h"

#include <algorithm>
#include <type_traits>
#include <vector>

#include <oneapi/mkl/blas.hpp>

#include "backend/sycl/core/sycl_onemkl.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace blas = oneapi::mkl::blas::row_major;
using oneapi::mkl::transpose;

}  // namespace

template <typename W>
void matmul(sycl::queue& q, Scratch& scratch, const float* x, const W* w, float* y, int64_t m, int64_t n, int64_t k) {
    if (m <= kGemvMaxRows) {
        gemv(q, x, w, y, m, n, k);
        return;
    }
    if constexpr (std::is_same_v<W, half>) {
        auto* xh = static_cast<half*>(scratch.get(static_cast<size_t>(m * k) * sizeof(half)));
        to_half(q, x, xh, m * k);
        ordered(q, [&](const std::vector<sycl::event>& deps) {
            return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, xh, k, w, k, 0.0f, y, n, deps);
        });
    } else {
        ordered(q, [&](const std::vector<sycl::event>& deps) {
            return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, x, k, w, k, 0.0f, y, n, deps);
        });
    }
}

template <typename X>
void matmul_accumulate(sycl::queue& q, Scratch& scratch, const X* x, const half* w, float* y, int64_t m, int64_t n,
                       int64_t k) {
    const half* xh = nullptr;
    if constexpr (std::is_same_v<X, half>) {
        xh = x;
    } else {
        auto* t = static_cast<half*>(scratch.get(static_cast<size_t>(m * k) * sizeof(half)));
        to_half(q, x, t, m * k);
        xh = t;
    }
    ordered(q, [&](const std::vector<sycl::event>& deps) {
        return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, xh, k, w, k, 1.0f, y, n, deps);
    });
}

template void matmul_accumulate<float>(sycl::queue&, Scratch&, const float*, const half*, float*, int64_t, int64_t,
                                       int64_t);
template void matmul_accumulate<half>(sycl::queue&, Scratch&, const half*, const half*, float*, int64_t, int64_t,
                                      int64_t);

void matmul_half_x(sycl::queue& q, const half* x, const half* w, float* y, int64_t m, int64_t n, int64_t k) {
    ordered(q, [&](const std::vector<sycl::event>& deps) {
        return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, x, k, w, k, 0.0f, y, n, deps);
    });
}

template <typename X>
void matmul_half_y(sycl::queue& q, Scratch& scratch, const X* x, const half* w, half* y, int64_t m, int64_t n,
                   int64_t k) {
    const half* xh = nullptr;
    if constexpr (std::is_same_v<X, half>) {
        xh = x;
    } else {
        auto* conv = static_cast<half*>(scratch.get(static_cast<size_t>(m * k) * sizeof(half)));
        to_half(q, x, conv, m * k);
        xh = conv;
    }
    ordered(q, [&](const std::vector<sycl::event>& deps) {
        return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, half(1.0f), xh, k, w, k, half(0.0f), y, n,
                          deps);
    });
}

template void matmul_half_y<float>(sycl::queue&, Scratch&, const float*, const half*, half*, int64_t, int64_t, int64_t);
template void matmul_half_y<half>(sycl::queue&, Scratch&, const half*, const half*, half*, int64_t, int64_t, int64_t);

namespace {

// Past 16 rows (four chains a widened tile) the matrix-engine GEMV beats quant_gemm on large weights, and at g32 /
// g64 (a scale and bias to apply per 32 or 64 columns and row, the epilogue as costly as the widening) only on the
// largest: on the Arc Pro B60 at 24 and 32 rows, g32 17408 x 5120 and 5120 x 17408 0.82 to 0.94 of quant_gemm's time,
// 2048 x 2048 to 8192 x 2048 1.0 to 1.2 (so they keep quant_gemm); g128 0.76 to 0.88 from 2048 x 4096 on, 1.0 on
// 2048 x 2048. The same bounds hold for a GLU launch (gemv_quant_xmx_glu): 2 x 512 x 2048 took 1.5 times quant_gemm's
// parts and act_mul there.
constexpr int64_t kXmxManyRowsFrom = int64_t{8} << 20;        // weight elements (N x K over the parts), g128
constexpr int64_t kXmxManyRowsSmallGroupFrom = int64_t{16} << 20;  // g32, g64, at K of at least kXmxManyRowsSmallGroupK
constexpr int64_t kXmxManyRowsSmallGroupK = 2560;

template <typename Y>
bool xmx_gemv_rows(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan) {
    const int64_t from = parts[0].w.q4 ? plan.xmx_gemv_rows : plan.xmx_q8_rows;
    const int64_t to = std::min(plan.xmx_max_rows, parts[0].w.q4 ? kXmxMaxRows : kXmxQ8MaxRows);
    if (plan.f32 || from <= 0 || m < from || m > to || !gemv_quant_xmx_fits(parts, count, k)) return false;
    int64_t rows = 0;
    for (int j = 0; j < count; ++j)
        rows += parts[j].n;
    if (m > 2 * kGemvMaxRows) {
        if (parts[0].w.group >= 128) return rows * k >= kXmxManyRowsFrom;
        return rows * k >= kXmxManyRowsSmallGroupFrom && k >= kXmxManyRowsSmallGroupK;
    }
    // Up to the GEMV's rows, few output rows give the matrix-engine kernel few work-groups, where the GEMV splits K
    // between its sub-groups (kQuantSplitRows) and stays ahead. gemv=xmx, from one row, takes it wherever it fits.
    return m > kGemvMaxRows || rows >= kQuantSplitRows || from == 1;
}

}  // namespace

template <typename Y>
bool xmx_gemv(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan) {
    return xmx_gemv_rows(m, parts, count, k, plan);
}

template bool xmx_gemv<float>(int64_t, const QuantPart<float>*, int, int64_t, const QuantMatmulPlan&);
template bool xmx_gemv<half>(int64_t, const QuantPart<half>*, int, int64_t, const QuantMatmulPlan&);

GluPath glu_path(int64_t m, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, int64_t n, int64_t k,
                 const QuantMatmulPlan& plan) {
    if (wg.block != nullptr || wu.block != nullptr || !quant_gemv_parts_match(wg, wu) ||
        (act != UnaryOp::Silu && act != UnaryOp::GeluTanh && act != UnaryOp::Sigmoid))
        return GluPath::None;
    const QuantGemvPart parts[2] = {{wg, nullptr, n}, {wu, nullptr, n}};
    if (xmx_gemv_rows(m, parts, 2, k, plan) && gemv_quant_xmx_glu_fits(wg, wu, act, n, k)) return GluPath::Xmx;
    return m <= kGemvMaxRows && gemv_quant_glu_fits(wg, wu) ? GluPath::Vector : GluPath::None;
}

QuantPath quant_path(int64_t m, int64_t n, int64_t k, const QuantWeight& w, const QuantMatmulPlan& plan) {
    if (w.block != nullptr) {
        const bool fits = !plan.f32 && gemv_block_xmx_fits(*w.block, k);
        if (m > kGemvMaxRows) return fits && m <= plan.few_rows ? QuantPath::FewRows : QuantPath::Dequant;
        return fits && plan.xmx_block_rows > 0 && m >= plan.xmx_block_rows ? QuantPath::GemvXmx : QuantPath::Gemv;
    }
    const QuantGemvPart part{w, nullptr, n};
    if (xmx_gemv(m, &part, 1, k, plan)) return QuantPath::GemvXmx;
    if (m <= kGemvMaxRows) return QuantPath::Gemv;
    if (plan.f32) return QuantPath::Dequant;
    if (m <= plan.few_rows && quant_gemm_fits(m, n, k, w)) return QuantPath::FewRows;
    if (plan.w4a8 && w4a8_gemm_fits(m, n, k, w)) return QuantPath::W4A8;
    const int64_t tiled = k >= kTiledLongK ? std::max(plan.tiled_rows, plan.tiled_rows_long_k) : plan.tiled_rows;
    if (m <= tiled && quant_gemm_tiled_fits(m, n, k, w)) return QuantPath::Tiled;
    return QuantPath::Dequant;
}

template <typename X, typename Y>
void matmul_quant(sycl::queue& q, Scratch& scratch, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n,
                  int64_t k, const QuantMatmulPlan& plan, bool add) {
    constexpr bool kHalfX = std::is_same_v<X, half>;
    constexpr bool kHalfY = std::is_same_v<Y, half>;
    QuantPath path = quant_path(m, n, k, w, plan);
    XS_CHECK(!add || !kHalfY, "sycl matmul_quant: adding into an f16 y");
    if (path == QuantPath::GemvXmx && w.block == nullptr) {  // any x and y (from kGemvMaxRows + 1 rows on)
        const QuantPart<Y> part{w, y, n};
        gemv_quant_xmx(q, x, &part, 1, m, k, plan.xmx(), scratch.get(gemv_quant_xmx_scratch(w, 1, m, k)), add);
        return;
    }
    const bool gemv = path == QuantPath::Gemv || path == QuantPath::GemvXmx;
    XS_CHECK(!gemv || (!kHalfX && !kHalfY && !add), "sycl matmul_quant: the GEMVs take f32 x and y");
    if (gemv) {
        if constexpr (!kHalfX && !kHalfY) {
            if (path == QuantPath::GemvXmx) {
                gemv_block_xmx(q, x, *w.block, y, m, n, k, plan.compute_units,
                               scratch.get(gemv_block_xmx_scratch(m, k)));
            } else {
                if (reinterpret_cast<uintptr_t>(x) % 16 != 0) {  // the GEMV loads x in float4s
                    auto* aligned = static_cast<float*>(scratch.get(static_cast<size_t>(m * k) * sizeof(float)));
                    q.memcpy(aligned, x, static_cast<size_t>(m * k) * sizeof(float));
                    x = aligned;
                }
                gemv_quant(q, x, w, y, m, n, k);
            }
        }
        return;
    }
    if (path == QuantPath::W4A8) {
        w4a8_gemm(q, x, w, y, m, n, k, scratch.get(w4a8_gemm_scratch(m, k, w.group)), add);
        return;
    }
    const float beta = add ? 1.0f : 0.0f;
    if (plan.f32) {  // the weight dequantized to f32 for an f32 GEMM
        XS_CHECK(!kHalfX && !kHalfY, "sycl matmul_quant: f16 values in f32 precision");
        if constexpr (!kHalfX && !kHalfY) {
            auto* wf = static_cast<float*>(scratch.get(static_cast<size_t>(n * k) * sizeof(float)));
            dequantize(q, w, wf, n, k);
            ordered(q, [&](const std::vector<sycl::event>& deps) {
                return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, x, k, wf, k, beta, y, n,
                                  deps);
            });
        }
        return;
    }
    // the f16 paths: an f32 x is converted into scratch (aligned), behind the dequantized weight when there is one
    if constexpr (kHalfX) {
        if (path != QuantPath::Dequant && !block_load_aligned(x)) path = QuantPath::Dequant;
    }
    const size_t w_bytes = path == QuantPath::Dequant ? align_up(static_cast<size_t>(n * k) * sizeof(half)) : 0;
    const size_t x_bytes = kHalfX ? 0 : static_cast<size_t>(m * k) * sizeof(half);
    auto* base = static_cast<char*>(scratch.get(w_bytes + x_bytes));
    const half* xh = nullptr;
    if constexpr (kHalfX) {
        xh = x;
    } else {
        auto* conv = reinterpret_cast<half*>(base + w_bytes);
        to_half(q, x, conv, m * k);
        xh = conv;
    }
    switch (path) {
        case QuantPath::FewRows:
            if (w.block != nullptr) {
                gemm_block_xmx(q, xh, *w.block, y, m, n, k, plan.compute_units, add);
            } else {
                quant_gemm(q, xh, w, y, m, n, k, quant_gemm_slices(m, n, k, plan.compute_units), add);
            }
            return;
        case QuantPath::Tiled:
            quant_gemm_tiled(q, xh, w, y, m, n, k, add);
            return;
        default: {
            auto* wh = reinterpret_cast<half*>(base);
            dequantize(q, w, wh, n, k);
            ordered(q, [&](const std::vector<sycl::event>& deps) {
                if constexpr (kHalfY) {
                    return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, half(1.0f), xh, k, wh, k,
                                      half(0.0f), y, n, deps);
                } else {
                    return blas::gemm(q, transpose::nontrans, transpose::trans, m, n, k, 1.0f, xh, k, wh, k, beta, y, n,
                                      deps);
                }
            });
        }
    }
}

template <typename Y>
bool quant_parts_few_rows(int64_t m, const QuantPart<Y>* parts, int count, int64_t k, const QuantMatmulPlan& plan) {
    if (count < 2 || count > kQuantGemvParts) return false;
    const QuantPath p0 = quant_path(m, parts[0].n, k, parts[0].w, plan);
    if (p0 != QuantPath::FewRows && p0 != QuantPath::W4A8) return false;
    for (int j = 0; j < count; ++j) {
        if (quant_path(m, parts[j].n, k, parts[j].w, plan) != p0 || !quant_gemv_parts_match(parts[j].w, parts[0].w))
            return false;
    }
    return true;
}

template <typename X, typename Y>
void matmul_quant_parts(sycl::queue& q, Scratch& scratch, const X* x, const QuantPart<Y>* parts, int count, int64_t m,
                        int64_t k, const QuantMatmulPlan& plan) {
    XS_CHECK(quant_parts_few_rows(m, parts, count, k, plan),
             "sycl matmul_quant_parts: the parts do not share a launch");
    if (quant_path(m, parts[0].n, k, parts[0].w, plan) == QuantPath::W4A8) {
        w4a8_gemm_parts(q, x, parts, count, m, k, scratch.get(w4a8_gemm_scratch(m, k, parts[0].w.group)));
        return;
    }
    const half* xh = nullptr;
    if constexpr (std::is_same_v<X, half>) {
        if (!block_load_aligned(x)) {
            for (int j = 0; j < count; ++j) matmul_quant(q, scratch, x, parts[j].w, parts[j].y, m, parts[j].n, k, plan);
            return;
        }
        xh = x;
    } else {
        auto* conv = static_cast<half*>(scratch.get(static_cast<size_t>(m * k) * sizeof(half)));
        to_half(q, x, conv, m * k);
        xh = conv;
    }
    int64_t n = 0;
    for (int j = 0; j < count; ++j) n += parts[j].n;
    quant_gemm_parts(q, xh, parts, count, m, k, quant_gemm_slices(m, n, k, plan.compute_units));
}

template bool quant_parts_few_rows<float>(int64_t, const QuantPart<float>*, int, int64_t, const QuantMatmulPlan&);
template bool quant_parts_few_rows<half>(int64_t, const QuantPart<half>*, int, int64_t, const QuantMatmulPlan&);
template void matmul_quant_parts<float, float>(sycl::queue&, Scratch&, const float*, const QuantPart<float>*, int,
                                               int64_t, int64_t, const QuantMatmulPlan&);
template void matmul_quant_parts<half, float>(sycl::queue&, Scratch&, const half*, const QuantPart<float>*, int,
                                              int64_t, int64_t, const QuantMatmulPlan&);
template void matmul_quant_parts<float, half>(sycl::queue&, Scratch&, const float*, const QuantPart<half>*, int,
                                              int64_t, int64_t, const QuantMatmulPlan&);
template void matmul_quant_parts<half, half>(sycl::queue&, Scratch&, const half*, const QuantPart<half>*, int, int64_t,
                                             int64_t, const QuantMatmulPlan&);

template void matmul_quant<float, float>(sycl::queue&, Scratch&, const float*, const QuantWeight&, float*, int64_t,
                                         int64_t, int64_t, const QuantMatmulPlan&, bool);
template void matmul_quant<half, float>(sycl::queue&, Scratch&, const half*, const QuantWeight&, float*, int64_t,
                                        int64_t, int64_t, const QuantMatmulPlan&, bool);
template void matmul_quant<float, half>(sycl::queue&, Scratch&, const float*, const QuantWeight&, half*, int64_t,
                                        int64_t, int64_t, const QuantMatmulPlan&, bool);
template void matmul_quant<half, half>(sycl::queue&, Scratch&, const half*, const QuantWeight&, half*, int64_t,
                                       int64_t, int64_t, const QuantMatmulPlan&, bool);

size_t matmul_scratch_bytes(int64_t m, int64_t n, int64_t k, const QuantWeight* w, bool half_w, bool half_x,
                            const QuantMatmulPlan& plan) {
    const size_t x_bytes = half_x ? 0 : static_cast<size_t>(m * k) * sizeof(half);  // x converted for a GEMM
    if (w == nullptr) return m > kGemvMaxRows && half_w ? x_bytes : 0;
    switch (quant_path(m, n, k, *w, plan)) {
        case QuantPath::GemvXmx:
            if (w->block != nullptr) return gemv_block_xmx_scratch(m, k);
            return gemv_quant_xmx_scratch(*w, kQuantGemvParts, m, k);  // its siblings' or a GLU's launch too
        case QuantPath::Gemv:
            return static_cast<size_t>(m * k) * sizeof(float);  // x copied where it is not 16-byte aligned
        case QuantPath::W4A8:
            return w4a8_gemm_scratch(m, k, w->group);
        case QuantPath::Dequant:
            if (plan.f32) return static_cast<size_t>(n * k) * sizeof(float);
            return align_up(static_cast<size_t>(n * k) * sizeof(half)) + x_bytes;
        default:
            return x_bytes;
    }
}

template void matmul<half>(sycl::queue&, Scratch&, const float*, const half*, float*, int64_t, int64_t, int64_t);
template void matmul<float>(sycl::queue&, Scratch&, const float*, const float*, float*, int64_t, int64_t, int64_t);

}  // namespace xs::sycl_be

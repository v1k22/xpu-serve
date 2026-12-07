#include "backend/sycl/gemm/sycl_matmul.h"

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

bool xmx_gemv(int64_t m, const QuantGemvPart* parts, int count, int64_t k, const QuantMatmulPlan& plan) {
    const int64_t from = parts[0].w.q4 ? plan.xmx_gemv_rows : plan.xmx_q8_rows;
    if (plan.f32 || from <= 0 || m < from || m > kGemvMaxRows || !gemv_quant_xmx_fits(parts, count, k)) return false;
    // Few output rows give the matrix-engine kernel few work-groups, where the GEMV splits K between its sub-groups
    // (kQuantSplitRows) and stays ahead. gemv=xmx, from one row, takes it wherever it fits.
    int64_t rows = 0;
    for (int j = 0; j < count; ++j)
        rows += parts[j].n;
    return rows >= kQuantSplitRows || from == 1;
}

QuantPath quant_path(int64_t m, int64_t n, int64_t k, const QuantWeight& w, const QuantMatmulPlan& plan) {
    if (w.block != nullptr) {
        const bool fits = !plan.f32 && gemv_block_xmx_fits(*w.block, k);
        if (m > kGemvMaxRows) return fits && m <= plan.few_rows ? QuantPath::FewRows : QuantPath::Dequant;
        return fits && plan.xmx_block_rows > 0 && m >= plan.xmx_block_rows ? QuantPath::GemvXmx : QuantPath::Gemv;
    }
    if (m <= kGemvMaxRows) {
        const QuantGemvPart part{w, nullptr, n};
        return xmx_gemv(m, &part, 1, k, plan) ? QuantPath::GemvXmx : QuantPath::Gemv;
    }
    if (plan.f32) return QuantPath::Dequant;
    if (m <= plan.few_rows && quant_gemm_fits(m, n, k, w)) return QuantPath::FewRows;
    if (m <= plan.tiled_rows && quant_gemm_tiled_fits(m, n, k, w)) return QuantPath::Tiled;
    return QuantPath::Dequant;
}

template <typename X, typename Y>
void matmul_quant(sycl::queue& q, Scratch& scratch, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n,
                  int64_t k, const QuantMatmulPlan& plan, bool add) {
    constexpr bool kHalfX = std::is_same_v<X, half>;
    constexpr bool kHalfY = std::is_same_v<Y, half>;
    QuantPath path = quant_path(m, n, k, w, plan);
    const bool gemv = path == QuantPath::Gemv || path == QuantPath::GemvXmx;
    XS_CHECK(!gemv || (!kHalfX && !kHalfY && !add), "sycl matmul_quant: the GEMVs take f32 x and y");
    XS_CHECK(!add || !kHalfY, "sycl matmul_quant: adding into an f16 y");
    if (gemv) {
        if constexpr (!kHalfX && !kHalfY) {
            if (path == QuantPath::GemvXmx && w.block != nullptr) {
                gemv_block_xmx(q, x, *w.block, y, m, n, k, plan.compute_units,
                               scratch.get(gemv_block_xmx_scratch(m, k)));
            } else if (path == QuantPath::GemvXmx) {
                const QuantGemvPart part{w, y, n};
                gemv_quant_xmx(q, x, &part, 1, m, k, plan.compute_units,
                               scratch.get(gemv_quant_xmx_scratch(&part, 1, m, k)));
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
    for (int j = 0; j < count; ++j) {
        if (quant_path(m, parts[j].n, k, parts[j].w, plan) != QuantPath::FewRows ||
            !quant_gemv_parts_match(parts[j].w, parts[0].w))
            return false;
    }
    return true;
}

template <typename X, typename Y>
void matmul_quant_parts(sycl::queue& q, Scratch& scratch, const X* x, const QuantPart<Y>* parts, int count, int64_t m,
                        int64_t k, const QuantMatmulPlan& plan) {
    XS_CHECK(quant_parts_few_rows(m, parts, count, k, plan),
             "sycl matmul_quant_parts: the parts do not share a launch");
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
            {
                const QuantGemvPart part{*w, nullptr, n};
                return gemv_quant_xmx_scratch(&part, 1, m, k);
            }
        case QuantPath::Gemv:
            return static_cast<size_t>(m * k) * sizeof(float);  // x copied where it is not 16-byte aligned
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

// ExpertMatMul over a bank along the path its pairs take (expert_matmul_bank), and the grouped oneMKL GEMM over
// every expert's gathered rows: a float bank read in place, a quantized one decoded a run of experts at a time.

#include "backend/sycl/moe/sycl_expert_matmul.h"

#include <algorithm>
#include <vector>

#include <oneapi/mkl/blas.hpp>

#include "backend/sycl/core/sycl_onemkl.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

namespace blas = oneapi::mkl::blas::row_major;
using oneapi::mkl::transpose;

// out [count, K] = rows [first, first + count) of a quantized weight, dequantized.
template <typename CT>
void dequantize_rows(sycl::queue& q, const QuantWeight& w, int64_t first, int64_t count, int64_t k, CT* out) {
    if (w.block != nullptr) return dequantize_block(q, block_rows(*w.block, first, k), out, count, k);
    QuantWeight r = w;
    const int64_t row_bytes = w.q4 ? k / 2 : k;
    const int64_t groups = k / w.group;
    r.codes = w.codes + first * row_bytes;
    r.scales = w.scales + first * groups;
    if (w.biases != nullptr) r.biases = w.biases + first * groups;
    dequantize(q, r, out, count, k);
}

// Where the grouped GEMM reads expert e's rows, [n, k] as CT: a quantized bank's are decoded into scratch, a run of
// experts at a time; a bank stored as CT is read in place.
template <typename CT>
struct ExpertRows {
    const QuantWeight* quant = nullptr;
    const CT* bank = nullptr;
    int64_t n = 0, k = 0;

    int64_t expert_bytes() const { return n * k * static_cast<int64_t>(sizeof(CT)); }
    // Experts decoded between two waits (all of them when read in place).
    int64_t batch(int64_t experts) const {
        return bank != nullptr ? experts
                               : std::max<int64_t>(1, static_cast<int64_t>(kExpertDequantBytes) / expert_bytes());
    }
    size_t scratch_bytes(int64_t experts) const {
        return bank != nullptr ? 0 : align_up(static_cast<size_t>(std::min(batch(experts), experts) * expert_bytes()));
    }
    // The rows of experts [e, end), expert e's first; `to` has room for them when they are decoded.
    const CT* rows(sycl::queue& q, int64_t e, int64_t end, CT* to) const {
        if (bank != nullptr) return bank + e * n * k;
        dequantize_rows(q, *quant, e * n, (end - e) * n, k, to);
        return to;
    }
};

template <typename CT, typename I>
void expert_gemm_t(sycl::queue& q, Scratch& scratch, const float* x, bool per_slot, const ExpertRows<CT>& w,
                   const I* idx, float* out, int64_t pairs, int64_t slots, int64_t experts) {
    const int64_t n = w.n, k = w.k;
    const int64_t batch = w.batch(experts);
    const size_t g_bytes = align_up(expert_grouping_bytes(pairs, experts));
    const size_t x_bytes = align_up(static_cast<size_t>(pairs * k) * sizeof(CT));
    const size_t y_bytes = align_up(static_cast<size_t>(pairs * n) * sizeof(float));
    auto* base = static_cast<char*>(scratch.get(g_bytes + x_bytes + y_bytes + w.scratch_bytes(experts)));
    auto* grouping = reinterpret_cast<int32_t*>(base);
    auto* rows = reinterpret_cast<CT*>(base + g_bytes);
    auto* y = reinterpret_cast<float*>(base + g_bytes + x_bytes);
    auto* wd = reinterpret_cast<CT*>(base + g_bytes + x_bytes + y_bytes);
    // Per group: m, n, k, lda, ldb, ldc, size (int64), transa, transb, alpha, beta, and the a / b / c pointers.
    auto* params = static_cast<char*>(scratch.get_host(static_cast<size_t>(experts) * 10 * sizeof(int64_t)));
    const auto column = [&](int i) { return params + static_cast<size_t>(i * experts) * sizeof(int64_t); };
    auto* pm = reinterpret_cast<int64_t*>(column(0));
    auto* pn = reinterpret_cast<int64_t*>(column(1));
    auto* pk = reinterpret_cast<int64_t*>(column(2));
    auto* plda = reinterpret_cast<int64_t*>(column(3));
    auto* pldb = reinterpret_cast<int64_t*>(column(4));
    auto* pldc = reinterpret_cast<int64_t*>(column(5));
    auto* psize = reinterpret_cast<int64_t*>(column(6));
    auto* pa = reinterpret_cast<const CT**>(column(7));
    auto* pb = reinterpret_cast<const CT**>(column(8));
    auto* pc = reinterpret_cast<float**>(column(9));
    std::vector<transpose> ta(static_cast<size_t>(experts), transpose::nontrans);
    std::vector<transpose> tb(static_cast<size_t>(experts), transpose::trans);
    std::vector<float> alpha(static_cast<size_t>(experts), 1.0f), beta(static_cast<size_t>(experts), 0.0f);

    expert_group(q, idx, pairs, experts, grouping);
    const int32_t* order = expert_order(grouping, experts);
    expert_gather_rows(q, x, per_slot, slots, order, pairs, k, rows);
    std::vector<int32_t> offsets(static_cast<size_t>(experts + 1));
    q.memcpy(offsets.data(), expert_offsets(grouping, experts), offsets.size() * sizeof(int32_t)).wait();

    for (int64_t e0 = 0; e0 < experts; e0 += batch) {
        const int64_t e1 = std::min(experts, e0 + batch);
        // Ready the rows of each run of experts that have pairs; set up one group per such expert.
        int64_t groups = 0;
        for (int64_t e = e0; e < e1;) {
            if (offsets[static_cast<size_t>(e + 1)] == offsets[static_cast<size_t>(e)]) {
                ++e;
                continue;
            }
            int64_t run_end = e;
            while (run_end < e1 && offsets[static_cast<size_t>(run_end + 1)] > offsets[static_cast<size_t>(run_end)])
                ++run_end;
            const CT* run = w.rows(q, e, run_end, wd + (e - e0) * n * k);
            for (const int64_t run_start = e; e < run_end; ++e) {
                const int64_t first = offsets[static_cast<size_t>(e)];
                pm[groups] = offsets[static_cast<size_t>(e + 1)] - first;
                pn[groups] = n;
                pk[groups] = k;
                plda[groups] = k;
                pldb[groups] = k;
                pldc[groups] = n;
                psize[groups] = 1;
                pa[groups] = rows + first * k;
                pb[groups] = run + (e - run_start) * n * k;
                pc[groups] = y + first * n;
                ++groups;
            }
        }
        if (groups == 0) continue;
        ordered(q, [&](const std::vector<sycl::event>& deps) {
            return blas::gemm_batch(q, ta.data(), tb.data(), pm, pn, pk, alpha.data(), pa, plda, pb, pldb, beta.data(),
                                    pc, pldc, groups, psize, deps);
        });
        q.wait();  // the next batch rewrites the decoded rows and the group arrays
    }
    expert_scatter_rows(q, y, order, pairs, n, out);
}

}  // namespace

template <typename I>
void expert_matmul_bank(sycl::queue& q, Scratch& scratch, const float* x, bool per_slot, const QuantWeight& w,
                        const I* idx, float* out, int64_t tokens, int64_t slots, int64_t experts, int64_t n,
                        int64_t k, const QuantMatmulPlan& plan) {
    const int64_t pairs = tokens * slots;
    const int64_t xmx_units = plan.xmx_block_rows > 0 ? plan.compute_units : 0;
    if (pairs <= kExpertPairsDirect) {
        expert_matmul_quant(q, x, per_slot, w, idx, out, tokens, slots, experts, n, k, nullptr, xmx_units);
    } else if (w.block != nullptr && xmx_units > 0 && expert_gemm_block_xmx_fits(*w.block, pairs, k)) {
        expert_gemm_block_xmx(q, x, per_slot, *w.block, idx, out, tokens, slots, experts, n, k, xmx_units,
                              scratch.get(expert_gemm_block_xmx_scratch(pairs, experts, k)));
    } else if (xmx_units > 0 && expert_gemm_quant_fits(w, pairs, experts, n, k) &&
               reinterpret_cast<uintptr_t>(x) % 16 == 0) {
        expert_gemm_quant(q, x, per_slot, w, idx, out, tokens, slots, experts, n, k,
                          scratch.get(expert_gemm_quant_scratch(pairs, experts, k, w.group)));
    } else if (pairs < kExpertPairsGemm) {
        auto* grouping = static_cast<int32_t*>(scratch.get(expert_grouping_bytes(pairs, experts)));
        expert_matmul_quant(q, x, per_slot, w, idx, out, tokens, slots, experts, n, k, grouping, xmx_units);
    } else if (plan.f32) {
        expert_gemm_t(q, scratch, x, per_slot, ExpertRows<float>{&w, nullptr, n, k}, idx, out, pairs, slots, experts);
    } else {
        expert_gemm_t(q, scratch, x, per_slot, ExpertRows<half>{&w, nullptr, n, k}, idx, out, pairs, slots, experts);
    }
}

size_t expert_matmul_bank_scratch(const QuantWeight& w, int64_t pairs, int64_t experts, int64_t n, int64_t k,
                                  const QuantMatmulPlan& plan) {
    const int64_t xmx_units = plan.xmx_block_rows > 0 ? plan.compute_units : 0;
    if (pairs <= kExpertPairsDirect) return 0;
    if (w.block != nullptr && xmx_units > 0 && expert_gemm_block_xmx_fits(*w.block, pairs, k)) {
        return expert_gemm_block_xmx_scratch(pairs, experts, k);
    }
    if (xmx_units > 0 && expert_gemm_quant_fits(w, pairs, experts, n, k)) {
        return expert_gemm_quant_scratch(pairs, experts, k, w.group);
    }
    if (pairs < kExpertPairsGemm) return expert_grouping_bytes(pairs, experts);
    const auto rows = [&](auto value) {  // expert_gemm_t's
        using CT = decltype(value);
        const ExpertRows<CT> r{&w, nullptr, n, k};
        return align_up(expert_grouping_bytes(pairs, experts)) +
               align_up(static_cast<size_t>(pairs * k) * sizeof(CT)) +
               align_up(static_cast<size_t>(pairs * n) * sizeof(float)) + r.scratch_bytes(experts);
    };
    return plan.f32 ? rows(float{}) : rows(half{});
}

template <typename W, typename I>
void expert_matmul_gemm(sycl::queue& q, Scratch& scratch, const float* x, bool per_slot, const W* w, const I* idx,
                        float* out, int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k) {
    expert_gemm_t(q, scratch, x, per_slot, ExpertRows<W>{nullptr, w, n, k}, idx, out, tokens * slots, slots, experts);
}

template void expert_matmul_bank<int32_t>(sycl::queue&, Scratch&, const float*, bool, const QuantWeight&,
                                          const int32_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          const QuantMatmulPlan&);
template void expert_matmul_bank<int64_t>(sycl::queue&, Scratch&, const float*, bool, const QuantWeight&,
                                          const int64_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          const QuantMatmulPlan&);

template void expert_matmul_gemm<half, int32_t>(sycl::queue&, Scratch&, const float*, bool, const half*,
                                                const int32_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul_gemm<half, int64_t>(sycl::queue&, Scratch&, const float*, bool, const half*,
                                                const int64_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul_gemm<float, int32_t>(sycl::queue&, Scratch&, const float*, bool, const float*,
                                                 const int32_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul_gemm<float, int64_t>(sycl::queue&, Scratch&, const float*, bool, const float*,
                                                 const int64_t*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);

}  // namespace xs::sycl_be

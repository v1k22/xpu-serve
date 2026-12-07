// ExpertMatMul's GEMVs: a float bank's (a GEMV per (token, slot) pair on its expert) and a pack's q8 / q4 bank's (a
// GEMV per pair, or the pairs grouped by expert so that an expert's rows are read once per kGemvMaxRows of them);
// and the grouping of the pairs by expert, their rows of x gathered in that order and the results scattered back,
// which the grouped GEMMs share.

#include "backend/sycl/moe/sycl_moe.h"

#include <algorithm>
#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "backend/sycl/gemm/sycl_gemv_rows.h"

namespace xs::sycl_be {

namespace {

// One work-group per (pair, block of kQSgPerWg * kQRows rows). Four rows a sub-group, where the GEMV takes two at one
// input: an expert's rows are short (Qwen3.5 and Qwen4: 2,048 and 512 columns), and the reductions and stores a
// sub-group makes beside streaming its rows are shared by more of them.
template <QuantCode QC, bool AWQ, typename I>
void expert_quant_pairs_t(sycl::queue& q, const float* x, bool per_slot, QuantWeight w, const I* idx, float* out,
                          int64_t pairs, int64_t slots, int64_t experts, int64_t n, int64_t k) {
    using Shape = QuantGemvShape<quant_nibbles(QC), 1, AWQ>;
    constexpr int kQRows = 4;
    constexpr int64_t kRowsPerWg = kQSgPerWg * kQRows;
    const int64_t blocks = ceil_div(n, kRowsPerWg);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(pairs * blocks * kQSgPerWg * kSubGroup),
                                           kQSgPerWg * kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t p = static_cast<int64_t>(it.get_group(0)) / blocks;
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        const int64_t row0 = (block * kQSgPerWg + sg.get_group_linear_id()) * kQRows;
        const int64_t base = expert_of(idx, p, experts) * n;
        int64_t rows[kQRows];
        for (int r = 0; r < kQRows; ++r)
            rows[r] = base + std::min<int64_t>(row0 + r, n - 1);
        const float* const xs[1] = {x + (per_slot ? p : p / slots) * k};
        float acc[kQRows][1] = {};
        quant_rows_dot<QC, AWQ, 1, kQRows, Shape::kBytes>(w, rows, xs, lane, k, 0, k, acc);
        for (int r = 0; r < kQRows; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r][0], sycl::plus<float>());
            if (lane == 0 && row0 + r < n) out[p * n + row0 + r] = sum;
        }
    });
}

// grouping (int32): counts [E], offsets [E + 1], cursor [E], active [E], n_active [1], order [pairs].
struct ExpertGrouping {
    int32_t* counts;
    int32_t* offsets;
    int32_t* cursor;
    int32_t* active;
    int32_t* n_active;
    int32_t* order;
    ExpertGrouping(int32_t* g, int64_t experts)
        : counts(g),
          offsets(g + experts),
          cursor(g + 2 * experts + 1),
          active(g + 3 * experts + 1),
          n_active(g + 4 * experts + 1),
          order(g + 4 * experts + 2) {}
};

// Counting sort of the pairs by expert. The order inside an expert is not deterministic, which does not matter: each
// pair's output row is computed the same way wherever it lands.
template <typename I>
void group_by_expert(sycl::queue& q, const I* idx, int64_t pairs, int64_t experts, ExpertGrouping g) {
    q.memset(g.counts, 0, static_cast<size_t>(experts) * sizeof(int32_t));
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(pairs)), [=](sycl::id<1> i) {
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(
            g.counts[expert_of(idx, static_cast<int64_t>(i[0]), experts)])
            .fetch_add(1);
    });
    syclex::single_task(q, [=]() {
        int32_t sum = 0;
        int32_t active = 0;
        for (int64_t e = 0; e < experts; ++e) {
            g.offsets[e] = sum;
            g.cursor[e] = sum;
            if (g.counts[e] > 0) g.active[active++] = static_cast<int32_t>(e);
            sum += g.counts[e];
        }
        g.offsets[experts] = sum;
        *g.n_active = active;
    });
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(pairs)), [=](sycl::id<1> i) {
        const auto p = static_cast<int64_t>(i[0]);
        const int32_t pos =
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(g.cursor[expert_of(idx, p, experts)])
                .fetch_add(1);
        g.order[pos] = static_cast<int32_t>(p);
    });
}

// One work-group per (active expert, row block); it walks the expert's pairs kGemvMaxRows at a time.
template <QuantCode QC, bool AWQ>
void expert_quant_grouped_t(sycl::queue& q, const float* x, bool per_slot, QuantWeight w, float* out, int64_t slots,
                            int64_t n, int64_t k, ExpertGrouping g, int64_t max_active) {
    constexpr int M = static_cast<int>(kGemvMaxRows);
    using Shape = QuantGemvShape<quant_nibbles(QC), M, AWQ>;
    constexpr int kQRows = Shape::kRows;
    constexpr int64_t kRowsPerWg = kQSgPerWg * kQRows;
    const int64_t blocks = ceil_div(n, kRowsPerWg);
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(max_active * blocks * kQSgPerWg * kSubGroup),
                                           kQSgPerWg * kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const int64_t a = static_cast<int64_t>(it.get_group(0)) / blocks;
        if (a >= *g.n_active) return;  // uniform across the work-group
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        const int64_t row0 = (block * kQSgPerWg + sg.get_group_linear_id()) * kQRows;
        const int64_t e = g.active[a];
        const int64_t begin = g.offsets[e];
        const int64_t end = g.offsets[e + 1];
        int64_t rows[kQRows];
        for (int r = 0; r < kQRows; ++r)
            rows[r] = e * n + std::min<int64_t>(row0 + r, n - 1);
        for (int64_t c = begin; c < end; c += M) {
            int64_t ps[M];
            const float* xs[M];
            for (int mm = 0; mm < M; ++mm) {
                ps[mm] = g.order[std::min<int64_t>(c + mm, end - 1)];
                xs[mm] = x + (per_slot ? ps[mm] : ps[mm] / slots) * k;
            }
            float acc[kQRows][M] = {};
            quant_rows_dot<QC, AWQ, M, kQRows, Shape::kBytes>(w, rows, xs, lane, k, 0, k, acc);
            for (int r = 0; r < kQRows; ++r) {
                for (int mm = 0; mm < M; ++mm) {
                    const float sum = sycl::reduce_over_group(sg, acc[r][mm], sycl::plus<float>());
                    if (lane == 0 && c + mm < end && row0 + r < n) out[ps[mm] * n + row0 + r] = sum;
                }
            }
        }
    });
}

}  // namespace

// One sub-group per kGemvRows output rows of one (token, slot): the GEMV of gemv_t on the slot's expert.
template <typename W, typename I, bool Vec>
void expert_matmul_t(sycl::queue& q, const float* x, bool per_slot, const W* w, const I* idx, float* out,
                     int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k) {
    constexpr int64_t kRowsPerWg = kGemvSgPerWg * kGemvRows;
    const int64_t blocks = ceil_div(n, kRowsPerWg);
    const int64_t items = tokens * slots;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(items * blocks * kGemvSgPerWg * kSubGroup),
                                           kGemvSgPerWg * kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t item = static_cast<int64_t>(it.get_group(0)) / blocks;
        const int64_t block = static_cast<int64_t>(it.get_group(0)) % blocks;
        const int64_t row0 = (block * kGemvSgPerWg + sg.get_group_linear_id()) * kGemvRows;
        int64_t e = static_cast<int64_t>(idx[item]);
        if (e < 0 || e >= experts) e = 0;
        const float* xr = x + (per_slot ? item : item / slots) * k;
        const W* we = w + e * n * k;
        float acc[kGemvRows];
        int64_t rows[kGemvRows];
        for (int r = 0; r < kGemvRows; ++r) {
            acc[r] = 0.0f;
            rows[r] = std::min<int64_t>(row0 + r, n - 1);
        }
        if constexpr (Vec) {
            for (int64_t k0 = static_cast<int64_t>(lane) * 8; k0 < k; k0 += kSubGroup * 8) {
                const sycl::vec<float, 8> xv = *reinterpret_cast<const sycl::vec<float, 8>*>(xr + k0);
                for (int r = 0; r < kGemvRows; ++r) {
                    const sycl::vec<float, 8> p =
                        reinterpret_cast<const sycl::vec<W, 8>*>(we + rows[r] * k + k0)->template convert<float>() * xv;
                    acc[r] += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                }
            }
        } else {
            for (int64_t kk = lane; kk < k; kk += kSubGroup)
                for (int r = 0; r < kGemvRows; ++r)
                    acc[r] += static_cast<float>(we[rows[r] * k + kk]) * xr[kk];
        }
        for (int r = 0; r < kGemvRows; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0 && row0 + r < n) out[item * n + row0 + r] = sum;
        }
    });
}

template <typename W, typename I>
void expert_matmul(sycl::queue& q, const float* x, bool per_slot, const W* w, const I* idx, float* out, int64_t tokens,
                   int64_t slots, int64_t experts, int64_t n, int64_t k) {
    const bool vec = k % 8 == 0 && reinterpret_cast<uintptr_t>(x) % 32 == 0 &&
                     reinterpret_cast<uintptr_t>(w) % (8 * sizeof(W)) == 0;
    if (vec) {
        expert_matmul_t<W, I, true>(q, x, per_slot, w, idx, out, tokens, slots, experts, n, k);
    } else {
        expert_matmul_t<W, I, false>(q, x, per_slot, w, idx, out, tokens, slots, experts, n, k);
    }
}

template void expert_matmul<half, int32_t>(sycl::queue&, const float*, bool, const half*, const int32_t*, float*,
                                           int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul<half, int64_t>(sycl::queue&, const float*, bool, const half*, const int64_t*, float*,
                                           int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul<float, int32_t>(sycl::queue&, const float*, bool, const float*, const int32_t*, float*,
                                            int64_t, int64_t, int64_t, int64_t, int64_t);
template void expert_matmul<float, int64_t>(sycl::queue&, const float*, bool, const float*, const int64_t*, float*,
                                            int64_t, int64_t, int64_t, int64_t, int64_t);

size_t expert_grouping_bytes(int64_t pairs, int64_t experts) {
    return static_cast<size_t>(4 * experts + 2 + pairs) * sizeof(int32_t);
}

template <typename I>
void expert_matmul_quant(sycl::queue& q, const float* x, bool per_slot, const QuantWeight& w, const I* idx, float* out,
                         int64_t tokens, int64_t slots, int64_t experts, int64_t n, int64_t k, int32_t* grouping,
                         int64_t xmx_units) {
    if (w.block != nullptr) {
        return expert_matmul_block(q, x, per_slot, *w.block, idx, out, tokens, slots, experts, n, k, grouping,
                                   xmx_units);
    }
    const int64_t pairs = tokens * slots;
    if (pairs <= kExpertPairsDirect || grouping == nullptr) {
        quant_dispatch(w, [&]<QuantCode QC, bool AWQ>() {
            expert_quant_pairs_t<QC, AWQ>(q, x, per_slot, w, idx, out, pairs, slots, experts, n, k);
        });
        return;
    }
    const ExpertGrouping g(grouping, experts);
    group_by_expert(q, idx, pairs, experts, g);
    const int64_t max_active = std::min(pairs, experts);
    quant_dispatch(w, [&]<QuantCode QC, bool AWQ>() {
        expert_quant_grouped_t<QC, AWQ>(q, x, per_slot, w, out, slots, n, k, g, max_active);
    });
}

template <typename I>
void expert_group(sycl::queue& q, const I* idx, int64_t pairs, int64_t experts, int32_t* grouping) {
    group_by_expert(q, idx, pairs, experts, ExpertGrouping(grouping, experts));
}

template <typename CT>
void expert_gather_rows(sycl::queue& q, const float* x, bool per_slot, int64_t slots, const int32_t* order,
                        int64_t pairs, int64_t k, CT* rows) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(pairs), static_cast<size_t>(k)), [=](sycl::item<2> it) {
        const auto i = static_cast<int64_t>(it[0]);
        const auto c = static_cast<int64_t>(it[1]);
        const int64_t p = order[i];
        rows[i * k + c] = static_cast<CT>(x[(per_slot ? p : p / slots) * k + c]);
    });
}

void expert_scatter_rows(sycl::queue& q, const float* rows, const int32_t* order, int64_t pairs, int64_t n,
                         float* out) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(pairs), static_cast<size_t>(n)), [=](sycl::item<2> it) {
        const auto i = static_cast<int64_t>(it[0]);
        const auto c = static_cast<int64_t>(it[1]);
        out[static_cast<int64_t>(order[i]) * n + c] = rows[i * n + c];
    });
}

template void expert_group<int32_t>(sycl::queue&, const int32_t*, int64_t, int64_t, int32_t*);
template void expert_group<int64_t>(sycl::queue&, const int64_t*, int64_t, int64_t, int32_t*);
template void expert_gather_rows<half>(sycl::queue&, const float*, bool, int64_t, const int32_t*, int64_t, int64_t,
                                       half*);
template void expert_gather_rows<float>(sycl::queue&, const float*, bool, int64_t, const int32_t*, int64_t, int64_t,
                                        float*);

template void expert_matmul_quant<int32_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int32_t*, float*,
                                           int64_t, int64_t, int64_t, int64_t, int64_t, int32_t*, int64_t);
template void expert_matmul_quant<int64_t>(sycl::queue&, const float*, bool, const QuantWeight&, const int64_t*, float*,
                                           int64_t, int64_t, int64_t, int64_t, int64_t, int32_t*, int64_t);

}  // namespace xs::sycl_be

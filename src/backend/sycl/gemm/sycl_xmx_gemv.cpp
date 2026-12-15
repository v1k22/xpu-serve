// Adapted from Xenithium src/kernels/gemm/w4a16_gemm.cpp (launch, launch_glu, c16_groups, launch_c16, launch_glu16,
// w4a16_ksplit_for), src/kernels/gemm/w4a16_c32.hpp (groups, launch_glu) and src/kernels/gemm/mlp.cpp (swiglu)
// (https://github.com/Niluthon/Xenithium, commit ab8e45b), Copyright 2026 Niluthon, Apache License 2.0
// (third_party/xenithium/LICENSE). Changes: our pack's q4 (affine or symmetric) and q8 weights with a scale (and a
// bias) per group of 32, 64 or 128 read in their stored row-major layout, each lane its own output feature's codes
// (128 bytes a step) widened to the f16 B operand 1 + q / 1024 (q8: the code), the group's scale and bias applied to
// its sums with each row's sum of x over the group, in place of their 1 KB W4 tiles, bf16 q - 8 and a scale per 128;
// f16 DPAS and x in f16 from one small launch before (theirs: bf16 activations from the norm); SIMT on IGC's builtins
// in place of ESIMD; their structure kept: one launch at every row count, each widened B shared by up to four 8-row
// DPAS chains (their C16 / C32: 8, 16 or 32 rows, x by one 2D block load of the rows a chain set takes), the slices of
// K summed in local memory in slice order, the split of K chosen by the device's threads, and the gate | up launch
// whose work-group holds the gate's and the up's slices of the same features with act(gate) * up in its epilogue
// (theirs: [gate | up] packed as one matrix and silu from a table, for an ESIMD exp; ours sycl::exp as act_mul).
//
// The GEMV on the matrix engines (gemv_quant_xmx), 1 to kXmxMaxRows rows. A sub-group owns 16 output features, one
// per lane (the DPAS B operand's columns), and a slice of K. Per step of 256 columns a lane loads its feature's 128
// bytes of codes (whole cache lines) and the step's scales and biases as one vector each: per lane, every load is a
// row of its own, so loading few and wide is what keeps the memory busy (the transposed 2D block loads quant_gemm
// uses, 32 bytes a row, and a scale per 16 columns, streamed under half as fast on the Arc Pro B60). Per 16 columns
// the codes become the B operand as f16 1 + q / 1024 (masks and shifts, the columns in perm_column's order), and one
// 2D block load of 8, 16 or 32 rows of x (rows past M read as zero) gives one, two or four A operands, each a DPAS
// chain of its own over the same B (Xenithium's C16 / C32: the widening is shared by the rows). The group's scale and
// bias then apply to its sums: with d = x . (1 + q / 1024) and s = sum(x), x . (q scale + bias) = 1024 scale d +
// (bias - 1024 scale) s (a symmetric weight has no biases to load: its bias is -8 scale). x in f16 and s per group
// come from one small launch before (xmx_prep), shared by the weights that read the same x: converting x and summing
// it (a DPAS by ones) in every sub-group was a third of the kernel's arithmetic, and the f32 x twice the bytes a
// sub-group reads beside the weight. q8 reads a step's 256 bytes of codes and has no bias: its B operands are the
// codes themselves (q8_pair), and x's sums go unread. A row's result does not depend on the other rows of its launch
// (its own DPAS chain); the split of K, so the order of its sums, follows the register file the launch runs at.
//
// The kernel and its launch are in sycl_xmx_gemv_kernel.h. This file runs the launches at 128 registers a thread (up
// to 8 rows, q4 at 16) and four chains at 256 (17 to 32 rows), and holds x's preparation and the entry points;
// sycl_quant_gemm.cpp runs the other launches at 256 (large weights up to 8 rows on a discrete card, every weight on
// an integrated GPU, q8 at 16) beside quant_gemm's kernels. IGC's code for a kernel depends on the file it is
// compiled in; each launch is where it ran fastest on the B60 (launch_wide, launch_chains).


#include "backend/sycl/gemm/sycl_xmx_gemv_kernel.h"
#include "util/error.h"

#include <type_traits>

namespace xs::sycl_be {

namespace xmx {

void launch_narrow(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    XS_CHECK(xmx_tiles(m) == 1 && !quant_nibbles(quant_code(parts.w[0])),
             "gemv_quant_xmx: launch_narrow takes q8 at up to 8 rows, not ", m);
    launch_tiles<1, 128, true, false>(q, parts, m, k, compute_units, out);
}

// Four chains (17 to 32 rows) at 256 registers for q8.
void launch_chains(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units, const Out& out) {
    XS_CHECK(xmx_tiles(m) == 4 && !quant_nibbles(quant_code(parts.w[0])),
             "gemv_quant_xmx: launch_chains takes q8 at 17 to 32 rows, not ", m);
    launch_tiles<4, 256, true, false>(q, parts, m, k, compute_units, out);
}

void launch_q4_dispatch(sycl::queue& q, const Parts& parts, int64_t m, int64_t k, int64_t compute_units,
                        const Out& out) {
    if (m <= 4) return launch_q4_rows<4, 128>(q, parts, m, k, compute_units, out);
    if (m <= 8) return launch_q4_rows<8, 128>(q, parts, m, k, compute_units, out);
    if (m <= 16) return launch_q4_rows<16, 128>(q, parts, m, k, compute_units, out);
    return launch_q4_rows<32, 256>(q, parts, m, k, compute_units, out);
}

}  // namespace xmx

namespace {

using xmx::kTk;
using xmx::kTm;
using xmx::kXmxStep;
using xmx::Perm;
using xmx::xmx_tiles;

// x as the kernels' A operand (xmx_prep): xh [M, K] f16, x times AWQ input scales when there are any (null: an f16 x
// read in place), and xs [K / G][R] each row's sum of its f16 values over a group of G columns (R = 8 * xmx_tiles(m),
// zero past M; null: q8, which reads none). A sub-group per row and 256 columns, lane l taking columns l, l + 16, ...
// (each load and store a contiguous run of the sub-group: no alignment asked of x); a group's sum adds its lanes'
// parts over the sub-group. (One work-item per group and row walking its columns, as before, took 10 to 15 us at
// g128 on the B60: a chain of dependent loads.)
template <typename X, int G, Perm P>
void prep_t(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k) {
    constexpr int kRuns = kXmxStep / kTk;  // 16-column runs a block of 256 holds
    constexpr int kPer = kXmxStep / G;     // groups a block holds
    const auto rows = static_cast<size_t>(kTm * xmx_tiles(m));
    const auto blocks = static_cast<size_t>(k / kXmxStep);
    syclex::nd_launch(q, sycl::nd_range<2>(sycl::range<2>(rows, blocks * kSubGroup), sycl::range<2>(1, kSubGroup)),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto row = static_cast<int64_t>(it.get_global_id(0));
        const auto block = static_cast<int64_t>(it.get_group(1));
        const int lane = static_cast<int>(it.get_local_id(1));
        const int64_t c0 = block * kXmxStep + lane;
        // The sums must be of the f16 values the kernel multiplies (1024 scale s cancels against d's). Summing the
        // converted value directly, the compiler folds the conversion pair away and sums x itself: an exclusive or
        // with a zero it cannot know keeps the rounding.
        const auto zero = static_cast<uint16_t>(k >> 40);
        const int64_t src = block * kXmxStep + xmx::perm_column(P, lane);  // the column this lane writes at c0
        float part[kRuns] = {};  // this lane's share of each run's sum
        if (row < m) {
            #pragma unroll
            for (int i = 0; i < kRuns; ++i) {
                const int64_t col = src + i * kTk;
                float v = static_cast<float>(x[row * k + col]);
                if (in_scales != nullptr) v *= in_scales[col];
                const half h = static_cast<half>(v);
                if (xh != nullptr) xh[row * k + c0 + i * kTk] = h;
                part[i] = static_cast<float>(
                    sycl::bit_cast<half>(static_cast<uint16_t>(sycl::bit_cast<uint16_t>(h) ^ zero)));
            }
        }
        if (xs == nullptr) return;
        const sycl::sub_group sg = it.get_sub_group();
        #pragma unroll
        for (int g = 0; g < kPer; ++g) {
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < kRuns / kPer; ++i) s += part[g * (kRuns / kPer) + i];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (lane == 0) xs[(block * kPer + g) * static_cast<int64_t>(rows) + row] = s;
        }
    });
}

template <typename X, Perm P>
void prep_p(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k, int group) {
    switch (group) {
        case 16: return prep_t<X, 16, P>(q, x, in_scales, xh, xs, m, k);
        case 32: return prep_t<X, 32, P>(q, x, in_scales, xh, xs, m, k);
        case 64: return prep_t<X, 64, P>(q, x, in_scales, xh, xs, m, k);
        default: return prep_t<X, 128, P>(q, x, in_scales, xh, xs, m, k);
    }
}

template <typename X>
void prep(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k, int group,
          Perm perm) {
    switch (perm) {
        case Perm::None: return prep_p<X, Perm::None>(q, x, in_scales, xh, xs, m, k, group);
        case Perm::Q4: return prep_p<X, Perm::Q4>(q, x, in_scales, xh, xs, m, k, group);
        case Perm::Q8: return prep_p<X, Perm::Q8>(q, x, in_scales, xh, xs, m, k, group);
    }
}

// Panel-major activation prep for Q4 Multi/GLU XMX GEMV:
// - Normal layout (rows >= 8): xh[panel][row][128]
// - Folded 4-row layout (rows == 4): xh[panel][row][2][64] so one m8k16 2D load supplies two K-tiles.
// Launches 1 sub-group per (row, chunk) so small-K shapes (e.g. K=2560, M=4) keep full Xe-core occupancy.
template <typename X, int G>
void prep_q4_t(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k) {
    constexpr int kPanel = xmx::kQ4Panel;
    constexpr int kSpan = G == 32 ? 64 : G;
    constexpr int kRuns = kSpan / kTk;
    constexpr int kGroups = kSpan / G;
    constexpr int kGroupRuns = G / kTk;
    const int rows = xmx::q4_rows(m);
    const auto chunks = static_cast<size_t>(k / kSpan);

    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(m), chunks * kSubGroup),
                                     sycl::range<2>(1, kSubGroup)),
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int row = static_cast<int>(it.get_group(0));
        const int chunk = static_cast<int>(it.get_group(1));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int first = chunk * kSpan;
        const int panel = first / kPanel;
        const int within = first & (kPanel - 1);
        const int src_lane = xmx::perm_column(Perm::Q4, lane);
        const size_t src_base = static_cast<size_t>(row) * static_cast<size_t>(k);
        const size_t dst_base = (static_cast<size_t>(panel) * static_cast<size_t>(m) + static_cast<size_t>(row)) * kPanel;
        const auto zero = static_cast<uint16_t>(k >> 40);

        float part[kRuns];
        #pragma unroll
        for (int i = 0; i < kRuns; ++i) {
            const int src_col = first + i * kTk + src_lane;
            float v = static_cast<float>(x[src_base + static_cast<size_t>(src_col)]);
            if (in_scales != nullptr) v *= in_scales[src_col];
            const half h = static_cast<half>(v);
            const int run = within / kTk + i;
            const int dst_col = rows == 4 ? ((run & 1) * (kPanel / 2) + (run >> 1) * kTk + lane) : (run * kTk + lane);
            xh[dst_base + static_cast<size_t>(dst_col)] = h;
            const uint16_t bits = sycl::bit_cast<uint16_t>(h);
            part[i] = static_cast<float>(sycl::bit_cast<half>(static_cast<uint16_t>(bits ^ zero)));
        }

        #pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < kGroupRuns; ++j) sum += part[g * kGroupRuns + j];
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) {
                const size_t gidx = static_cast<size_t>(chunk) * kGroups + g;
                float* const dst = xs + gidx * static_cast<size_t>(rows);
                dst[row] = sum;
                for (int r = row + static_cast<int>(m); r < rows; r += static_cast<int>(m)) dst[r] = 0.0f;
            }
        }
    });
}

template <typename X>
void prep_q4(sycl::queue& q, const X* x, const float* in_scales, half* xh, float* xs, int64_t m, int64_t k, int group) {
    switch (group) {
        case 32: return prep_q4_t<X, 32>(q, x, in_scales, xh, xs, m, k);
        case 64: return prep_q4_t<X, 64>(q, x, in_scales, xh, xs, m, k);
        default: return prep_q4_t<X, 128>(q, x, in_scales, xh, xs, m, k);
    }
}

// 128 registers a thread where the chains fit (8 rows; q4 at 16) and the weights are not large: twice the threads in
// flight, and no switch of the register file between it and the elementwise kernels around it, which on the B60
// costs about 5 us a launch (an empty kernel: 5.6 us at 256 behind one at 128, 1.0 at 128). Large weights at up to 8
// rows (`wide`: XmxDevice::wide_from; on the Arc B390 every weight) and the other row counts run at 256.
void gemv_xmx(sycl::queue& q, const xmx::Parts& parts, int64_t m, int64_t k, const XmxDevice& dev,
              const xmx::Out& out) {
    const bool q8 = !quant_nibbles(quant_code(parts.w[0]));
    if (!q8) {
        xmx::launch_q4_dispatch(q, parts, m, k, dev.compute_units, out);
        return;
    }
    const int tiles = xmx::xmx_tiles(m);
    int64_t elements = 0;
    for (int j = 0; j < parts.count; ++j) elements += parts.n[j] * k;
    const bool wide = elements >= dev.wide_from;
    if (tiles == 4) {
        xmx::launch_chains(q, parts, m, k, dev.compute_units, out);
    } else if ((tiles == 1 && wide) || (tiles == 2 && q8)) {
        xmx::launch_wide(q, parts, m, k, dev.compute_units, out);
    } else {
        xmx::launch_narrow(q, parts, m, k, dev.compute_units, out);
    }
}

bool xmx_weights_fit(const QuantWeight* const* ws, const int64_t* ns, int count, int64_t k) {
    if (count < 1 || count > kQuantGemvParts || k % kXmxStep != 0 || k * 2 >= (int64_t{1} << 24)) return false;
    const QuantWeight& first = *ws[0];
    for (int j = 0; j < count; ++j) {
        const QuantWeight& w = *ws[j];
        // codes and a step's scales and biases read as aligned vectors (each row's start is, given K)
        const bool aligned = block_load_aligned(w.codes) && reinterpret_cast<uintptr_t>(w.scales) % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(w.biases) % 16 == 0;
        if (w.block != nullptr || quant_code(w) != quant_code(first) ||
            (w.group != 32 && w.group != 64 && w.group != 128) || w.group != first.group ||
            (w.input_scales != nullptr) != (first.input_scales != nullptr) || ns[j] % kSubGroup != 0 || ns[j] <= 0 ||
            !aligned)
            return false;
    }
    return true;
}

// x for the parts of a launch: one prepared x shared by all, unless they carry AWQ input scales, which make each
// part's x its own; an f16 x that the 2D block loads can read in place (64-byte aligned, no input scales) is not
// copied, and then only q4 needs a launch (for the sums).
template <typename X>
void prep_parts(sycl::queue& q, const X* x, xmx::Parts& p, int64_t m, int64_t k, void* scratch) {
    const int group = static_cast<int>(p.w[0].group);
    const bool q4 = quant_nibbles(quant_code(p.w[0]));
    for (int j = 0; j < p.count; ++j) {
        if (j > 0 && p.w[j].input_scales == nullptr) {
            p.xh[j] = p.xh[0];
            p.xs[j] = p.xs[0];
            continue;
        }
        char* at = static_cast<char*>(scratch) + j * xmx_prep_bytes(m, k, group);
        auto* xh = reinterpret_cast<half*>(at);
        float* xs = q4 ? reinterpret_cast<float*>(at + xmx_x_bytes(m, k)) : nullptr;
        if (q4) {
            prep_q4<X>(q, x, p.w[j].input_scales, xh, xs, m, k, group);
        } else {
            prep<X>(q, x, p.w[j].input_scales, xh, xs, m, k, group, Perm::Q8);
        }
        p.xh[j] = xh;
        p.xs[j] = xs;
    }
}

}  // namespace

size_t xmx_x_bytes(int64_t m, int64_t k) {
    return (static_cast<size_t>(m * k) * sizeof(half) + 63) / 64 * 64;
}

size_t xmx_prep_bytes(int64_t m, int64_t k, int group) {
    const auto rows = static_cast<size_t>(kTm * xmx_tiles(m));
    return xmx_x_bytes(m, k) + (static_cast<size_t>(k / group) * rows * sizeof(float) + 63) / 64 * 64;
}

void xmx_prep(sycl::queue& q, const float* x, const float* in_scales, void* out, int64_t m, int64_t k, int group) {
    auto* xh = static_cast<half*>(out);
    auto* xs = reinterpret_cast<float*>(static_cast<char*>(out) + xmx_x_bytes(m, k));
    XS_CHECK(group == 16 || group == 32 || group == 64 || group == 128, "xmx_prep: a group of ", group);
    prep<float>(q, x, in_scales, xh, xs, m, k, group, Perm::None);
}

template <typename Y>
bool gemv_quant_xmx_fits(const QuantPart<Y>* parts, int count, int64_t k) {
    if (count < 1 || count > kQuantGemvParts) return false;
    const QuantWeight* ws[kQuantGemvParts];
    int64_t ns[kQuantGemvParts];
    for (int j = 0; j < count; ++j) {
        ws[j] = &parts[j].w;
        ns[j] = parts[j].n;
    }
    return xmx_weights_fit(ws, ns, count, k);
}

size_t gemv_quant_xmx_scratch(const QuantWeight& w, int count, int64_t m, int64_t k) {
    return (w.input_scales != nullptr ? count : 1) * xmx_prep_bytes(m, k, static_cast<int>(w.group));
}

template <typename X, typename Y>
void gemv_quant_xmx(sycl::queue& q, const X* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                    const XmxDevice& dev, void* scratch, bool add) {
    constexpr bool kHalfY = std::is_same_v<Y, half>;
    XS_CHECK(m >= 1 && m <= kXmxMaxRows && gemv_quant_xmx_fits(parts, count, k) && block_load_aligned(scratch) &&
                 !(add && kHalfY),
             "gemv_quant_xmx: ", count, " parts of K ", k, " at ", m, " rows do not fit");
    xmx::Parts p;
    p.count = count;
    for (int j = 0; j < count; ++j) {
        p.w[j] = parts[j].w;
        p.y[j] = parts[j].y;
        p.n[j] = parts[j].n;
    }
    const xmx::Out out{kHalfY, add, -1};
    if (count == 1 && quant_nibbles(quant_code(p.w[0]))) {
        xmx::launch_q4_single<X, Y>(q, x, p.w[0], parts[0].y, m, parts[0].n, k, dev.compute_units, scratch, add);
        return;
    }
    prep_parts(q, x, p, m, k, scratch);
    gemv_xmx(q, p, m, k, dev, out);
}

bool gemv_quant_xmx_glu_fits(const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, int64_t n, int64_t k) {
    const QuantWeight* ws[2] = {&wg, &wu};
    const int64_t ns[2] = {n, n};
    return (act == UnaryOp::Silu || act == UnaryOp::GeluTanh || act == UnaryOp::Sigmoid) &&
           xmx_weights_fit(ws, ns, 2, k);
}

template <typename X, typename Y>
void gemv_quant_xmx_glu(sycl::queue& q, const X* x, const QuantWeight& wg, const QuantWeight& wu, UnaryOp act, Y* y,
                        int64_t m, int64_t n, int64_t k, const XmxDevice& dev, void* scratch) {
    XS_CHECK(m >= 1 && m <= kXmxMaxRows && gemv_quant_xmx_glu_fits(wg, wu, act, n, k) && block_load_aligned(scratch),
             "gemv_quant_xmx_glu: [", n, ", ", k, "] at ", m, " rows does not fit");
    xmx::Parts p;
    p.count = 2;
    p.w[0] = wg;
    p.w[1] = wu;
    p.y[0] = p.y[1] = y;
    p.n[0] = p.n[1] = n;
    const xmx::Out out{std::is_same_v<Y, half>, false, static_cast<int>(act)};
    prep_parts(q, x, p, m, k, scratch);
    gemv_xmx(q, p, m, k, dev, out);
}

template bool gemv_quant_xmx_fits<float>(const QuantPart<float>*, int, int64_t);
template bool gemv_quant_xmx_fits<half>(const QuantPart<half>*, int, int64_t);
template void gemv_quant_xmx<float, float>(sycl::queue&, const float*, const QuantPart<float>*, int, int64_t, int64_t,
                                           const XmxDevice&, void*, bool);
template void gemv_quant_xmx<half, float>(sycl::queue&, const half*, const QuantPart<float>*, int, int64_t, int64_t,
                                          const XmxDevice&, void*, bool);
template void gemv_quant_xmx<float, half>(sycl::queue&, const float*, const QuantPart<half>*, int, int64_t, int64_t,
                                          const XmxDevice&, void*, bool);
template void gemv_quant_xmx<half, half>(sycl::queue&, const half*, const QuantPart<half>*, int, int64_t, int64_t,
                                         const XmxDevice&, void*, bool);
template void gemv_quant_xmx_glu<float, float>(sycl::queue&, const float*, const QuantWeight&, const QuantWeight&,
                                               UnaryOp, float*, int64_t, int64_t, int64_t, const XmxDevice&, void*);
template void gemv_quant_xmx_glu<half, float>(sycl::queue&, const half*, const QuantWeight&, const QuantWeight&,
                                              UnaryOp, float*, int64_t, int64_t, int64_t, const XmxDevice&, void*);
template void gemv_quant_xmx_glu<float, half>(sycl::queue&, const float*, const QuantWeight&, const QuantWeight&,
                                              UnaryOp, half*, int64_t, int64_t, int64_t, const XmxDevice&, void*);
template void gemv_quant_xmx_glu<half, half>(sycl::queue&, const half*, const QuantWeight&, const QuantWeight&, UnaryOp,
                                             half*, int64_t, int64_t, int64_t, const XmxDevice&, void*);

}  // namespace xs::sycl_be

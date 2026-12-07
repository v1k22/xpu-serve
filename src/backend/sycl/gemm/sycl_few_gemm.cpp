// Few-row GEMMs on the matrix engines for shapes bound by streaming the weight (π0.5's action expert: 50 rows):
// y [M, N] = x [M, K] (f16) @ W^T for f16 weights packed once (few_gemm_pack, few_gemm_pack_geglu), the epilogue fused:
// several weights of one x in one launch, each its own output, N and dtype (parts: q, k and v); a gated residual
// out_f32 = r + g[n] * acc (a flow step's gated residual updates); gelu_tanh(gate) * up in f16 (a GeGLU pair).
//
// Packed layout: the weight as a surface of rows of 16 dwords; a B tile (16 features x 16 K in DPAS order) is 8
// rows. Feature tiles go NQ to a work-group, whose `split` sub-groups take runs of L K steps (unit u = group * split
// + sub-group, U units); the surface holds, for j = 0.., the j-th step of every unit in unit order, so all the
// device's sub-groups read one sliding window of the weight and each takes a step's NQ tiles in one 2D block load.
// GeGLU: tile 2j holds gate features 16 j.., tile 2j + 1 the up features of the same 16 (NQ 2).
//
// A sub-group holds acc[MT row tiles of 8][NQ] (rows past M read as zero), its next RD steps of weight tiles in a
// ring of registers and x one step ahead, and prefetches PD steps further into L1. With a K split the partial sums
// meet in local memory and are added in split order (the same result every run); each sub-group finishes some tiles.
// On the Arc B390 at 50 rows (weights from memory): q, k, v 51.9 us (101 GB/s, one launch for three), the output
// projection with its gated residual 43.0, gate and up with the GeGLU 156.8 (107 GB/s), the down projection with
// its gated residual 79.9 (105 GB/s), a layer 331.6 us against oneMKL and its elementwise passes' 362.6.

#include <algorithm>
#include <cstdint>
#include <span>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {
namespace few {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kL1L3 = 4;  // prefetch into L1 and L3
enum Epi { FEW_PARTS = 0, FEW_RESIDUAL = 1, FEW_GEGLU = 2 };

// ---- packing (once, at load) ---------------------------------------------------------------------------------------
// Schedule: a work-group per group of NQ feature tiles, its `split` sub-groups take runs of L = ceil(steps / split)
// K steps. Unit u = group * split + sub-group; there are U units. The packed weight stores, for j = 0.., the j-th step
// of every unit in unit order: all sub-groups of the device read one sliding window of the weight (DRAM pages stay
// open), each its own NQ tiles a step, one 2D block load.
inline int few_split(int groups, int steps, int target = 256, int min_steps = 8, int max_split = 16) {
    int s = std::max(1, (target + groups / 2) / std::max(groups, 1));
    s = std::min({s, max_split, std::max(1, steps / min_steps)});
    return s;
}
inline FewLayout few_layout(int64_t n_packed, int64_t k, int nq, int split = 0) {
    FewLayout l;
    l.nq = nq;
    l.steps = static_cast<int>(k / 16);
    const int groups = static_cast<int>(n_packed / (16 * nq));
    l.split = split > 0 ? split : few_split(groups, l.steps);
    l.L = (l.steps + l.split - 1) / l.split;
    l.U = groups * l.split;
    l.rows = static_cast<int64_t>(l.L) * l.U * nq * 8;
    return l;
}
inline size_t few_packed_bytes(const FewLayout& l) {
    return static_cast<size_t>(l.rows) * 64;
}
// surface row of tile t (packed feature tile), K step s
inline int64_t few_row(const FewLayout& l, int64_t t, int64_t s) {
    const int64_t u = (t / l.nq) * l.split + s / l.L, j = s % l.L;
    return ((j * l.U + u) * l.nq + t % l.nq) * 8;
}

// Packs `count` weights [ns[i], K] (each ns[i] a multiple of 16 * nq) one after another (packed features in order).
inline void few_pack(sycl::queue& q, const half* const* ws, const int64_t* ns, int count, int64_t k, const FewLayout& l,
                     void* packed) {
    auto* wp = static_cast<uint32_t*>(packed);
    const int64_t steps = k / 16;
    int64_t t0 = 0;
    for (int i = 0; i < count; ++i) {
        const half* w = ws[i];
        const int64_t tiles = ns[i] / 16;
        const int64_t tb = t0;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(tiles * steps * 128)), [=](sycl::id<1> id) {
            const int64_t o = static_cast<int64_t>(id[0]);
            const int64_t c = o % 16, r = (o / 16) % 8, s = (o / 128) % steps, tl = o / (128 * steps);
            const half* src = w + (tl * 16 + c) * k + s * 16 + 2 * r;
            wp[(few_row(l, tb + tl, s) + r) * 16 + c] =
                sycl::bit_cast<uint16_t>(src[0]) | (uint32_t{sycl::bit_cast<uint16_t>(src[1])} << 16);
        });
        t0 += tiles;
    }
}

// Gate and up [n, K] interleaved per 16 features (tile 2j gate, 2j + 1 up); l = few_layout(2 n, k, 2).
inline void few_pack_geglu(sycl::queue& q, const half* wg, const half* wu, int64_t n, int64_t k, const FewLayout& l,
                           void* packed) {
    auto* wp = static_cast<uint32_t*>(packed);
    const int64_t steps = k / 16;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(2 * n / 16 * steps * 128)), [=](sycl::id<1> id) {
        const int64_t o = static_cast<int64_t>(id[0]);
        const int64_t c = o % 16, r = (o / 16) % 8, s = (o / 128) % steps, t = o / (128 * steps);
        const half* src = ((t & 1) ? wu : wg) + ((t / 2) * 16 + c) * k + s * 16 + 2 * r;
        wp[(few_row(l, t, s) + r) * 16 + c] =
            sycl::bit_cast<uint16_t>(src[0]) | (uint32_t{sycl::bit_cast<uint16_t>(src[1])} << 16);
    });
}

// ---- kernel -------------------------------------------------------------------------------------------------------
struct FewParams {
    const half* x = nullptr;
    int m = 0, k = 0, steps = 0;
    const uint32_t* w = nullptr;
    int wrows = 0;     // rows of the packed surface
    int split = 1;     // sub-groups a work-group (K split)
    int L = 0, U = 0;  // steps a sub-group, units (few_layout)
    // FEW_PARTS: packed features [pbeg[p], pbeg[p + 1]) go to pout[p] ([M, pbeg[p+1] - pbeg[p]], f16 if pf16[p])
    int nparts = 0;
    int pbeg[5] = {};
    void* pout[4] = {};
    int pf16[4] = {};
    // FEW_RESIDUAL
    float* out = nullptr;
    const float* r = nullptr;
    const float* g = nullptr;
    int n = 0;
    // FEW_GEGLU
    half* oh = nullptr;
    int nout = 0;
};

inline float gelu_mul(float g, float u) {  // gelu_tanh(g) * u = g * sigmoid(2 c (g + 0.044715 g^3)) * u
    constexpr float a = 2.0f * 1.4426950408889634f * 0.7978845608028654f;
    constexpr float b = a * 0.044715f;
    const float t = g * sycl::fma(b, g * g, a);
    return g * u * sycl::native::recip(1.0f + sycl::native::exp2(-t));
}

// MT row tiles of 8 rows (from row 0) by 16 K columns (from x) of x [M, K]: loads of 32, 16, 8 rows.
template <int MT, int I = 0>
inline void load_a(long base, int w, int h, int xc, short8_v (&a)[MT]) {
    if constexpr (I < MT) {
        const int2_v c = {xc, 8 * I};
        if constexpr (MT - I >= 4) {
            const ushort32_v t = __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            }
            load_a<MT, I + 4>(base, w, h, xc, a);
        } else if constexpr (MT - I >= 2) {
            const ushort16_v t = __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(base, w, h, w, c);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    a[I + j][r] = static_cast<short>(t[8 * j + r]);
            }
            load_a<MT, I + 2>(base, w, h, xc, a);
        } else {
            const ushort8_v t = __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(base, w, h, w, c);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                a[I][r] = static_cast<short>(t[r]);
        }
    }
}

template <int NQ>
inline void load_b(long base, int h, int y, int8_v (&b)[NQ]) {
    if constexpr (NQ == 1) {
        const uint8_v t = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(base, 63, h, 63, int2_v{0, y});
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            b[0][i] = static_cast<int>(t[i]);
    } else {
        static_assert(NQ == 2);
        const uint16_v t = __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(base, 63, h, 63, int2_v{0, y});
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b[0][i] = static_cast<int>(t[i]);
            b[1][i] = static_cast<int>(t[8 + i]);
        }
    }
}

template <int NQ>
inline void prefetch_b(long base, int h, int y) {
    if constexpr (NQ == 1)
        __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(base, 63, h, 63, int2_v{0, y}, kL1L3);
    else
        __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(base, 63, h, 63, int2_v{0, y}, kL1L3);
}

template <int MT, int NQ, int EPI, int PD, int RD = (NQ == 1 ? 4 : 2)>
struct FewKernel {
    static_assert(RD % 2 == 0, "A buffers alternate with the step parity");
    static constexpr int kTiles = MT * NQ;
    FewParams p;
    sycl::local_accessor<float, 1> red;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    // epilogue of tile (i, q) holding v (element r = row 8 i + r, lane = feature); for GEGLU q = 0 with vu the up tile
    inline void epilogue(int fg, int lane, int i, int q, const float8_v& v, const float8_v& vu) const {
        if constexpr (EPI == FEW_PARTS) {
            // the work-group's part (parts are whole groups); constant indexes only: no private arrays
            const int g0 = fg * NQ * 16;
            const bool in1 = p.nparts > 1 && g0 >= p.pbeg[1], in2 = p.nparts > 2 && g0 >= p.pbeg[2],
                       in3 = p.nparts > 3 && g0 >= p.pbeg[3];
            const int beg = in3 ? p.pbeg[3] : in2 ? p.pbeg[2] : in1 ? p.pbeg[1] : p.pbeg[0];
            const int end = in3 ? p.pbeg[4] : in2 ? p.pbeg[3] : in1 ? p.pbeg[2] : p.pbeg[1];
            void* const po = in3 ? p.pout[3] : in2 ? p.pout[2] : in1 ? p.pout[1] : p.pout[0];
            const int f16 = in3 ? p.pf16[3] : in2 ? p.pf16[2] : in1 ? p.pf16[1] : p.pf16[0];
            const int np = end - beg;
            const int col = g0 + q * 16 + lane - beg;
            if (f16) {
                half* o = static_cast<half*>(po);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = 8 * i + r;
                    if (row < p.m) o[static_cast<int64_t>(row) * np + col] = static_cast<half>(v[r]);
                }
            } else {
                float* o = static_cast<float*>(po);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = 8 * i + r;
                    if (row < p.m) o[static_cast<int64_t>(row) * np + col] = v[r];
                }
            }
        } else if constexpr (EPI == FEW_RESIDUAL) {
            const int nc = fg * NQ * 16 + q * 16 + lane;
            const float gg = p.g[nc];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = 8 * i + r;
                if (row < p.m) {
                    const int64_t o = static_cast<int64_t>(row) * p.n + nc;
                    p.out[o] = p.r[o] + gg * v[r];
                }
            }
        } else {
            const int f = fg * 16 + lane;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = 8 * i + r;
                if (row < p.m) p.oh[static_cast<int64_t>(row) * p.nout + f] = static_cast<half>(gelu_mul(v[r], vu[r]));
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int fg = static_cast<int>(it.get_group(0));
        const int steps = p.steps;
        const int s0 = sgid * p.L;
        const int s1 = sycl::min(steps, s0 + p.L);
        const int unit = fg * p.split + sgid;
        const long xb = reinterpret_cast<long>(p.x);
        const int xw = p.k * 2 - 1, xh = p.m - 1;
        const long wb = reinterpret_cast<long>(p.w);
        const int wh = p.wrows - 1;
        auto brow = [&](int s) { return (((s - s0) * p.U + unit) * NQ) * 8; };

        float8_v acc[MT][NQ];
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            #pragma unroll
            for (int q = 0; q < NQ; ++q)
                acc[i][q] = 0.0f;
        }
        // B tiles RD steps ahead in a ring of registers (RD loads in flight a sub-group), A one step ahead; PD > 0
        // adds L1 prefetches PD steps past the ring
        if (s0 < s1) {
            short8_v a[2][MT];
            int8_v b[RD][NQ];
            #pragma unroll
            for (int d = 0; d < RD; ++d) {
                if (s0 + d < s1) load_b<NQ>(wb, wh, brow(s0 + d), b[d]);
            }
            if constexpr (PD > 0) {
                #pragma unroll
                for (int d = 0; d < PD; ++d) {
                    if (s0 + RD + d < s1) prefetch_b<NQ>(wb, wh, brow(s0 + RD + d));
                }
            }
            load_a<MT>(xb, xw, xh, s0 * 16, a[0]);
            for (int s = s0; s < s1; s += RD) {
                #pragma unroll
                for (int d = 0; d < RD; ++d) {
                    const int st = s + d;
                    if (st < s1) {
                        if (st + 1 < s1) load_a<MT>(xb, xw, xh, (st + 1) * 16, a[(d + 1) & 1]);
                        if constexpr (PD > 0) {
                            if (st + RD + PD < s1) prefetch_b<NQ>(wb, wh, brow(st + RD + PD));
                        }
                        #pragma unroll
                        for (int q = 0; q < NQ; ++q) {
                            #pragma unroll
                            for (int i = 0; i < MT; ++i)
                                acc[i][q] =
                                    __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[i][q], a[d & 1][i], b[d][q]);
                        }
                        if (st + RD < s1) load_b<NQ>(wb, wh, brow(st + RD), b[d]);
                    }
                }
            }
        }

        if (p.split == 1) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (EPI == FEW_GEGLU) {
                    epilogue(fg, lane, i, 0, acc[i][0], acc[i][1]);
                } else {
                    #pragma unroll
                    for (int q = 0; q < NQ; ++q)
                        epilogue(fg, lane, i, q, acc[i][q], acc[i][q]);
                }
            }
            return;
        }
        // ---- K split: partials meet in SLM ([split][tile][128], register order), each sub-group finishes some tiles
        float* rb = red.template get_multi_ptr<sycl::access::decorated::no>().get();
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float* d = rb + ((sgid * MT + i) * NQ + q) * 128;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    d[r * 16 + lane] = acc[i][q][r];
            }
        }
        sycl::group_barrier(it.get_group());
        constexpr int kUnits = EPI == FEW_GEGLU ? MT : kTiles;
        for (int u = sgid; u < kUnits; u += p.split) {
            float8_v v0 = 0.0f, v1 = 0.0f;
            const int t0 = EPI == FEW_GEGLU ? u * 2 : u;
            for (int s = 0; s < p.split; ++s) {
                const float* src = rb + (s * kTiles + t0) * 128;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    v0[r] += src[r * 16 + lane];
                if constexpr (EPI == FEW_GEGLU) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        v1[r] += src[128 + r * 16 + lane];
                }
            }
            if constexpr (EPI == FEW_GEGLU)
                epilogue(fg, lane, u, 0, v0, v1);
            else
                epilogue(fg, lane, u / NQ, u % NQ, v0, v0);
        }
    }
};

template <int MT, int NQ, int EPI, int PD>
void few_launch(sycl::queue& q, const FewParams& p, int groups) {
    using K = FewKernel<MT, NQ, EPI, PD>;
    const int split = p.split;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(split > 1 ? static_cast<size_t>(split) * K::kTiles * 128 : 1),
                                           h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(groups) * split * kSg, static_cast<size_t>(split) * kSg),
                       K{p, red});
    });
}

template <int NQ, int EPI, int PD>
void few_dispatch_m(sycl::queue& q, const FewParams& p, int groups) {
    const int mt = (p.m + 7) / 8;
    if (mt <= 2) return few_launch<2, NQ, EPI, PD>(q, p, groups);
    if (mt <= 4) return few_launch<4, NQ, EPI, PD>(q, p, groups);
    if (mt <= 7) return few_launch<7, NQ, EPI, PD>(q, p, groups);
    return few_launch<8, NQ, EPI, PD>(q, p, groups);
}

}  // namespace few
}  // namespace

FewLayout few_gemm_layout(int64_t n_packed, int64_t k, int nq) {
    return few::few_layout(n_packed, k, nq);
}

size_t few_gemm_bytes(const FewLayout& l) {
    return few::few_packed_bytes(l);
}

bool few_gemm_fits(int64_t m, int64_t n_packed, int64_t k, int nq) {
    return m > kGemvMaxRows && m <= kQuantGemmMaxRows && n_packed > 0 && n_packed % (16 * nq) == 0 && k % 16 == 0 &&
           k * 2 >= 64 && k * 2 < (int64_t{1} << 24) &&
           few_gemm_bytes(few::few_layout(n_packed, k, nq)) / 64 < (int64_t{1} << 24);
}

void few_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                   const FewLayout& l, void* packed) {
    few::few_pack(q, w.data(), ns.data(), static_cast<int>(w.size()), k, l, packed);
}

void few_gemm_pack_geglu(sycl::queue& q, const half* wg, const half* wu, int64_t n, int64_t k, const FewLayout& l,
                         void* packed) {
    few::few_pack_geglu(q, wg, wu, n, k, l, packed);
}

void few_gemm_parts(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    std::span<const FewOut> outs) {
    XS_CHECK(l.nq == 1 && !outs.empty() && outs.size() <= 4, "few_gemm_parts: ", outs.size(), " parts");
    few::FewParams p;
    p.x = x;
    p.m = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.steps = static_cast<int>(k / 16);
    p.w = static_cast<const uint32_t*>(packed);
    int64_t n = 0;
    p.nparts = static_cast<int>(outs.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        p.pbeg[i] = static_cast<int>(n);
        p.pout[i] = outs[i].y;
        p.pf16[i] = outs[i].f16 ? 1 : 0;
        n += outs[i].n;
    }
    for (size_t i = outs.size(); i < 5; ++i)
        p.pbeg[i] = static_cast<int>(n);
    p.wrows = static_cast<int>(l.rows);
    p.split = l.split;
    p.L = l.L;
    p.U = l.U;
    few::few_dispatch_m<1, few::FEW_PARTS, 2>(q, p, static_cast<int>(n / 16));
}

void few_gemm_residual(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                       int64_t n, const float* r, const float* g, float* out) {
    XS_CHECK(l.nq == 1, "few_gemm_residual: a layout of one feature tile a group");
    few::FewParams p;
    p.x = x;
    p.m = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.steps = static_cast<int>(k / 16);
    p.w = static_cast<const uint32_t*>(packed);
    p.wrows = static_cast<int>(l.rows);
    p.split = l.split;
    p.L = l.L;
    p.U = l.U;
    p.out = out;
    p.r = r;
    p.g = g;
    p.n = static_cast<int>(n);
    few::few_dispatch_m<1, few::FEW_RESIDUAL, 2>(q, p, static_cast<int>(n / 16));
}

void few_gemm_geglu(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    int64_t n, half* out) {
    XS_CHECK(l.nq == 2, "few_gemm_geglu: a layout of a gate and an up tile a group");
    few::FewParams p;
    p.x = x;
    p.m = static_cast<int>(m);
    p.k = static_cast<int>(k);
    p.steps = static_cast<int>(k / 16);
    p.w = static_cast<const uint32_t*>(packed);
    p.wrows = static_cast<int>(l.rows);
    p.split = l.split;
    p.L = l.L;
    p.U = l.U;
    p.oh = out;
    p.nout = static_cast<int>(n);
    few::few_dispatch_m<2, few::FEW_GEGLU, 2>(q, p, static_cast<int>(n / 16));
}

}  // namespace xs::sycl_be

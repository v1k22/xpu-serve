#pragma once

// The GEMM family of the SYCL backend's kernels: GEMVs that read each weight once for up to kGemvMaxRows rows (f16 /
// f32 weights, a pack's q8 / q4, and on the matrix engines), the quantized matmuls of more rows on the matrix engines
// (quant_gemm, quant_gemm_tiled), a quantized weight written out for oneMKL's GEMM, SignMatMul, and the f16 GEMMs
// over weights packed once (packed_gemm, few_gemm, geglu_gemm). gemm/sycl_matmul.h picks among them; the GGUF block
// formats have kernels of their own (gemm/block/).

#include <cstddef>
#include <cstdint>
#include <span>

#include <sycl/sycl.hpp>

#include "backend/sycl/core/sycl_core.h"

namespace xs::sycl_be {

// y [M, N] = x [M, K] @ w [N, K]^T for M <= kGemvMaxRows, reading each weight once.
inline constexpr int64_t kGemvMaxRows = 8;
template <typename W>
void gemv(sycl::queue& q, const float* x, const W* w, float* y, int64_t m, int64_t n, int64_t k);

// y [M, N] = x [M, K] @ dequant(w)^T for M <= kGemvMaxRows; K a multiple of 32.
void gemv_quant(sycl::queue& q, const float* x, const QuantWeight& w, float* y, int64_t m, int64_t n, int64_t k);
// Up to kQuantGemvParts weights that read the same x, in one launch: y_p [M, N_p] = x @ dequant(w_p)^T. The parts
// match in how their codes read and in carrying AWQ input scales (quant_gemv_parts_match); groups and N may differ.
inline constexpr int kQuantGemvParts = 4;
template <typename Y>
struct QuantPart {
    QuantWeight w;
    Y* y = nullptr;
    int64_t n = 0;
};
using QuantGemvPart = QuantPart<float>;
bool quant_gemv_parts_match(const QuantWeight& a, const QuantWeight& b);
// Under this many output rows in all (and a K of at least two lane strides a sub-group) the sub-groups of a
// work-group split K instead of taking rows of their own, which would leave most of the device idle.
inline constexpr int64_t kQuantSplitRows = 512;
void gemv_quant_parts(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k);
// The same on the matrix engines (sycl_quant_gemm.cpp; needs xmx_device): streaming the weight costs about the same
// at any M up to kGemvMaxRows, where the GEMV's arithmetic grows with M (it stays ahead at one or two rows). Parts
// all q4 or all q8, of one group size (32, 64 or 128) and AWQ-ness, N a multiple of 16 and K of 256
// (gemv_quant_xmx_fits). `scratch` (gemv_quant_xmx_scratch bytes, 64-byte aligned) holds x in f16 and its group sums
// while the launch runs.
bool gemv_quant_xmx_fits(const QuantGemvPart* parts, int count, int64_t k);
size_t gemv_quant_xmx_scratch(const QuantGemvPart* parts, int count, int64_t m, int64_t k);
void gemv_quant_xmx(sycl::queue& q, const float* x, const QuantGemvPart* parts, int count, int64_t m, int64_t k,
                    int64_t compute_units, void* scratch);
// The same for kGemvMaxRows < M <= kQuantGemmMaxRows on the matrix engines (sycl_quant_gemm.cpp; needs xmx_device),
// x in f16: the weight is read once and dequantized on the way. `slices` sub-groups of a work-group divide K and add
// their partial sums in local memory (quant_gemm_slices picks enough to keep the memory busy).
inline constexpr int64_t kQuantGemmMaxRows = 64;
inline constexpr int64_t kQuantGemmMaxSlices = 8;
// The matrix-engine kernels read x by 2D block loads: its base 64-byte aligned (the *_fits checks cover the shapes and
// the weight).
bool block_load_aligned(const void* x);
bool quant_gemm_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w);
int64_t quant_gemm_slices(int64_t m, int64_t n, int64_t k, int64_t compute_units);
// With `add` the kernels add their product into y (a residual folded in) instead of storing it.
template <typename Y>
void quant_gemm(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                int64_t slices, bool add = false);
// Up to kQuantGemvParts weights that read the same x, in one launch (a launch costs about what streaming a megabyte
// does, so attention's q, k and v or an MLP's gate and up share one): parts that match as for the GEMV
// (quant_gemv_parts_match), each fitting quant_gemm; `slices` from quant_gemm_slices of their N together.
template <typename Y>
void quant_gemm_parts(sycl::queue& q, const half* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                      int64_t slices);
// The same for any number of rows (needs xmx_device): a work-group dequantizes each weight tile once into local
// memory for 512 rows, so the weight is read once per 512 rows and never written out in f16.
bool quant_gemm_tiled_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w);
template <typename Y>
void quant_gemm_tiled(sycl::queue& q, const half* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k,
                      bool add = false);

// out [N, K] = dequant(w) as f16 or f32, for the GEMM path.
template <typename T>
void dequantize(sycl::queue& q, const QuantWeight& w, T* out, int64_t n, int64_t k);

// SignMatMul (graph.h): y [M, N] = x [M, K] @ w^T for the one-bit weight of signs [N, K / 32] and scales [N], meant
// for a row or two of x. x is rounded to 12 bits of each row's largest magnitude. `scratch` (sign_matmul_scratch
// bytes, 64-byte aligned) holds a row's bit planes while it runs.
size_t sign_matmul_scratch(int64_t k);
void sign_matmul(sycl::queue& q, const float* x, const uint32_t* signs, const float* scales, float* y, int64_t m,
                 int64_t n, int64_t k, void* scratch);

// y [M, N] = x @ W^T for f16 weights packed once (sycl_packed_gemm.cpp), up to 4 weights that read one x ("parts",
// each its own y, N, row pitch and optional f32 bias) in one launch, the epilogue fused: y f16 or f32 = acc + bias,
// y f32 += acc + bias, or y f16 = gelu_tanh(acc + bias). x f16 [M, K], 64-byte aligned. packed_gemm_fits: the shape
// runs without splitting K (bit-identical results run to run) where it measured faster than oneMKL.
enum class PackedEpi : int { F16 = 0, F32 = 1, AccF32 = 2, GeluF16 = 3 };
inline constexpr int kPackedParts = 4;
struct PackedPart {
    void* y = nullptr;
    const float* bias = nullptr;
    int64_t n = 0;
    int64_t ldy = 0;
};
size_t packed_gemm_bytes(std::span<const int64_t> ns, int64_t k);
void packed_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                      void* packed);
bool packed_gemm_fits(int64_t m, std::span<const int64_t> ns, int64_t k, PackedEpi epi);
void packed_gemm(sycl::queue& q, const half* x, const void* packed, std::span<const PackedPart> parts, int64_t m,
                 int64_t k, PackedEpi epi);

// Few-row GEMMs (kGemvMaxRows < M <= kQuantGemmMaxRows) for f16 weights packed once in their streaming order
// (sycl_few_gemm.cpp): x f16 [M, K] (64-byte aligned) times several weights of one x, each its own output and dtype
// (few_gemm_parts); out_f32 = r + g[n] * (x @ W^T) (few_gemm_residual, r and out distinct); f16 gelu_tanh(x @ Wg^T)
// * (x @ Wu^T) (few_gemm_geglu). A layout is for NQ feature tiles a work-group: 1 for parts and the residual, 2 for
// the GeGLU pair (its N_packed twice N). The partial sums of a K split add in a fixed order.
struct FewLayout {
    int nq = 2;
    int split = 1;
    int steps = 0;
    int L = 0;  // K steps a sub-group
    int U = 0;  // units (feature groups x split)
    int64_t rows = 0;  // of 16 dwords
};
struct FewOut {
    void* y = nullptr;
    int64_t n = 0;
    bool f16 = false;
};
FewLayout few_gemm_layout(int64_t n_packed, int64_t k, int nq);
size_t few_gemm_bytes(const FewLayout& l);
bool few_gemm_fits(int64_t m, int64_t n_packed, int64_t k, int nq);
void few_gemm_pack(sycl::queue& q, std::span<const half* const> w, std::span<const int64_t> ns, int64_t k,
                   const FewLayout& l, void* packed);
void few_gemm_pack_geglu(sycl::queue& q, const half* wg, const half* wu, int64_t n, int64_t k, const FewLayout& l,
                         void* packed);
void few_gemm_parts(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    std::span<const FewOut> outs);
void few_gemm_residual(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                       int64_t n, const float* r, const float* g, float* out);
void few_gemm_geglu(sycl::queue& q, const half* x, int64_t m, int64_t k, const void* packed, const FewLayout& l,
                    int64_t n, half* out);

// y [M, N] = gelu_tanh(x @ Wg^T) * (x @ Wu^T) on the matrix engines, neither product written (sycl_geglu_gemm.cpp):
// x f16 [M, K], the pair packed by geglu_pack from Wg, Wu f16 [N, K] into geglu_packed_bytes(N, K) of device memory.
bool geglu_gemm_fits(int64_t m, int64_t n, int64_t k);
size_t geglu_packed_bytes(int64_t n, int64_t k);
void geglu_pack(sycl::queue& q, const half* wg, const half* wu, void* packed, int64_t n, int64_t k);
template <typename Y>
void geglu_gemm(sycl::queue& q, const half* x, const void* packed, Y* y, int64_t m, int64_t n, int64_t k);

}  // namespace xs::sycl_be

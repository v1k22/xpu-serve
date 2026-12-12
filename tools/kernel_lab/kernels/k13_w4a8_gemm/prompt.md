# SYCL 2020 Kernel Challenge: Dynamic INT8 Quant + W4A8 GEMM (`k13_w4a8_gemm`)

## Target Hardware
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage, 20 Xe2 cores, 16-wide sub-groups, XMX INT8 `joint_matrix` 8x16x32 @ 394 INT8 TOPS, 456 GB/s GDDR6, 18 MB L2, 128 KB SLM/Xe-core)
- **Compiler**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`)

## Required Function Signature
Implement the following function declared in `kernel_api.hpp` (include `#include "kernel_api.hpp"` at the top):

```cpp
void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K,
    int group_size);
```

## Mathematical Specification
- **Inputs**:
  - `x`: `[M, K]` row-major `float`
  - `codes`: `[N, K / 2]` row-major `uint8_t` packed Q4 weights:
    - Even `k`: `q = codes[n * (K/2) + k/2] & 0x0F` (in `0..15`)
    - Odd `k`: `q = (codes[n * (K/2) + k/2] >> 4) & 0x0F` (in `0..15`)
    - Centered signed weight: `q_s = int(q) - 8` (in `[-8, +7]`).
  - `scales`: `[N, K / group_size]` row-major `sycl::half`
  - `biases`: `[N, K / group_size]` row-major `sycl::half` (affine) or `nullptr` (symmetric)
  - `scratch`: Pre-allocated 64-byte-aligned device scratch buffer (guaranteed large enough for `xq [M, K]` int8 + `x_scales [K/G, pad32(M)]` float + `x_sums [K/G, pad32(M)]` float).
- **Stage 1 — Online Per-(Row, Group) Symmetric INT8 Quantization** (`G = group_size in {64, 128}`):
  - `amax(r, g) = max_{j=0}^{G-1} |x[r, g*G + j]|`
  - `x_scale(r, g) = amax(r, g) / 127.0f`
  - `x_q(r, g*G + j) = clamp(int(rint(x[r, g*G + j] / x_scale(r, g))), -127, 127)` (or `0` when `amax == 0`)
  - `x_sum(r, g) = sum_{j=0}^{G-1} x[r, g*G + j]`
- **Stage 2 — W4A8 Matrix Multiplication**:
  - `w_bias_c(n, g) = (biases != nullptr) ? (float(biases[n, g]) + 8.0f * float(scales[n, g])) : 0.0f`
  - `y[r, n] = sum_{g=0}^{K/G - 1} [ (x_scale(r, g) * float(scales[n, g])) * (sum_{j=0}^{G-1} int32(x_q[r, g*G+j]) * int32(q_s[n, g*G+j])) + x_sum(r, g) * w_bias_c(n, g) ]`

## Constraints & Requirements
- Must handle **both** affine (`biases != nullptr`) and symmetric (`biases == nullptr`) Q4 weights, `group_size` in `{64, 128}` (`K` divisible by `group_size`), and arbitrary `M >= 1`, `N >= 1` (including non-multiples of 16).
- Accuracy: verified against an FP64 CPU reference of the exact W4A8 quantized math (`atol=2e-2, rtol=1e-2`).
- Do **not** call `q.wait()` or dynamically allocate/free device memory inside `launch_w4a8_gemm` (use `scratch`).
- Use standard SYCL 2020 and official Intel oneAPI extensions (`sycl::ext::oneapi::experimental::matrix::joint_matrix`, `sycl::ext::intel::experimental::grf_size<256>`, `sycl::sub_group`); no external libraries (`oneapi::mkl`, `dnnl`).

## Optimization Hints (Intel Xe2 / B60)
- **Xe2 INT8 XMX (`joint_matrix` 8x16x32)**: Intel Arc Pro B60 delivers **394 INT8 TOPS** (2x FP16!) via `joint_matrix<sycl::sub_group, int8_t, mat::use::a, 8, 32, mat::layout::row_major>`, `joint_matrix<sycl::sub_group, int8_t, mat::use::b, 32, 16, mat::layout::ext_intel_packed>`, accumulating into `int32_t` (`8 x 16`).
- **Two-stage pipeline**:
  1. Fast sub-group quantizer (`1` 16-lane sub-group per `(row, group)`, vectorized `float4` reads, `reduce_over_group` for `amax` and `sum`, packed 32-bit/64-bit `int8` writes, transposed `[groups, pad32(M)]` layout for `x_scales` and `x_sums`).
  2. Tiled W4A8 XMX GEMM: unpack Q4 nibbles into centered `int8_t` (`q - 8`) VNNI-packed SLM (`[K_tile/4, BN]` of `uint32_t`, 4 consecutive K bytes packed per `uint32_t`), accumulate integer `dot` per group via `joint_matrix_mad`, and fold `(x_scale * w_scale) * dot + x_sum * w_bias_c` into FP32 accumulators once per group!
- Use L2-friendly 2D work-group swizzling and `intelex::grf_size<256>`.

## Output Format
Return **only** the complete C++ source code inside a single `<code>...</code>` block (no `main()`, no benchmark harness).

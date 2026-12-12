# SYCL 2020 Kernel Challenge: MoE Grouped Q4 Expert GEMM (`k12_moe_grouped_gemm`)

## Target Hardware
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage, 20 Xe2 cores, 16-wide sub-groups, XMX DPAS `joint_matrix` 8x16x16, 456 GB/s GDDR6, 18 MB L2, 128 KB SLM/Xe-core)
- **Compiler**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`)

## Required Function Signature
Implement the following function declared in `kernel_api.hpp` (include `#include "kernel_api.hpp"` at the top):

```cpp
void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int tokens,
    int top_k,
    int E,
    int N,
    int K,
    int group_size);
```

## Mathematical Specification
- **Inputs**:
  - `x`: `[tokens, K]` row-major `float`
  - `expert_idx`: `[tokens, top_k]` row-major `int32_t` with values in `[0, E)`. Let `pairs = tokens * top_k`.
  - `codes`: `[E, N, K / 2]` row-major `uint8_t` packed Q4 weight bank:
    - For expert `e`, output row `n`, column `k`: byte = `codes[(e * N + n) * (K / 2) + (k / 2)]`
    - Even `k`: `q = byte & 0x0F` (in `0..15`); Odd `k`: `q = (byte >> 4) & 0x0F` (in `0..15`).
  - `scales`: `[E, N, K / group_size]` row-major `sycl::half`
  - `biases`: `[E, N, K / group_size]` row-major `sycl::half`, or `nullptr` for symmetric Q4.
  - `scratch`: Pre-allocated 64-byte-aligned device buffer (`scratch_bytes` is guaranteed large enough for grouping metadata + gathered FP16 activations `[pairs, K]` + pass tables).
- **Dequantization**:
  - Let `g = k / group_size` (`group_size` is 32, 64, or 128; `K` is a multiple of `group_size` and 32).
  - If `biases != nullptr` (affine): `W[e, n, k] = float(scales[idx]) * float(q) + float(biases[idx])`
  - If `biases == nullptr` (symmetric): `W[e, n, k] = float(scales[idx]) * (float(q) - 8.0f)`
- **Output**:
  - `out`: `[tokens, top_k, N]` row-major `float`:
    `out[(t * top_k + s) * N + n] = sum_{k=0}^{K-1} x[t * K + k] * W[expert_idx[t * top_k + s], n, k]`

## Constraints & Requirements
- Must handle **both** affine (`biases != nullptr`) and symmetric (`biases == nullptr`) Q4 weights, `group_size` in `{32, 64, 128}`, arbitrary `tokens >= 1`, `top_k >= 1`, `E >= 1`, `N >= 1` (including non-multiples of 16), and skewed routing distributions (including experts with 0 tokens and hot experts with many tokens).
- **No host synchronization (`q.wait()`)** and no device memory allocation (`malloc_device`/`free`) inside `launch_moe_grouped_gemm` — use `scratch` and GPU-side grouping/pass-table dispatch!
- Accumulate in FP32 (`float`). FP16 activation conversion for XMX `joint_matrix` is permitted and expected for performance (`atol=5e-2, rtol=2e-2`).
- Use standard SYCL 2020 and official Intel oneAPI extensions (`sycl::ext::oneapi::experimental::matrix::joint_matrix`, `sycl::ext::intel::experimental::grf_size<256>`, `sycl::sub_group`); no external libraries (`oneapi::mkl`, `dnnl`).

## Optimization Hints (Intel Xe2 / B60)
- **GPU Token-Expert Grouping**: Without grouping, every `(token, slot)` pair re-reads its expert's entire Q4 weight matrix from GDDR6! Group the `pairs` by `expert_idx` on the GPU (histogram + exclusive scan + pass table of up to 32 tokens per expert + permute), gather `x` into contiguous FP16 `[pairs, K]`, and launch a grouped GEMM so each expert's Q4 weights are read **once** per pass of up to 32 tokens!
- **XMX `joint_matrix` + VNNI SLM**: Stage a `32 x 32` FP16 A tile and dequantize a `128 x 32` Q4 weight tile directly into VNNI-packed SLM (`mat::layout::ext_intel_packed`), compute with `joint_matrix_mad` (8x16x16 FP16 -> FP32), and scatter directly to `out[order[r] * N + c]` in the epilogue (zero float atomics, zero extra scatter kernel!).
- Over-launch `max_passes = pairs / 32 + min(pairs, E)` pass blocks along grid dim 0 and early-exit `if (pass_id >= passes[0]) return;` to avoid any host readback!

## Output Format
Return **only** the complete C++ source code inside a single `<code>...</code>` block (no `main()`, no benchmark harness).

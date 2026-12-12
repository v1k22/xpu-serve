# Kernel `k16_fused_fp16_geglu_gemm` — Fused FP16 Gate+Up GeGLU GEMM (`pi0.5` VLM & Action Expert)

## Task
Implement `launch_fp16_geglu_gemm` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s GDDR6).

This kernel powers every MLP layer in `pi0.5` robotics policies: both the **18-layer Gemma-2B VLM prefix** (`M = 928..1184, K = 2048, N = 16384`) and the **18-layer × 10-step Gemma-300M action expert** (`M = 50, K = 1024, N = 4096`). It computes both `gate = X @ Wg^T` and `up = X @ Wu^T` and fuses the GeGLU product in registers with zero intermediate `[M, N]` global memory traffic:
$$Y[m, n] = \text{half}\big(\text{gelu\_tanh}(g) \cdot u\big)$$
where $\text{gelu\_tanh}(z) = 0.5 \cdot z \cdot \big(1 + \tanh(\sqrt{2/\pi}(z + 0.044715 z^3))\big)$.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_fp16_geglu_gemm(
    sycl::queue& q,
    const sycl::half* X,   // [M, K] row-major FP16 (64B aligned)
    const sycl::half* Wg,  // [N, K] row-major FP16 (64B aligned)
    const sycl::half* Wu,  // [N, K] row-major FP16 (64B aligned)
    sycl::half* Y,         // [M, N] row-major FP16 (64B aligned)
    int M, int N, int K);
```

## Optimization Hints
- **Two distinct regimes**:
  - `M = 50..64` (`pi0.5` action expert): bandwidth-sensitive few-row XMX GEMM — split K or tune tile sizes so all 20 Xe2 cores stay busy while reusing each `Wg`/`Wu` tile across all 50 rows.
  - `M = 256..1184` (`pi0.5` VLM prefix): compute-bound XMX GEMM — use `joint_matrix` (or Xe2 DPAS in Track B) with large `(BM, BN)` register tiles, SLM double-buffering/prefetch, and reuse every loaded `X` tile across both `Wg` and `Wu`!
- Note that `xpu-serve`'s live production baseline (`ref_xpu_serve.cpp`) pre-packs `(Wg, Wu)` once at model-load time (`geglu_pack` / `few_gemm_pack_geglu`), whereas standalone benchmark candidates operate directly on row-major `Wg`, `Wu`.
- Preserve exact edge-shape correctness (`atol = 3e-2, rtol = 2e-2` vs FP64 reference, zero NaN/Inf).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

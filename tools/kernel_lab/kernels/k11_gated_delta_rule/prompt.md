# Task: High-Performance SYCL Kernel — Gated DeltaNet Recurrent Rule (FP32)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing the **Gated DeltaNet (GDN) Recurrent Rule** used in hybrid linear-attention LLMs (e.g., Qwen3.5 / Qwen4), targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth, 18 MB L2 cache
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_gated_delta(
    sycl::queue& q,
    const float* qp,
    const float* kp,
    const float* vp,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    float* out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float qk_l2norm_eps);
```

(`kernel_api.hpp` includes `<sycl/sycl.hpp>` and declares `launch_gated_delta`.)

## Mathematical Specification
All pointer arguments are USM **device** allocations on the in-order SYCL queue `q` (all FP32, contiguous row-major):
- `qp`: `[T, Hk, Dk]`, `kp`: `[T, Hk, Dk]`
- `vp`: `[T, Hv, Dv]`
- `g`: `[T, Hv]` (log-decay, typically negative), `beta`: `[T, Hv]` (update rate in `(0, 1)`)
- `state_in`, `state_out`: `[Hv, Dk, Dv]`
- `out`: `[T, Hv, Dv]`
- Head grouping: `Hv % Hk == 0`, `group = Hv / Hk`. Value head `hv` in `[0, Hv)` reads key/query head `kh = hv / group`.

For every value head `hv` in `[0, Hv)`, initialize state matrix $S \in \mathbb{R}^{D_k \times D_v}$ from `state_in[hv, :, :]`, then sequentially for $t = 0, 1, \dots, T-1$:
1. Query & key normalization and scaling:
   - Let $q_{\text{scale}} = 1 / \sqrt{D_k}$.
   - If `qk_l2norm_eps > 0`:
     $$\hat{q}_i = \frac{q_{t, kh, i} \cdot q_{\text{scale}}}{\sqrt{\sum_{d=0}^{D_k-1} q_{t, kh, d}^2 + \varepsilon}}, \qquad \hat{k}_i = \frac{k_{t, kh, i}}{\sqrt{\sum_{d=0}^{D_k-1} k_{t, kh, d}^2 + \varepsilon}}$$
   - Else (`qk_l2norm_eps <= 0`):
     $$\hat{q}_i = q_{t, kh, i} \cdot q_{\text{scale}}, \qquad \hat{k}_i = k_{t, kh, i}$$
2. State decay:
   $$\text{decay} = \exp(g_{t, hv}), \qquad S_{i, j} \leftarrow S_{i, j} \cdot \text{decay}$$
3. Memory retrieval (`kv = S^T @ k_hat`):
   $$\text{kv}_j = \sum_{i=0}^{D_k-1} S_{i, j} \cdot \hat{k}_i \quad \text{for } j \in [0, D_v)$$
4. Delta update:
   $$\delta_j = \beta_{t, hv} \cdot (v_{t, hv, j} - \text{kv}_j), \qquad S_{i, j} \leftarrow S_{i, j} + \hat{k}_i \cdot \delta_j$$
5. Output read (`o = S^T @ q_hat`):
   $$\text{out}_{t, hv, j} = \sum_{i=0}^{D_k-1} S_{i, j} \cdot \hat{q}_i \quad \text{for } j \in [0, D_v)$$

After token $t = T - 1$, store final $S$ into `state_out[hv, :, :]`.

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- `T` can be any integer in `[1, 512]` (decode `T=1`, speculative verify `T=4..8`, or chunk prefill `T=64..128`).
- `Hk`, `Hv` can be any positive integers with `Hv % Hk == 0` (including odd/prime values).
- `Dk` and `Dv` can be any integers in `[16, 256]` (including non-power-of-2 values like `48`, `96`, and rectangular `Dk != Dv`).
- Must support both `qk_l2norm_eps > 0` and `qk_l2norm_eps <= 0`.

## Correctness & Performance Evaluation
- **Correctness**: Both `out` and `state_out` are checked across all edge and performance shapes against an FP64 CPU reference (`atol = 1e-3`, `rtol = 1e-3`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse decode, speculative-verify, and recurrence-prefill shapes measured in **effective GB/s** (total state + token bytes / time).

## Constraints
- Standard SYCL 2020, C++20 standard headers, and official oneAPI SYCL extensions are allowed.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

void launch_gated_delta(
    sycl::queue& q,
    const float* qp,
    const float* kp,
    const float* vp,
    const float* g,
    const float* beta,
    const float* state_in,
    float* state_out,
    float* out,
    int T,
    int Hk,
    int Hv,
    int Dk,
    int Dv,
    float qk_l2norm_eps) {
    // your SYCL kernel implementation
}
</code>

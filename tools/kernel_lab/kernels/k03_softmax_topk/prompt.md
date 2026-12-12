# Task: High-Performance SYCL Kernel — Fused Row Softmax + Deterministic Top-K (FP32)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Fused Row-wise Softmax + Top-K Selection** (used in MoE routers and LLM vocabulary sampling heads), targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth, 18 MB L2 cache
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_softmax_topk(
    sycl::queue& q,
    const float* logits,
    float* values,
    int32_t* indices,
    int rows,
    int width,
    int k);
```

(`kernel_api.hpp` includes `<cstdint>` and `<sycl/sycl.hpp>` and declares `launch_softmax_topk`.)

## Mathematical Specification
All pointer arguments (`logits`, `values`, `indices`) are USM **device** allocations on the in-order SYCL queue `q`.
- `logits` has shape `[rows, width]` in contiguous row-major layout (`float`).
- `values` has shape `[rows, k]` (`float`) and `indices` has shape `[rows, k]` (`int32_t`).

For every row $r \in [0, \text{rows})$:
1. Compute numerically stable softmax probabilities:
   $$m_r = \max_{0 \le c < \text{width}} \text{logits}[r, c], \qquad Z_r = \sum_{c=0}^{\text{width}-1} \exp(\text{logits}[r, c] - m_r), \qquad p_{r, c} = \frac{\exp(\text{logits}[r, c] - m_r)}{Z_r}$$
2. Output the `k` largest entries `(p[r, c], c)` in **descending** order of value into `values[r, 0..k-1]` and `indices[r, 0..k-1]`.
3. **Deterministic tie-breaking**: if two columns have equal logit value, the **lower column index** ranks first.

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- Covers both **MoE router shapes** (`rows` up to `8192`, `width` = `64..512`, `k` = `2..16`) and **large LLM vocabulary heads** (`rows` = `1..256`, `width` up to `152064`, `k` = `1..64`).
- `rows`, `width`, and `k` can be arbitrary odd / non-power-of-2 integers (`1 <= k <= min(width, 64)`).
- Must handle ties cleanly and avoid O(width * k) global memory passes on wide vocabularies!

## Correctness & Performance Evaluation
- **Correctness**: Both `indices` (exact match) and `values` (`atol = 1e-5`, `rtol = 1e-4`, zero NaN/Inf) are verified against an exact FP64 CPU reference across 3 hidden edge shapes (including explicit ties and odd dimensions) and 5 perf shapes. Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse GDDR6-bound shapes (MoE routers + 32k/128k/152k vocab heads) measured in **effective GB/s**.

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

void launch_softmax_topk(
    sycl::queue& q,
    const float* logits,
    float* values,
    int32_t* indices,
    int rows,
    int width,
    int k) {
    // your SYCL kernel implementation
}
</code>

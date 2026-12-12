# Task: High-Performance SYCL Kernel — Fused RMSNorm + Residual Add (FP16)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Fused RMSNorm + Residual Add** targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps);
```

(`kernel_api.hpp` includes `<sycl/sycl.hpp>` and declares `launch_rmsnorm_residual`.)

## Mathematical Specification
All pointer arguments (`x`, `residual`, `weight`, `out_norm`, `out_resid`) are USM **device** allocations on the in-order SYCL queue `q`.
- `x`, `residual`, `out_norm`, `out_resid` have shape `[rows, hidden]` in contiguous row-major layout.
- `weight` has shape `[hidden]`.

For every row $r \in [0, \text{rows})$ and column $c \in [0, \text{hidden})$:
1. $h_{r,c} = \text{float}(x_{r,c}) + \text{float}(\text{residual}_{r,c})$
2. $\text{out\_resid}_{r,c} = \text{half}(h_{r,c})$
3. $\text{rms}_r = \sqrt{\frac{1}{\text{hidden}} \sum_{j=0}^{\text{hidden}-1} h_{r,j}^2 + \text{eps}}$
4. $\text{out\_norm}_{r,c} = \text{half}\!\left(\frac{h_{r,c}}{\text{rms}_r} \cdot \text{float}(\text{weight}_c)\right)$

Accumulation of the sum of squares, division/rsqrt, and multiplication must be performed in **FP32** (`float`) to avoid FP16 overflow/underflow.

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- `rows` can be any integer in `[1, 8192]` (including `rows = 1` and odd numbers).
- `hidden` can be any integer in `[64, 16384]` — including both typical LLM hidden dimensions (e.g. `2560`, `4096`, `5120`, `8192`) **and unaligned / non-power-of-2 / odd dimensions** (not divisible by 8, 16, or 32).
- Do **not** hardcode static shapes or assume `hidden` is a power of two or a multiple of any fixed vector width.
- Handle arbitrary `rows` and `hidden` safely (no out-of-bounds reads or writes).

## Correctness & Performance Evaluation
- **Correctness**: Both `out_resid` and `out_norm` are checked on every element across all test shapes (including hidden odd/unaligned shapes) against an FP64 CPU reference (`atol = 2e-2`, `rtol = 2e-2`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across several diverse dynamic shapes (small, medium, tall, wide) using geometric-mean speedup relative to a naive SYCL baseline and a tuned Xe2 reference.

## Constraints
- Standard SYCL 2020 and C++20 standard headers only (`<sycl/sycl.hpp>`, `<cmath>`, `<cstdint>`, `<algorithm>`, etc.).
- Do **not** use external libraries (no oneMKL, no oneDNN, no CUBLAS/OpenCL raw calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

void launch_rmsnorm_residual(
    sycl::queue& q,
    const sycl::half* x,
    const sycl::half* residual,
    const sycl::half* weight,
    sycl::half* out_norm,
    sycl::half* out_resid,
    int rows,
    int hidden,
    float eps) {
    // your SYCL kernel implementation
}
</code>

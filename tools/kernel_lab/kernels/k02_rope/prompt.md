# Task: High-Performance SYCL Kernel — Multi-Section & Interleaved RoPE (FP32)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Rotary Position Embedding (RoPE)** with support for **partial rotary dimensions**, **multi-section / `pair_axes` multimodal RoPE (M-RoPE)**, and both **rotate-half** and **interleaved** layouts, targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_rope(
    sycl::queue& q,
    const float* x,
    const int32_t* positions,
    const float* inv_freq,
    float* y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* pair_axes,
    bool interleaved);
```

(`kernel_api.hpp` includes `<cstdint>` and `<sycl/sycl.hpp>` and declares `launch_rope`.)

## Mathematical Specification
All non-null pointer arguments (`x`, `positions`, `inv_freq`, `y`, and optional `pair_axes`) are USM **device** allocations on the in-order SYCL queue `q`.
- `x` and `y` have shape `[tokens, heads, dim]` in contiguous row-major layout (index `(t * heads + h) * dim + d`).
- `positions` has shape `[tokens, sections]` in contiguous row-major layout (`int32_t`).
- `rotary` is an even integer with `0 <= rotary <= dim`. Let `pairs = rotary / 2`.
- When `pair_axes != nullptr`:
  - `pair_axes` has shape `[pairs]` (`int32_t`), where each entry is in `[0, sections)`.
  - `inv_freq` has shape `[pairs]` (`float`).
  - Let `width = rotary`, `half_w = pairs`.
  - For each pair `j` in `[0, pairs)`:
    - `sec = 0`, `c0 = j`, `axis = pair_axes[j]`.
- When `pair_axes == nullptr`:
  - `sections >= 1` and `rotary % (2 * sections) == 0`.
  - `inv_freq` has shape `[rotary / (2 * sections)]` (`float`).
  - Let `width = rotary / sections`, `half_w = width / 2`.
  - For each pair `j` in `[0, pairs)`:
    - `sec = j / half_w`, `c0 = j % half_w`, `axis = sec`.

For every token `t` in `[0, tokens)` and every head `h` in `[0, heads)`:
1. **Rotated pairs** (`j` in `[0, pairs)`):
   - $\text{angle} = \text{float}(\text{positions}[t \cdot \text{sections} + \text{axis}]) \cdot \text{inv\_freq}[c_0]$
   - $\text{cs} = \cos(\text{angle})$, $\text{sn} = \sin(\text{angle})$
   - Column indices:
     - If `interleaved == false` (rotate-half): `lo = sec * width + c0`, `hi = lo + half_w`
     - If `interleaved == true` (interleaved pairs): `lo = sec * width + 2 * c0`, `hi = lo + 1`
   - Let $a = x[t, h, \text{lo}]$, $b = x[t, h, \text{hi}]$:
     - $y[t, h, \text{lo}] = a \cdot \text{cs} - b \cdot \text{sn}$
     - $y[t, h, \text{hi}] = b \cdot \text{cs} + a \cdot \text{sn}$
2. **Unrotated tail** (`d` in `[rotary, dim)`):
   - $y[t, h, d] = x[t, h, d]$

Note: `positions` can be large (up to `32768+`). Compute `angle = float(positions[...]) * inv_freq[c0]` in **FP32** (matching Hugging Face / PyTorch RoPE semantics), then evaluate `cos(angle)` and `sin(angle)` with accurate trig (`sycl::cos` / `sycl::sin` / `sycl::sincos`; avoid low-precision `sycl::native::cos`/`sin` which lose range-reduction accuracy at large positions).

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes and mode combinations**:
- `tokens` can be any integer in `[1, 8192]` (including `tokens = 1` and odd numbers).
- `heads` can be any integer in `[1, 128]` (including odd/prime values).
- `dim` can be any integer in `[16, 512]` (including odd/non-power-of-2 values), with arbitrary even `rotary` in `[0, dim]`.
- Must handle both `pair_axes == nullptr` and `pair_axes != nullptr`, `sections >= 1`, and both `interleaved == false` and `interleaved == true`.
- Do **not** hardcode static shapes or assume `dim`, `rotary`, or `heads` are powers of two or multiples of 4/8/16.

## Correctness & Performance Evaluation
- **Correctness**: Every element of `y` is checked across all test shapes (including hidden odd/unaligned edge shapes and mixed M-RoPE / partial-rotary / interleaved modes) against an FP64 CPU reference (`atol = 1e-4`, `rtol = 1e-4`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse GDDR6-bound shapes (standard prefill, partial rotary, 3-axis M-RoPE with `pair_axes`, interleaved RoPE, and high head count).

## Constraints
- Standard SYCL 2020 and C++20 standard headers only (`<sycl/sycl.hpp>`, `<cmath>`, `<cstdint>`, `<algorithm>`, etc.).
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

void launch_rope(
    sycl::queue& q,
    const float* x,
    const int32_t* positions,
    const float* inv_freq,
    float* y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* pair_axes,
    bool interleaved) {
    // your SYCL kernel implementation
}
</code>

# Task: High-Performance SYCL Kernel — Stateful Depthwise Causal Conv1D + SiLU (FP32)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Stateful Depthwise Causal 1D Convolution with Rolling State Update and Optional Fused SiLU**, targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth, 18 MB L2 cache
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu);
```

(`kernel_api.hpp` includes `<sycl/sycl.hpp>` and declares `launch_causal_conv1d`.)

## Mathematical Specification
All pointer arguments (`x`, `w`, `state_in`, `state_out`, `y`) are USM **device** allocations on the in-order SYCL queue `q` (all FP32, contiguous row-major):
- `x`, `y`: `[tokens, channels]`
- `w`: `[channels, kernel]`
- `state_in`, `state_out`: `[kernel - 1, channels]`

Let `ext` denote the virtual concatenation `[state_in; x]` of shape `[tokens + kernel - 1, channels]`:
- `ext[r, c] = (r < kernel - 1) ? state_in[r, c] : x[r - (kernel - 1), c]`

1. For every `t` in `[0, tokens)` and `c` in `[0, channels)`:
   $$\text{acc}_{t,c} = \sum_{j=0}^{\text{kernel}-1} w[c, j] \cdot \text{ext}[t + j, c]$$
   $$y[t, c] = \begin{cases} \dfrac{\text{acc}_{t,c}}{1 + \exp(-\text{acc}_{t,c})} & \text{if } \text{silu} = \text{true} \\ \text{acc}_{t,c} & \text{if } \text{silu} = \text{false} \end{cases}$$
2. For every `r` in `[0, kernel - 1)` and `c` in `[0, channels)`:
   $$\text{state\_out}[r, c] = \text{ext}[\text{tokens} + r, c]$$

Note that `tokens` can be smaller than `kernel - 1` (e.g., `tokens = 1, kernel = 4`), in which case `state_out` shifts part of `state_in` forward and appends `x`.

## Dynamic Shapes & Generalization Requirements
- `tokens` in `[1, 8192]` (including `tokens = 1` and odd values).
- `channels` in `[16, 32768]` (including odd/non-power-of-2 values).
- `kernel` in `[2, 16]` (commonly `4`, but also `3`, `5`, `7`, `8`).
- Must support both `silu == true` and `silu == false`.

## Correctness & Performance Evaluation
- **Correctness**: Both `y` and `state_out` are verified against an exact FP64 CPU reference across 3 hidden edge shapes and 5 perf shapes (`atol = 1e-4`, `rtol = 1e-4`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 GDDR6-bound shapes (`42–134 MB` traffic > 18 MB L2) measured in **effective GB/s**.

## Constraints
- Standard SYCL 2020 and C++20 standard headers only.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cmath>

void launch_causal_conv1d(
    sycl::queue& q,
    const float* x,
    const float* w,
    const float* state_in,
    float* state_out,
    float* y,
    int tokens,
    int channels,
    int kernel,
    bool silu) {
    // your SYCL kernel implementation
}
</code>

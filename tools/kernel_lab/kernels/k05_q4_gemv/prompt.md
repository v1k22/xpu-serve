# Task: High-Performance SYCL Kernel — Group-wise W4A16 Quantized GEMV (Q4 Decode)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Group-wise 4-bit Quantized Matrix-Vector / Few-Row Multiplication (`Y = X @ dequant(W)^T`)** for LLM decode and speculative-decoding verification (`1 <= M <= 8`), targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth, 18 MB L2 cache
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group);
```

(`kernel_api.hpp` includes `<cstdint>` and `<sycl/sycl.hpp>` and declares `launch_q4_gemv`.)

## Mathematical Specification
All non-null pointer arguments (`x`, `codes`, `scales`, `biases`, `y`) are USM **device** allocations on the in-order SYCL queue `q`.
- `x` has shape `[M, K]` in contiguous row-major layout (`float`), with `1 <= M <= 8`.
- `codes` has shape `[N, K / 2]` in contiguous row-major layout (`uint8_t`), packing two unsigned 4-bit codes (`0..15`) per byte:
  - For output row $n \in [0, N)$ and column $k \in [0, K)$:
    - `byte = codes[n * (K / 2) + (k / 2)]`
    - If `k` is even: `q = byte & 0x0F`
    - If `k` is odd:  `q = (byte >> 4) & 0x0F`
- `scales` has shape `[N, K / group]` in contiguous row-major layout (`sycl::half`). Let `g = k / group`.
- `biases` is either `nullptr` (symmetric Q4) or shape `[N, K / group]` (`sycl::half`, affine Q4):
  - If `biases != nullptr`: $w_{n,k} = \text{float}(\text{scales}[n, g]) \cdot q + \text{float}(\text{biases}[n, g])$
  - If `biases == nullptr`: $w_{n,k} = \text{float}(\text{scales}[n, g]) \cdot (q - 8)$
- `y` has shape `[M, N]` in contiguous row-major layout (`float`):
  $$Y[m, n] = \sum_{k=0}^{K-1} X[m, k] \cdot w_{n,k}$$

Accumulation must be performed in **FP32** (`float`).

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- `M` can be any integer in `[1, 8]` (including `M=1`, `M=3`, `M=4`, `M=7`, `M=8`).
- `N` can be any positive integer in `[1, 65536]` — including **odd / prime / non-power-of-2** values not divisible by 2, 4, 8, or 16.
- `group` is in `{32, 64, 128}` and `K` is any positive multiple of `group` (`K` in `[32, 16384]`, not necessarily a multiple of 256 or 512).
- Must handle both affine (`biases != nullptr`) and symmetric (`biases == nullptr`) Q4 weights.
- Do **not** hardcode static shapes or assume `N` is even or `K` is a multiple of 256.

## Correctness & Performance Evaluation
- **Correctness**: Every element of `y` is checked across all test shapes (including hidden odd-`N`, small-`K`, mixed `M=1..8`, affine & symmetric edge shapes) against an exact FP64 CPU reference (`atol = 2e-2`, `rtol = 1e-3`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 GDDR6-bound LLM decode & speculative-verify shapes (`31–84 MB` weight footprints, > 18 MB L2) measured in **effective GB/s** (total weight + scale + bias + activation + output bytes / time).

## Constraints
- Standard SYCL 2020, C++20 standard headers, and official oneAPI SYCL extensions (`sycl::ext::oneapi::experimental`, `sycl::ext::intel::experimental`, etc.) are allowed.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cstdint>

void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    // your SYCL kernel implementation
}
</code>

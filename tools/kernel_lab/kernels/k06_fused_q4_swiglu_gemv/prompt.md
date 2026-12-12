# Task: High-Performance SYCL Kernel — Fused Q4 Gate+Up GEMV + SwiGLU

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Fused Group-wise 4-bit Quantized Gate+Up Matrix-Vector Multiplication with SwiGLU Epilogue** (`Y = silu(X @ dequant(Wg)^T) * (X @ dequant(Wu)^T)`), targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, ~456 GB/s peak GDDR6 memory bandwidth, 18 MB L2 cache
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group);
```

(`kernel_api.hpp` includes `<cstdint>` and `<sycl/sycl.hpp>` and declares `launch_q4_swiglu_gemv`.)

## Mathematical Specification
All non-null pointer arguments are USM **device** allocations on the in-order SYCL queue `q`.
- `x`: `[M, K]` FP32 row-major (`1 <= M <= 8`).
- Both `Wg` (`g_codes`, `g_scales`, `g_biases`) and `Wu` (`u_codes`, `u_scales`, `u_biases`) share the same group-wise Q4 packing:
  - `codes`: `[N, K / 2]` (`uint8_t`), even column `2*j` in low nibble (`byte & 0x0F`), odd column `2*j+1` in high nibble (`(byte >> 4) & 0x0F`).
  - `scales`: `[N, K / group]` (`sycl::half`), `g = k / group`.
  - `biases`: either both `nullptr` (symmetric: $w = \text{float}(\text{scale}) \cdot (q - 8)$) or both `[N, K / group]` (`sycl::half`, affine: $w = \text{float}(\text{scale}) \cdot q + \text{float}(\text{bias})$).
- For every $m \in [0, M)$ and $n \in [0, N)$:
  $$\text{gate}_{m,n} = \sum_{k=0}^{K-1} X[m, k] \cdot Wg_{n,k}, \qquad \text{up}_{m,n} = \sum_{k=0}^{K-1} X[m, k] \cdot Wu_{n,k}$$
  $$Y[m, n] = \frac{\text{gate}_{m,n}}{1 + \exp(-\text{gate}_{m,n})} \cdot \text{up}_{m,n}$$

Accumulation and SwiGLU activation must be performed in **FP32** (`float`), in a single fused launch with **no intermediate global memory writes** for `gate` or `up`.

## Dynamic Shapes & Generalization Requirements
- `M` in `[1, 8]`, `N` in `[1, 32768]` (including odd/prime `N`), `group` in `{32, 64, 128}`, `K` any positive multiple of `group`.
- Must support both affine (`biases != nullptr`) and symmetric (`biases == nullptr`) Q4 weights.

## Correctness & Performance Evaluation
- **Correctness**: Verified against an exact FP64 CPU reference across 3 hidden odd/unaligned edge shapes and 5 GDDR6-bound LLM MLP shapes (`atol = 2e-2`, `rtol = 2e-3`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse LLM MLP decode/verify shapes (`32–67 MB` combined gate+up weight footprints > 18 MB L2) measured in **effective GB/s**.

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

void launch_q4_swiglu_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* g_codes,
    const sycl::half* g_scales,
    const sycl::half* g_biases,
    const uint8_t* u_codes,
    const sycl::half* u_scales,
    const sycl::half* u_biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    // your SYCL kernel implementation
}
</code>

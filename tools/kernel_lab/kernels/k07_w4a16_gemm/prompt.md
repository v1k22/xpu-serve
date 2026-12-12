# Task: High-Performance SYCL Kernel — Tiled W4A16 Quantized GEMM (FP16 × Q4 → FP32)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Tiled W4A16 Quantized Matrix Multiplication (`Y = X @ dequant(W)^T`)** for LLM prefill and batched inference, targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, 160 XMX matrix engines (~197 FP16 TFLOPS peak), ~456 GB/s GDDR6 bandwidth
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
  - Supports Intel Xe2 matrix extensions via SYCL `sycl::ext::oneapi::experimental::matrix` (`joint_matrix`)
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group);
```

(`kernel_api.hpp` includes `<cstdint>` and `<sycl/sycl.hpp>` and declares `launch_w4a16_gemm`.)

## Mathematical Specification
All non-null pointer arguments are USM **device** allocations on the in-order SYCL queue `q`.
- `x`: `[M, K]` row-major `sycl::half`.
- `codes`: `[N, K / 2]` row-major `uint8_t`, packing two unsigned 4-bit codes (`0..15`) per byte:
  - even col `2*j`: `q = byte & 0x0F`, odd col `2*j+1`: `q = (byte >> 4) & 0x0F`.
- `scales`: `[N, K / group]` row-major `sycl::half`. Let `g = k / group`.
- `biases`: either `nullptr` (symmetric: $w = \text{float}(\text{scale}) \cdot (q - 8)$) or `[N, K / group]` `sycl::half` (affine: $w = \text{float}(\text{scale}) \cdot q + \text{float}(\text{bias})$).
- `y`: `[M, N]` row-major `float`:
  $$Y[m, n] = \sum_{k=0}^{K-1} \text{float}(X[m, k]) \cdot w_{n,k}$$

Dequantize weights on-the-fly in registers or SLM (do **not** materialize a full `[N, K]` dequantized weight matrix in global memory!). Accumulation must be in **FP32**.

## Dynamic Shapes & Generalization Requirements
- `M` in `[1, 4096]` (including odd/small `M`), `N` in `[1, 16384]` (including odd/prime `N`), `group` in `{32, 64, 128}`, `K` any positive multiple of `group`.
- Must support both affine (`biases != nullptr`) and symmetric (`biases == nullptr`) Q4 weights.

## Correctness & Performance Evaluation
- **Correctness**: Verified against an exact FP64 CPU reference across 3 hidden odd edge shapes and 5 prefill shapes (`atol = 5e-2`, `rtol = 1e-2`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 LLM prefill W4A16 shapes (`M=64..1024`, `N=4096..11008`, `K=4096`) measured in **effective TFLOPS** (`2 * M * N * K / time`).

## Constraints
- Standard SYCL 2020, C++20 standard headers, and official oneAPI SYCL extensions (`joint_matrix`, `grf_size`, etc.) are allowed.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cstdint>

void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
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

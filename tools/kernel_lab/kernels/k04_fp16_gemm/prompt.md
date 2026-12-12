# Task: High-Performance SYCL Kernel — Dense FP16 GEMM (`C = A @ B^T`, FP32 Accumulate)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Dense FP16 Matrix Multiplication (`C = A @ B^T`) with FP32 accumulation** targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage architecture)
  - 20 Xe2 cores, 160 XMX matrix engines (~197 FP16 TFLOPS peak), ~456 GB/s GDDR6 bandwidth
  - Shared Local Memory (SLM) per Xe-core (128 KB), native sub-group sizes 16 and 32
  - Supports Intel Xe2 matrix extensions via SYCL `sycl::ext::oneapi::experimental::matrix` (`joint_matrix`, e.g., 8×16×16 FP16→FP32 on sub-group size 16)
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
Your code will be saved as `candidate.cpp`, compiled with `icpx -fsycl -O2 -std=c++20 -c candidate.cpp`, and linked against a locked host harness that calls:

```cpp
#include "kernel_api.hpp"

void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K);
```

(`kernel_api.hpp` includes `<sycl/sycl.hpp>` and declares `launch_fp16_gemm`.)

## Mathematical Specification
All pointer arguments (`A`, `B`, `C`) are USM **device** allocations on the in-order SYCL queue `q`.
- `A` has shape `[M, K]` in contiguous row-major layout (`sycl::half`).
- `B` has shape `[N, K]` in contiguous row-major layout (`sycl::half`) — note that `B` is stored transposed relative to standard `K × N`, matching `nn.Linear` / LLM weight layout.
- `C` has shape `[M, N]` in contiguous row-major layout (`float`).

For every $m \in [0, M)$ and $n \in [0, N)$:
$$C[m, n] = \sum_{k=0}^{K-1} \text{float}(A[m, k]) \cdot \text{float}(B[n, k])$$

Accumulation across `K` must be performed in **FP32** (`float`).

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- `M`, `N`, `K` can be any positive integers in `[1, 16384]` — including **odd / non-power-of-2 / unaligned dimensions** not divisible by 8, 16, 32, or 64.
- Do **not** hardcode static shapes or assume `M`, `N`, or `K` are multiples of any tile size.
- Handle arbitrary boundary tiles safely with zero out-of-bounds global reads or writes.

## Correctness & Performance Evaluation
- **Correctness**: Verified against an exact FP64 CPU reference across all edge and performance shapes (`atol = 5e-2`, `rtol = 1e-2`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse LLM-relevant GEMM shapes (`M=512..2048`, `N=1024..11008`, `K=1024..4096`) measured in **TFLOPS** (`2 * M * N * K / time`).

## Constraints
- Standard SYCL 2020, C++20 standard headers, and official oneAPI SYCL extensions (`sycl::ext::oneapi::experimental::matrix`, `sycl::ext::intel::experimental`, etc.) are allowed.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cstdint>

void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    // your SYCL kernel implementation
}
</code>

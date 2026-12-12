# Task: High-Performance SYCL Kernel — Fused Causal GQA FlashAttention (Prefill)

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **Fused Grouped-Query FlashAttention (FP16 Q/K/V → FP32 Out)** with **online softmax**, supporting both **causal** (including chunked prefill with `N >= T`) and **non-causal** attention, targeting an **Intel Arc Pro B60** discrete GPU.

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

void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal);
```

(`kernel_api.hpp` includes `<sycl/sycl.hpp>` and declares `launch_flash_attention`.)

## Mathematical Specification
All pointer arguments (`Q`, `K`, `V`, `Out`) are USM **device** allocations on the in-order SYCL queue `q`.
- `Q` has shape `[T, Hq, D]` in contiguous row-major layout (`sycl::half`).
- `K` and `V` have shape `[N, Hkv, D]` in contiguous row-major layout (`sycl::half`), with `N >= T`.
- `Out` has shape `[T, Hq, D]` in contiguous row-major layout (`float`).
- Grouped-Query Attention (GQA): `Hq % Hkv == 0`; let `group = Hq / Hkv`. Query head `h` attends to KV head `kh = h / group`.
- For every query token `t` in `[0, T)` and query head `h` in `[0, Hq)`:
  - Valid key range:
    - If `causal == true`: `k_end = (N - T) + t + 1` (keys `k` in `[0, k_end)`).
    - If `causal == false`: `k_end = N` (keys `k` in `[0, N)`).
  - Unnormalized scores in FP32:
    $$s_k = \text{scale} \cdot \sum_{d=0}^{D-1} \text{float}(Q[t, h, d]) \cdot \text{float}(K[k, kh, d]) \quad \text{for } k \in [0, k_{\text{end}})$$
  - Numerically stable softmax in FP32:
    $$m = \max_{k < k_{\text{end}}} s_k, \qquad p_k = \frac{\exp(s_k - m)}{\sum_{j < k_{\text{end}}} \exp(s_j - m)}$$
  - Output in FP32:
    $$\text{Out}[t, h, d] = \sum_{k < k_{\text{end}}} p_k \cdot \text{float}(V[k, kh, d])$$

## Dynamic Shapes & Generalization Requirements
Your kernel is **compiled once** and executed at runtime across **multiple unseen shapes**:
- `T` and `N` can be any integers with `1 <= T <= N <= 8192` — including **odd / non-power-of-2** lengths and **prefix-cached / chunked prefill** (`N > T`).
- `Hq` and `Hkv` can be any integers with `Hq % Hkv == 0` (including MQA `Hkv = 1`, GQA, and MHA `Hq == Hkv`, as well as non-power-of-2 head counts like `Hq = 6, Hkv = 2`).
- `D` can be any integer in `[16, 128]` (including `64`, `96`, `128`).
- Must support both `causal == true` and `causal == false`.
- Do **not** materialize an `O(T * N)` score matrix in global memory — use fused tiled online softmax in registers / SLM!

## Correctness & Performance Evaluation
- **Correctness**: Verified against an exact FP64 CPU reference across all edge and performance shapes (`atol = 2e-2`, `rtol = 2e-2`, zero NaN/Inf). Failing **any** shape scores 0.
- **Performance**: Timed end-to-end on the Intel Arc Pro B60 across 5 diverse prefill shapes (`T=512..2048`, `N=512..2048`, `D=64,128`, causal, chunked prefill, and non-causal) measured in **effective TFLOPS** (`4 * Hq * active_pairs * D / time`).

## Constraints
- Standard SYCL 2020, C++20 standard headers, and official oneAPI SYCL extensions (`sycl::ext::oneapi::experimental::matrix`, `sycl::ext::intel::experimental`, etc.) are allowed.
- Do **not** use external libraries (no oneMKL, no oneDNN, no raw OpenCL/CUDA calls).
- Do **not** define `main()`.
- Do **not** copy data back to the host or compute on the CPU; all computation must run on the SYCL device via `q`.

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block. Do not wrap `<code>` in extra markdown fences inside the tags. Example structure:

<code>
#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>

void launch_flash_attention(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int T,
    int N,
    int Hq,
    int Hkv,
    int D,
    float scale,
    bool causal) {
    // your SYCL kernel implementation
}
</code>

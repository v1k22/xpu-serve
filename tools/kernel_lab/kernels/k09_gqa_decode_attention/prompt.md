# SYCL 2020 Kernel Challenge: GQA Flash-Decoding Attention with Split-K (`k09_gqa_decode_attention`)

## Target Hardware
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage, 20 Xe2 cores, 16-wide sub-groups, 456 GB/s GDDR6, 18 MB L2, 128 KB SLM/Xe-core)
- **Compiler**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`)

## Required Function Signature
Implement the following function declared in `kernel_api.hpp` (include `#include "kernel_api.hpp"` at the top):

```cpp
void launch_gqa_decode_attention(
    sycl::queue& q,
    const float* q_in,
    const sycl::half* k_fp16,
    const sycl::half* v_fp16,
    const int8_t* k_i8,
    const int8_t* v_i8,
    const float* k_scales,
    const float* v_scales,
    float* out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    int Hkv,
    int D,
    int N,
    float scale,
    bool causal,
    bool kv_i8);
```

## Mathematical Specification
- **Inputs**:
  - `q_in`: `[T, Hq, D]` row-major `float` (`1 <= T <= 8`)
  - When `kv_i8 == false` (FP16 KV cache):
    - `k_fp16`, `v_fp16`: `[N, Hkv, D]` row-major `sycl::half`
  - When `kv_i8 == true` (per-row symmetric INT8 KV cache):
    - `k_i8`, `v_i8`: `[N, Hkv, D]` row-major `int8_t`
    - `k_scales`, `v_scales`: `[N, Hkv]` row-major `float`
    - Dequantized key: `K[j, kh, d] = float(k_i8[(j * Hkv + kh) * D + d]) * k_scales[j * Hkv + kh]`
    - Dequantized value: `V[j, kh, d] = float(v_i8[(j * Hkv + kh) * D + d]) * v_scales[j * Hkv + kh]`
  - `scratch`: Pre-allocated device buffer of `scratch_floats` floats (guaranteed `>= T * Hq * 64 * (D + 2)` floats so you can store split-K partial `(acc[D], max, denom)` records without allocating memory!).
- **Output**:
  - `out`: `[T, Hq, D]` row-major `float`.
- **GQA & Causal Mask**:
  - `Hq` is divisible by `Hkv`. Query head `hq` maps to KV head `kh = hq / (Hq / Hkv)`.
  - Query token `t in [0, T)` sits at cache position `pos = (N - T) + t` (with `N >= T`).
  - If `causal == true`, query `t` attends to keys `j in [0, pos]`; otherwise `j in [0, N - 1]`.
  - `score(t, hq, j) = scale * sum_{d=0}^{D-1} q_in[t, hq, d] * K[j, kh, d]`
  - `p(t, hq, j) = softmax_j(score(t, hq, j))` over valid `j`
  - `out[t, hq, d] = sum_j p(t, hq, j) * V[j, kh, d]`

## Constraints & Requirements
- Must support both `kv_i8 == false` (FP16) and `kv_i8 == true` (INT8), `causal` true/false, arbitrary `N >= T >= 1`, `Hq >= Hkv >= 1` (`Hq % Hkv == 0`), and arbitrary `D` (including `D = 64, 96, 128`).
- Use numerically stable online softmax in FP32.
- Accuracy: verified against an FP64 CPU reference (`atol=1e-3, rtol=1e-3`).
- Do **not** call `q.wait()` or allocate/free device memory inside `launch_gqa_decode_attention` (use the provided `scratch` buffer).
- Use standard SYCL 2020 and Intel oneAPI sub-group/vector extensions only; no external libraries (`oneapi::mkl`, `dnnl`).

## Optimization Hints (Intel Xe2 / B60)
- **GQA KV Reuse**: Multiple query heads (e.g., 4 or 8 heads per KV head) and multiple decode/verify tokens (`T=4, 8`) share the exact same KV head! Have a single work-group process `G` query rows sharing one KV head so each K and V row is loaded from GDDR6 **once** and reused across all `G` queries in registers.
- **Split-K Flash-Decoding**: For `T=1, Hkv=4..8, N=16384..32768`, launching only `Hkv` work-groups leaves most of B60's 20 Xe2 cores idle! Split the `N` key range across `S` work-groups per KV-head group, write unnormalized `[acc[D], max, denom]` partials to `scratch`, and launch a fast combine pass to merge the splits in FP32.
- **Vectorized coalesced loads**: Use `[[sycl::reqd_sub_group_size(16)]]` with 16 sub-groups per work-group striding keys `j`, vectorized `sycl::vec<int8_t, 4>` / `sycl::vec<sycl::half, 4>` loads, and factor `k_scale * scale` out of the inner dot product.

## Output Format
Return **only** the complete C++ source code inside a single `<code>...</code>` block (no `main()`, no benchmark harness).

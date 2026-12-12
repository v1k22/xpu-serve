# Kernel Benchmark k24: Two-Stage Certified Q8 Vocab LM-Head Argmax

## Task
Implement `launch_two_stage_head_argmax` in SYCL for Intel Xe2 GPUs (Arc Pro B60 discrete GPU / Arc B390 iGPU).

For `M ∈ {1, 2}` decode/speculative activation rows `x [M, K]` and a large symmetric Q8 vocabulary head `w8 [N, K]` (`N >= 65536`, `K % 32 == 0`), compute the **exact Q8 argmax** and its logit value for each row, using the precomputed group-32 Q4 copy + per-group error bounds to avoid reading all `N` rows of `w8`.

## Exact Signature (from `kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_two_stage_head_argmax(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K);
```

## Exact Mathematical Semantics
- Group size is fixed at `32` (`groups = K / 32`).
- True Q8 weight element for vocab row `j ∈ [0, N)`, column `c ∈ [0, K)`:
  `w8[j, c] = float(w8_scales[j * groups + c / 32]) * float(w8_codes[j, c])`
- Precomputed Q4 copy:
  - `q4_codes[j * (K / 2) + c / 2]`: low nibble (`& 0xF`) = even `c`, high nibble (`>> 4`) = odd `c`.
  - `q4[j, c] = float(q4_scales[j * groups + c / 32]) * code + float(q4_biases[j * groups + c / 32])`
- Certified upper bound on `dot(x[mm], w8[j])`:
  - Let `xg[mm, g] = sum_{c=0..31} |x[mm, 32*g + c]|`, `norm = sum_g xg[mm, g]`.
  - `rows_info[2*j] = e_row` (row's max `|w8 - q4|` rounded up), `rows_info[2*j + 1] = w_max` (row's max `|w8|`).
  - `err[j * groups + g] ∈ [0, 255]` satisfies `max_{c in group g} |w8[j, c] - q4[j, c]| <= e_row * (err[j, g] / 255.0)`.
  - Therefore `dot(x[mm], w8[j]) <= dot(x[mm], q4[j]) + (e_row / 255.0) * sum_g err[j, g] * xg[mm, g] + fp_rounding_slack`.
- Required outputs for each row `mm ∈ [0, M)`:
  - `indices[mm]`: exact `argmax_j dot(x[mm], w8[j])` (ties broken to the lower index).
  - `values[mm]`: exact `dot(x[mm], w8[indices[mm]])` (within `atol=5e-2, rtol=2e-3`).
  - `ok[mm]`: `1` when certified (the winning Q8 logit strictly exceeds the upper bound of every non-rescored row).

## Shapes & Constraints
- Must work for arbitrary `M ∈ {1, 2}`, `N >= 65536` (including odd/prime `N` like `65553`, `70001`), `K ∈ [1024, 16384]` divisible by `32`.
- Timed shapes cover real LLM vocabularies (`N = 151,936` and `248,320`, `K = 2048` and `4096`, `M = 1, 2`).
- `scratch` is a pre-allocated 64-byte aligned device buffer of `scratch_bytes >= 64 MiB`. Do NOT allocate device memory inside `launch_two_stage_head_argmax`.
- Use `#include "kernel_api.hpp"` only (no internal `xpu-serve` headers). Do not define `main()`.

## Optimization Opportunities on Intel Xe2
1. **Single-pass fused `bounded_gemv` + `err * xg`**: Fuse the `err[j, g] * xg[mm, g]` accumulation directly into the Q4 GEMV K-loop instead of traversing `rows[r]` twice.
2. **Eliminate / shrink the `[M, N]` global `ub` write+read roundtrip**: Instead of writing all `M * N` upper bounds to global memory and re-reading them in separate `topk_select` passes, track per-work-group max/top-k or dynamically prune rows below a running global threshold (e.g., atomic max of lower bounds or two-level tile pruning)!
3. **Adaptive shortlist & tight threshold seeding**: On real LLM logit distributions, the winning row still has non-zero Q4 quantization error `d`, and the top-1 logit (~20–80) is much smaller than partial-K tail bounds (`w_max * ||x[tail]||_1`), so partial-K branch-and-bound cannot prune background rows early. Instead, full-K Stage 1 Q4 bounds with a tight threshold (e.g., seeding the threshold with the exact Q8 score of the top Q4 candidate(s) rather than just `max(l4 - d)`) shrinks the certified shortlist from 1024 (or thousands under a `2d` window) down to ~10–100 rows while remaining 100% mathematically certified (with safe fallback if needed)!
4. **Vectorized memory streaming & launch reduction**: Minimize kernel launches (target 2–3 launches instead of 6), use `reqd_sub_group_size(16)` with 128-bit (`uint4` / `float4`) coalesced loads, and keep `M = 2` register pressure low.

Output ONLY the complete C++/SYCL source file inside a single `<code>...</code>` block.

# Kernel `k22_dflash_selector` — Fused DFlash-2 Speculative Drafter Candidate Selector

Implement `launch_dflash_selector` in SYCL 2020 targeting Intel Xe2 GPUs.

## Exact Specification (`kernel_api.hpp`)
```cpp
void launch_dflash_selector(
    sycl::queue& q,
    const float* unary,       // [n, k] FP32
    const int32_t* cand,      // [n, k] int32 token IDs in [0, V)
    const int32_t* anchor,    // [k] int32 anchor IDs in [0, V)
    const float* hidden,      // [n, r] FP32
    const sycl::half* pred,   // [V, r] FP16 codebook
    const sycl::half* succ,   // [V, r] FP16 codebook
    float* scores,            // [n, k, k] FP32 output
    int n,
    int k,
    int r,
    int V);
```

For each `i in [0, n)`, `j in [0, k)`, `c in [0, k)`:
- `sender_id = (i == 0) ? anchor[j] : cand[(i - 1) * k + j]`
- `cand_id = cand[i * k + c]`
- `scores[(i * k + j) * k + c] = unary[i * k + c] + sum_{d=0..r-1} float(pred[sender_id * r + d]) * hidden[i * r + d] * float(succ[cand_id * r + d])`

## Constraints & Performance Hints
- Must handle arbitrary dynamic shapes (`n >= 1`, `1 <= k <= 32`, `r >= 1`, including odd `n`, `k`, and `r` not multiples of 64).
- Avoid materializing any `[n, k, k, r]` intermediate tensor.
- Note that for each `i`, the `[k, r]` matrix of gathered `pred` rows and `[k, r]` matrix of `hidden[i] * succ` rows form a small `[k, r] @ [k, r]^T` batched GEMM (with `k <= 32`, `r = 256..512`). Consider SLM staging (possibly in FP16 to halve SLM footprint and double occupancy), vectorized loads, XMX DPAS (`k x k` via `fdpas_f_f_hf_hf_8_8`), or work-group tiling across `n` and `k`.
- Output your complete C++ implementation inside a single `<code>...</code>` block.

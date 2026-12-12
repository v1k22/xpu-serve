# SYCL 2020 Kernel Challenge: 4-Stream Gated Residual Write + RMSNorm (`k14_gated_residual_write_norm`)

## Target Hardware
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage, 20 Xe2 cores, 16-wide sub-groups, 456 GB/s GDDR6, 18 MB L2, 128 KB SLM/Xe-core)
- **Compiler**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`)

## Required Function Signature
Implement the following function declared in `kernel_api.hpp` (include `#include "kernel_api.hpp"` at the top):

```cpp
void launch_gated_write_norm(
    sycl::queue& q,
    const float* r,
    const float* v,
    const float* y,
    const float* w,
    float* r_out,
    sycl::half* normed,
    int rows,
    int s,
    int d,
    int w_rows,
    float scale,
    float gain,
    float eps);
```

## Mathematical Specification
Given:
- `r`: `[rows, s, d]` contiguous row-major `float` (residual streams)
- `v`: `[rows, s]` contiguous row-major `float` (per-stream gate logits)
- `y`: `[rows, d]` contiguous row-major `float` (branch output broadcast across all `s` streams of row `t`)
- `w`: `[w_rows, d]` contiguous row-major `float` (RMSNorm weights; stream `j` uses `w[(j % w_rows) * d + c]`)

Compute for every token `t in [0, rows)`, stream `j in [0, s)`, and column `c in [0, d)`:
1. `gate = gain / (1.0f + exp(-scale * v[t * s + j]))`
2. `r_out[(t * s + j) * d + c] = r[(t * s + j) * d + c] + gate * y[t * d + c]`
3. `inv_rms = 1.0f / sqrt( (1.0f / d) * sum_{c=0}^{d-1} r_out[(t * s + j) * d + c]^2 + eps )`
4. `normed[(t * s + j) * d + c] = sycl::half( r_out[(t * s + j) * d + c] * inv_rms * w[(j % w_rows) * d + c] )`

## Constraints & Requirements
- Must handle **arbitrary** `rows >= 1`, `s >= 1`, `d >= 1` (including non-multiples of 8/16 and large `d > 8192`), and `w_rows >= 1`.
- Accumulate the sum of squares in FP32 (`float`).
- Accuracy: verified against an FP64 CPU reference (`r_out`: `atol=1e-5, rtol=1e-4`; `normed` FP16: `atol=5e-3, rtol=5e-3`).
- Do **not** call `q.wait()` inside `launch_gated_write_norm`.
- Use standard SYCL 2020 and Intel oneAPI sub-group/vector extensions only; no external libraries (`oneapi::mkl`, `dnnl`).

## Optimization Hints (Intel Xe2 / B60)
- **Single-pass fusion**: Keep `r_out` values in registers between writing `r_out`, reducing `sum(x^2)`, and writing `normed` so `r_out` is never re-read from GDDR6.
- **Coalesced vector loads/stores**: When `d` is a multiple of 8 (up to 8192) and pointers are aligned, `sycl::vec<float, 4>` loads/stores with `d / 8` work-items per `(row, stream)` (each item handling two 4-float chunks `d/2` apart) yield 256-byte contiguous sub-group transactions on Xe2.
- Use `[[sycl::reqd_sub_group_size(16)]]` and hierarchical sub-group + work-group reductions.

## Output Format
Return **only** the complete C++ source code inside a single `<code>...</code>` block (no `main()`, no benchmark harness).

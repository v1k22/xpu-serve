# Kernel `k18_adarmsnorm_gated_residual` — Fused Gated Residual + AdaRMSNorm (`pi0.5` Action Expert & DiTs)

## Task
Implement `launch_adarmsnorm_gated_residual` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 456 GB/s GDDR6).

In `pi0.5`'s action expert (360 calls/inference across 10 denoising steps) and flow-matching DiTs, every attention and MLP block ends with a timestep-gated residual update immediately followed by an adaptive RMSNorm:
```
h_out[r, c] = h[r, c] + o[r, c] * gate[c]
rms(r)      = sqrt( (1 / width) * sum_{c=0}^{width-1} h_out[r, c]^2 + eps )
y[r, c]     = half( (h_out[r, c] / rms(r)) * (1.0f + scale[c]) + shift[c] )
```
Fusing this into a single kernel eliminates 2–3 intermediate global memory round-trips and kernel launches.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_adarmsnorm_gated_residual(
    sycl::queue& q,
    const float* h,        // [rows, width] FP32
    const float* o,        // [rows, width] FP32
    const float* gate,     // [width]       FP32
    const float* scale,    // [width]       FP32
    const float* shift,    // [width]       FP32
    float* h_out,          // [rows, width] FP32
    sycl::half* y,         // [rows, width] FP16
    int rows,
    int width,
    float eps);
```

## Optimization Hints
- Keep `h_out` elements in registers between the residual add and the RMSNorm scaling so `h_out` is written once and never read back from global memory.
- Use 128-bit vectorized loads/stores (`sycl::vec<float, 4>` / `sycl::vec<sycl::half, 4>`) and tune work-group size / multi-row occupancy for both small-row (`rows = 50, width = 1024`) and bandwidth-bound (`rows = 2048, width = 4096`) regimes.
- Handle arbitrary odd/wide `width` (`137`, `515`, `10240`) cleanly (`atol = 1e-4` on `h_out`, `5e-3` on FP16 `y`).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

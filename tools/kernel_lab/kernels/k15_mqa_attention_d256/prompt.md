# Kernel `k15_mqa_attention_d256` — Split-KV Multi-Query Attention (`D=256`, `pi0.5` VLM & Action Expert)

## Task
Implement `launch_mqa_attention_d256` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s HBM/GDDR6).

This kernel powers both the Gemma-2B VLM prefix (`T = 928..1184, Hq = 8, Hkv = 1, D = 256`) and the 10-step 300M action expert (`T = 50, Hq = 8, Hkv = 1, D = 256`) in `pi0.5` robotics VLA policies. Every query row attends (non-causally) over a single KV head (`Hkv = 1`) whose keys/values may live in two separate contiguous buffers (`K1/V1` of `N1` tokens, and optionally `K2/V2` of `N2` tokens) with an optional per-key additive bias (`key_bias[N1 + N2]`, used for padding masks such as `-1e9f`).

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_mqa_attention_d256(
    sycl::queue& q,
    const sycl::half* Q,      // [T, Hq, 256] FP16 (64B aligned)
    const sycl::half* K1,     // [N1, 256]    FP16 (64B aligned)
    const sycl::half* V1,     // [N1, 256]    FP16 (64B aligned)
    int N1,
    const sycl::half* K2,     // [N2, 256]    FP16 or nullptr when N2 == 0
    const sycl::half* V2,     // [N2, 256]    FP16 or nullptr when N2 == 0
    int N2,
    const float* key_bias,    // [N1 + N2]    FP32 additive bias or nullptr
    float* Out,               // [T, Hq, 256] FP32
    float* scratch,           // 64B-aligned device scratch (>= 32 * T * Hq * 258 floats)
    size_t scratch_floats,
    int T,
    int Hq,
    float scale);
```

## Optimization Hints
- Because `Hkv = 1`, all `rows = T * Hq` query rows share the exact same `K` and `V`! Tile across **both** query rows (e.g., 32 rows/WG) and key blocks (e.g., 64 keys/step) so each K/V tile is reused across many queries on XMX (`joint_matrix` or Xe2 DPAS).
- For `pi0.5` action expert steps (`T = 50, Hq = 8` → `400` rows), split keys across multiple work-groups (using `scratch`) to saturate all 20 Xe2 cores, then merge partials with online softmax rescaling.
- Handle arbitrary dynamic `T`, `Hq`, `N1`, `N2` (including `N2 == 0`, odd tails, `key_bias == nullptr` or `-1e9f` masked keys) with zero NaN/Inf (`atol = 2e-2, rtol = 2e-2` vs FP64 reference).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

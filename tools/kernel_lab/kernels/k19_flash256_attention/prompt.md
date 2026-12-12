# Kernel `k19_flash256_attention` — Causal GQA FlashAttention `D=256` (Qwen3.5 / Qwen4 Prefill)

## Task
Implement `launch_flash256_attention` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s GDDR6).

Modern hybrid/GQA models such as **Qwen3.5-4B** (`Hq=16, Hkv=4, D=256`), **Qwen3.8-27B** (`Hq=24, Hkv=4, D=256`), **Qwen4-35B-A3B** (`Hq=16, Hkv=2, D=256`), and **Gemma-4** use **`head_dim = 256`**. Unlike `k08` (`D <= 128`), a single sub-group cannot hold `8 × 256` output accumulators without spilling even a 256-GRF register file, requiring multi-sub-group column-split (`D`-split) or SLM-staged XMX tiling across both FP16 and per-row symmetric INT8 KV caches.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_flash256_attention(
    sycl::queue& q,
    const sycl::half* Q,       // [T, Hq, 256]  FP16
    const sycl::half* K_fp16,  // [N, Hkv, 256] FP16 (when !kv_i8)
    const sycl::half* V_fp16,  // [N, Hkv, 256] FP16 (when !kv_i8)
    const int8_t* K_i8,        // [N, Hkv, 256] int8 (when kv_i8)
    const int8_t* V_i8,        // [N, Hkv, 256] int8 (when kv_i8)
    const float* K_scales,     // [N, Hkv]      FP32 (when kv_i8)
    const float* V_scales,     // [N, Hkv]      FP32 (when kv_i8)
    float* Out,                // [T, Hq, 256]  FP32
    float* scratch,            // >= 16M floats device scratch (64B aligned)
    size_t scratch_floats,
    int T, int N, int Hq, int Hkv, float scale, bool kv_i8);
```

## Optimization Hints
- Stage 64-key tiles of `K` and `V` once into SLM per KV head (dequantizing `int8 * scale` to FP16 on the way when `kv_i8 == true`) and share them across all `G = Hq / Hkv` query heads (`G ∈ {4, 6, 8}`).
- Split `D = 256` across sub-groups (e.g. 4 sub-groups × 64 cols) so accumulators stay in registers with zero spills.
- Reverse causal block scheduling + optional tail-wave split-K using `scratch` keeps all 20 Xe2 cores saturated on chunked prefill (`T=512..2048, N=512..8192`).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

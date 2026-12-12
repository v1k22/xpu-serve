# Kernel `k20_paged_attention_d256` — GQA Decode/Verify Attention `D=256` (Qwen3.5 / Qwen4, FP16 & INT8 KV)

## Task
Implement `launch_paged_attention_d256` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s GDDR6).

This is the exact long-context (16K–32K) decode and speculative-verify attention kernel for **Qwen3.5-4B** (`Hq=16, Hkv=4, D=256`), **Qwen4-35B-A3B** (`Hq=16, Hkv=2, D=256`), and **Gemma-4**. Every KV head is shared across `G = Hq / Hkv ∈ {4, 6, 8}` query heads and `T ∈ [1..16]` decode/verify tokens over a long FP16 or per-row symmetric INT8 KV cache.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_paged_attention_d256(
    sycl::queue& q,
    const float* q_in,         // [T, Hq, 256]  FP32
    const sycl::half* k_fp16,  // [N, Hkv, 256] FP16 (when !kv_i8)
    const sycl::half* v_fp16,  // [N, Hkv, 256] FP16 (when !kv_i8)
    const int8_t* k_i8,        // [N, Hkv, 256] int8 (when kv_i8)
    const int8_t* v_i8,        // [N, Hkv, 256] int8 (when kv_i8)
    const float* k_scales,     // [N, Hkv]      FP32 (when kv_i8)
    const float* v_scales,     // [N, Hkv]      FP32 (when kv_i8)
    float* out,                // [T, Hq, 256]  FP32
    float* scratch,            // >= 64 * T * Hq * 258 floats (64B aligned)
    size_t scratch_floats,
    int T, int Hq, int Hkv, int N, float scale, bool kv_i8);
```

## Optimization Hints
- **GQA sharing is mandatory**: read each KV row ONCE per work-group and serve all `G = Hq / Hkv` (4, 6, or 8) query heads (and multiple verify tokens when `T > 1`) together! Reading K/V separately per query head leaves 4–8× memory bandwidth on the table.
- At `D = 256`, split `D` across sub-groups or use XMX DPAS over 64-key tiles (`Q_heads × K_tile`, `P × V_tile`) with split-K across all 20 Xe2 cores + a fast split-K merge kernel using `scratch`.
- Keep numerical accuracy tight (`atol = 3e-3, rtol = 3e-3` vs FP64 CPU reference across all 8 shapes).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

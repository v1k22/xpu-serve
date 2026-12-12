# Kernel `k21_gdn_scan` — Chunked 64-Row Gated DeltaNet Scan (`Dk=Dv=128`, Qwen3.5 / Qwen3.8 / Qwen4 Prefill)

## Task
Implement `launch_gdn_scan` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s GDDR6).

This is the prefill linear-attention workhorse of **Qwen3.5-4B** (24 layers, `Hv=32`), **Qwen4-35B-A3B** (30 layers, `Hv=32`), and **Qwen3.8-27B** (`Hv=48`). Given `T` tokens (`T % 64 == 0`), pre-normed `q | k | v` packed into `y [T, (2*Hk + Hv)*128]`, raw gates `a, b [T, Hv]`, per-head `dt_bias, neg_a [Hv]`, and initial state `state_in [Hv, 128, 128]`, compute the exact Gated DeltaNet recurrence and final state `state_out [Hv, 128, 128]`.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_gdn_scan(
    sycl::queue& q,
    const float* y,          // [T, (2*Hk + Hv)*128] FP32: [q | k | v] (q, k already L2-normed)
    const float* a,          // [T, Hv] FP32 raw decay logits
    const float* b,          // [T, Hv] FP32 raw beta logits
    const float* dt_bias,    // [Hv]    FP32
    const float* neg_a,      // [Hv]    FP32 (< 0)
    const float* state_in,   // [Hv, 128, 128] FP32 key-major S[hv, i, j]
    float* state_out,        // [Hv, 128, 128] FP32
    float* out,              // [T, Hv, 128]   FP32
    void* scratch,           // >= (T / 64) * Hv * 131072 bytes (64B aligned)
    size_t scratch_bytes,
    int T, int Hk, int Hv);
```

## Optimization Hints
- **Chunked WY formulation (64-row chunks)** turns the token-by-token recurrence into matrix multiplications on Xe2 XMX!
  1. **Chunk-parallel pre-pass** (all `(T / 64) * Hv` chunks in parallel): compute intra-chunk cumulative log-decays `g`, strictly lower-triangular `T = I + strict_lower(diag(beta) * (G ⊙ K K^T))`, invert `T^{-1}` via forward substitution, form `U_v = T^{-1} diag(beta) V`, `W_k = T^{-1} diag(beta e^g) K`, and intra-chunk attention matrix `M = lower_incl(G ⊙ Q K^T)` in `scratch`.
  2. **Inter-chunk scan** (1 WG per `hv`, chunks in order, `S` resident in registers): `U = U_v - W_k S^T`, `O = (diag(e^g) Q) S^T + M U`, `S = e^{g_{63}} S + U^T K_decayed`, using XMX DPAS (with hi/lo FP16 splitting if needed for `3e-3` FP32 accuracy).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

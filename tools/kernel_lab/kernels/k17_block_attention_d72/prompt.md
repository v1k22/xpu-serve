# Kernel `k17_block_attention_d72` — SigLIP Multi-Camera Block Attention (`block=256, H=16, D=72`, `pi0.5` Vision)

## Task
Implement `launch_block_attention_d72` in SYCL 2020 for Intel Arc Pro B60 (Xe2 / Battlemage, 20 Xe2 cores, 160 XMX engines, 128 KB SLM/core, 456 GB/s GDDR6).

This kernel runs **27 vision encoder layers** in `pi0.5`'s SigLIP So400m tower across multiple camera images (`num_blocks = 2..8`, each image having `block_size = 256` patches, `H = 16` heads, and non-power-of-2 **`head_dim = 72`**). Attention is non-causal and strictly block-diagonal: every query token `t` in block `b = t / block_size` attends to all keys `j` in `[b * block_size, (b + 1) * block_size)` of the same head `h`.

## Exact API (`kernel_api.hpp`)
```cpp
#include "kernel_api.hpp"

void launch_block_attention_d72(
    sycl::queue& q,
    const sycl::half* Q,   // [T, H, D] FP16 (64B aligned), T = num_blocks * block_size
    const sycl::half* K,   // [T, H, D] FP16 (64B aligned)
    const sycl::half* V,   // [T, H, D] FP16 (64B aligned)
    float* Out,            // [T, H, D] FP32 (64B aligned)
    int num_blocks,
    int block_size,
    int H,
    int D,
    float scale);
```

## Optimization Hints
- **`D = 72` is not a power of 2**, so pad `D` to `80` (5 tiles of 16) in registers / SLM for 16-wide Xe2 XMX (`joint_matrix` or DPAS), zeroing columns `72..79` on load and dropping them on store.
- Each `(block, head)` pair has only `256 × 72 × 2 = 36 KB` of K and `36 KB` of V! All of K and V for an entire camera image fit simultaneously in one Xe2 core's 128 KB SLM — stage K and V once per work-group, keep Q in registers, and reuse K/V across all 256 query rows!
- Support arbitrary `block_size` (e.g. `64`, `128`, `256`) and `H` (`8`, `16`) cleanly (`atol = 2e-2, rtol = 2e-2` vs FP64 reference).

## Output Format
Put your complete, self-contained C++ implementation inside a single `<code>...</code>` block.

# Kernel `k23_xmx_gemv_verify` — Multi-Row Q4 XMX GEMV for MTP Speculative Verification (`M=2..16`)

Implement `launch_xmx_gemv_verify` in SYCL 2020 targeting Intel Xe2 GPUs.

## Exact Specification (`kernel_api.hpp`)
```cpp
void launch_xmx_gemv_verify(
    sycl::queue& q,
    const float* x,           // [M, K] FP32 activations
    const uint8_t* codes,     // [N, K/2] packed uint4 (lo nibble = even k, hi nibble = odd k), 64B aligned
    const sycl::half* scales, // [N, K/G] FP16 scales, 16B aligned
    const sycl::half* biases, // [N, K/G] FP16 biases (affine when non-null; symmetric q-8 when null)
    float* out,               // [M, N] FP32 output
    void* scratch,            // 64B aligned device scratch (>= M*K*2 + (K/G)*32*4 + 4096 bytes)
    size_t scratch_bytes,
    int M,                    // 1..32 (MTP speculative verification batch: 3, 4, 5, 8, 16)
    int N,                    // multiple of 16
    int K,                    // multiple of 256
    int group_size);          // 32, 64, or 128
```

For each `m in [0, M)`, `n in [0, N)`:
- `out[m * N + n] = sum_{k=0..K-1} x[m * K + k] * w(n, k)`
- `w(n, k) = q * float(scales[n * (K/G) + k/G]) + bias` where `q = (k%2==0) ? (codes[...] & 0xF) : (codes[...] >> 4)`, and `bias = biases ? float(biases[...]) : (-8.0f * scale)`.

## Constraints & Performance Hints
- Bridges `k05` (`M=1` GEMV) and `k07` (`M>=32` GEMM) — directly governs MTP `k=2..4` speculative verification latency on Qwen3.5 and Qwen4!
- Because `M=3..16` is still weight-bandwidth bound on Xe2, the key is **streaming packed Q4 codes at full memory bandwidth (>350–420 GB/s)** while sharing each widened weight tile across all `M` rows via XMX DPAS (`fdpas_f_f_hf_hf_8_8`, 1 or 2 8-row chains), K-split SLM reduction, and minimal `x` prep overhead!
- Output your complete C++ implementation inside a single `<code>...</code>` block.

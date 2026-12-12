# Track B (Kernel Lab) Optimization Report: `k10_causal_conv1d_silu`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:low` | **Campaign ID**: `tb_k10_smoke_verify` | **Date**: 2026-12-12T05:10:57
- **Seed**: `champion` | **XMX Header**: `False` | **Rounds**: 2/2
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/linear_attention/sycl_causal_conv.cpp (causal_conv)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k10_causal_conv1d_silu/`**: `False`
- **Total LLM Time**: 34.1s | **Cost**: $0.0756

## Best Valid Result (Round 1)

- **Latency**: **`242.29 us`** | **Throughput**: **`355.1 GB/s`** (77.9% HW peak)
- **vs `ref_tuned`** (`332.42 us`, `258.8 GB/s`): **`137.2%`** (Anchor Score `137.50`)
- **vs Live `xpu-serve`** (`716.60 us`, `120.0 GB/s`): **`295.8%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 242.29 | 355.1 | 137.2% | 137.50 | 18.1 | NEW BEST |
| 2 | PASS | PASS | 244.47 | 351.9 | 136.0% | 136.44 | 16.0 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `gdn_t1024_c6144_k4` | T=1024,C=6144,K=4,silu | **139.64** | 0.87% | **362.2** | 79.4% | 180.46 | 129.2% |
| `gdn_t2048_c8192_k4` | T=2048,C=8192,K=4,silu | **367.49** | 0.48% | **366.1** | 80.3% | 465.26 | 126.6% |
| `gdn_t1024_c12288_k4` | T=1024,C=12288,K=4,silu | **292.46** | 0.47% | **345.9** | 75.8% | 349.31 | 119.4% |
| `conv_t1024_c8192_k8` | T=1024,C=8192,K=8,silu | **188.78** | 0.43% | **359.3** | 78.8% | 440.10 | 233.1% |
| `conv_t2048_c6144_nosilu` | T=2048,C=6144,K=4,raw | **294.71** | 0.31% | **342.4** | 75.1% | 314.45 | 106.7% |

# Track B (Kernel Lab) Optimization Report: `k23_xmx_gemv_verify`

![Optimization Progress](progress.png)


- **Model**: `github-copilot/gemini-4-neon:high` | **Campaign ID**: `tree_k23_frontier4_L5R3_L2_b4` | **Date**: 2026-12-14T15:39:10
- **Seed**: `xpu-serve` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/gemm/sycl_xmx_gemv.cpp (gemv_quant_xmx)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k23_xmx_gemv_verify/`**: `False`
- **Total LLM Time**: 1437.2s | **Cost**: $3.0527

## Best Valid Result (Round 1)

- **Latency**: **`31.28 us`** | **Throughput**: **`441.2 GB/s`** (96.8% HW peak)
- **vs `ref_tuned`** (`520.10 us`, `26.5 GB/s`): **`1662.9%`** (Anchor Score `273.12`)
- **vs Live `xpu-serve`** (`39.14 us`, `352.6 GB/s`): **`125.1%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 31.28 | 441.2 | 1662.9% | 273.12 | 455.1 | 12898/63947/76845 | NEW BEST |
| 2 | FAIL | FAIL | — | — | — | 0.00 | 505.0 | 15086/65536/80622 | No <code>...</code> block found in model response. |
| 3 | FAIL | FAIL | — | — | — | 0.00 | 477.1 | 14484/65536/80020 | No <code>...</code> block found in model response. |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `mtp3_qwen4_n2k_g128` | M=3,N=2048,K=2048,g=128,aff | **5.13** | 1.23% | **443.9** | 97.3% | 68.55 | 1336.0% |
| `mtp4_qwen35_n9k_g128` | M=4,N=9216,K=2560,g=128,aff | **18.49** | 1.71% | **687.9** | 150.9% | 316.18 | 1709.6% |
| `mtp5_qwen38_n17k_sym` | M=5,N=17408,K=5120,g=128,sym | **130.38** | 0.63% | **355.9** | 78.1% | 1488.07 | 1141.3% |
| `mtp8_qwen38_n8k_g64` | M=8,N=8192,K=5120,g=64,aff | **68.90** | 1.86% | **348.6** | 76.4% | 1194.73 | 1734.0% |
| `mtp16_qwen35_n9k_g32` | M=16,N=9216,K=2560,g=32,aff | **35.11** | 0.28% | **441.4** | 96.8% | 987.60 | 2812.8% |

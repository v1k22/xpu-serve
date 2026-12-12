# Track B (Kernel Lab) Optimization Report: `k24_two_stage_head`

![Optimization Progress](progress.png)


- **Model**: `openai/gpt-6.3-astra:high` | **Campaign ID**: `tb_k24_two_stage_head_openai-gpt-6.3-astra-high_20261212-142810` | **Date**: 2026-12-12T15:11:59
- **Seed**: `ref` | **XMX Header**: `True` | **Rounds**: 5/5
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/head/sycl_two_stage_head.cpp (two_stage_head_argmax)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k24_two_stage_head/`**: `True`
- **Total LLM Time**: 2437.7s | **Cost**: $4.6571

## Best Valid Result (Round 5)

- **Latency**: **`471.30 us`** | **Throughput**: **`679.9 GB/s`** (149.1% HW peak)
- **vs `ref_tuned`** (`1122.26 us`, `285.5 GB/s`): **`238.1%`** (Anchor Score `170.61`)
- **vs Live `xpu-serve`** (`1185.99 us`, `270.2 GB/s`): **`251.6%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 853.84 | 375.3 | 131.4% | 122.25 | 570.5 | 8486/19779/28265 | NEW BEST |
| 2 | PASS | PASS | 850.59 | 376.7 | 131.9% | 122.56 | 450.1 | 13574/19691/33265 | NEW BEST |
| 3 | PASS | PASS | 790.54 | 405.3 | 142.0% | 128.52 | 439.3 | 17444/20087/37531 | NEW BEST |
| 4 | PASS | PASS | 747.82 | 428.5 | 150.1% | 133.04 | 463.6 | 29/22341/41442 | NEW BEST |
| 5 | PASS | PASS | 471.30 | 679.9 | 238.1% | 170.61 | 514.2 | 20411/22350/42761 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen35_152k_k2048_m1` | M=1,N=151936,K=2048 | **309.09** | 0.19% | **671.8** | 147.3% | 683.28 | 221.1% |
| `qwen35_152k_k2048_m2` | M=2,N=151936,K=2048 | **322.38** | 0.04% | **651.1** | 142.8% | 893.89 | 277.3% |
| `qwen4_248k_k2048_m1` | M=1,N=248320,K=2048 | **482.02** | 0.18% | **701.1** | 153.8% | 1043.49 | 216.5% |
| `qwen4_248k_k2048_m2` | M=2,N=248320,K=2048 | **506.83** | 0.13% | **671.2** | 147.2% | 1385.48 | 273.4% |
| `qwen35_248k_k4096_m1` | M=1,N=248320,K=4096 | **955.22** | 0.02% | **705.5** | 154.7% | 2016.03 | 211.1% |

# Track B (Kernel Lab) Optimization Report: `k15_mqa_attention_d256`

- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k15_mqa_attention_d256_anthropic-claude-sonnet-5-5-high_20261212-062158` | **Date**: 2026-12-12T06:32:20
- **Seed**: `champion` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_mqa_attention.cpp (mqa_attention)`
- **Port Candidate**: No
- **Promoted to `results/champions/k15_mqa_attention_d256/`**: `False`
- **Total LLM Time**: 513.5s | **Cost**: $0.7859

## Best Valid Result (Round 2)

- **Latency**: **`178.64 us`** | **Throughput**: **`7.7 TFLOPS`** (3.9% HW peak)
- **vs `ref_tuned`** (`704.53 us`, `1.9 TFLOPS`): **`394.4%`** (Anchor Score `126.72`)
- **vs Live `xpu-serve`** (`89.77 us`, `15.3 TFLOPS`): **`50.3%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 410.70 | 3.3 | 171.5% | 110.51 | 197.0 | NEW BEST |
| 2 | PASS | PASS | 178.64 | 7.7 | 394.4% | 126.72 | 123.1 | NEW BEST |
| 3 | PASS | PASS | 293.68 | 4.7 | 239.9% | 117.04 | 193.4 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi05_expert_3cam` | T=50,Hq=8,N1=928,N2=50,D=256,bias | **64.75** | 6.86% | **6.2** | 3.1% | 236.82 | 365.7% |
| `pi05_expert_2cam` | T=50,Hq=8,N1=672,N2=50,D=256,bias | **58.48** | 1.16% | **5.1** | 2.6% | 176.47 | 301.8% |
| `pi05_expert_4cam` | T=50,Hq=8,N1=1184,N2=50,D=256,bias | **88.94** | 5.68% | **5.7** | 2.9% | 296.92 | 333.9% |
| `pi05_vlm_prefix_3cam` | T=928,Hq=8,N1=928,N2=0,D=256,bias | **596.69** | 0.47% | **11.8** | 6.0% | 3028.34 | 507.5% |
| `pi05_vlm_prefix_4cam` | T=1184,Hq=8,N1=1184,N2=0,D=256 | **905.36** | 2.26% | **12.7** | 6.4% | 4618.90 | 510.2% |

# Track B (Kernel Lab) Optimization Report: `k15_mqa_attention_d256`

![Optimization Progress](progress.png)


- **Model**: `github-copilot/gemini-4-neon:high` | **Campaign ID**: `tb_k15_mqa_attention_d256_m4_github-copilot-gemini-4-neon-high_20261212-090457` | **Date**: 2026-12-12T09:30:11
- **Seed**: `xpu-serve` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_mqa_attention.cpp (mqa_attention)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k15_mqa_attention_d256/`**: `False`
- **Total LLM Time**: 1428.1s | **Cost**: $2.8150

## Best Valid Result (Round 2)

- **Latency**: **`71.86 us`** | **Throughput**: **`19.1 TFLOPS`** (9.7% HW peak)
- **vs `ref_tuned`** (`704.53 us`, `1.9 TFLOPS`): **`980.5%`** (Anchor Score `144.46`)
- **vs Live `xpu-serve`** (`89.77 us`, `15.3 TFLOPS`): **`124.9%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 349.19 | 3.9 | 201.8% | 113.67 | 455.8 | NEW BEST |
| 2 | PASS | PASS | 71.86 | 19.1 | 980.5% | 144.46 | 454.3 | NEW BEST |
| 3 | PASS | PASS | 231.78 | 5.9 | 304.0% | 121.65 | 518.0 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi05_expert_3cam` | T=50,Hq=8,N1=928,N2=50,D=256,bias | **31.67** | 5.24% | **12.7** | 6.4% | 236.82 | 747.8% |
| `pi05_expert_2cam` | T=50,Hq=8,N1=672,N2=50,D=256,bias | **29.34** | 5.34% | **10.1** | 5.1% | 176.47 | 601.4% |
| `pi05_expert_4cam` | T=50,Hq=8,N1=1184,N2=50,D=256,bias | **32.41** | 6.89% | **15.6** | 7.9% | 296.92 | 916.1% |
| `pi05_vlm_prefix_3cam` | T=928,Hq=8,N1=928,N2=0,D=256,bias | **196.00** | 0.80% | **36.0** | 18.3% | 3028.34 | 1545.0% |
| `pi05_vlm_prefix_4cam` | T=1184,Hq=8,N1=1184,N2=0,D=256 | **324.48** | 1.71% | **35.4** | 18.0% | 4618.90 | 1423.5% |

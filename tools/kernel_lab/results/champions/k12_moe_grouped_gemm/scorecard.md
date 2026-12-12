# Track B (Kernel Lab) Optimization Report: `k12_moe_grouped_gemm`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-opus-5-5:medium` | **Campaign ID**: `tb_k12_moe_grouped_gemm_anthropic-claude-opus-5-5-medium_20261212-073244` | **Date**: 2026-12-12T07:48:43
- **Seed**: `champion` | **XMX Header**: `True` | **Rounds**: 5/5
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/moe/sycl_expert_gemm.cpp (expert_gemm_quant)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k12_moe_grouped_gemm/`**: `False`
- **Total LLM Time**: 886.5s | **Cost**: $2.3187

## Best Valid Result (Round 4)

- **Latency**: **`455.82 us`** | **Throughput**: **`23.5 TFLOPS`** (11.9% HW peak)
- **vs `ref_tuned`** (`1002.22 us`, `10.7 TFLOPS`): **`219.9%`** (Anchor Score `115.45`)
- **vs Live `xpu-serve`** (`527.65 us`, `20.3 TFLOPS`): **`115.8%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 556.29 | 19.2 | 180.2% | 111.55 | 106.4 | NEW BEST |
| 2 | PASS | PASS | 540.15 | 19.8 | 185.5% | 112.12 | 241.9 | NEW BEST |
| 3 | PASS | PASS | 572.72 | 18.7 | 175.0% | 110.97 | 241.5 |  |
| 4 | PASS | PASS | 455.82 | 23.5 | 219.9% | 115.45 | 148.1 | NEW BEST |
| 5 | PASS | PASS | 503.64 | 21.2 | 199.0% | 113.50 | 148.6 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `moe_t256_e32_k4_g128` | T=256,k=4,E=32,N=1024,K=2048,g=128 | **195.84** | 1.00% | **21.9** | 11.1% | 428.67 | 218.9% |
| `moe_t512_e64_k4_sym` | T=512,k=4,E=64,N=1024,K=2048,g=128 | **378.40** | 0.40% | **22.7** | 11.5% | 786.71 | 207.9% |
| `moe_t256_e64_k8_g64` | T=256,k=8,E=64,N=1536,K=2048,g=64 | **581.50** | 2.95% | **22.2** | 11.2% | 1500.20 | 258.0% |
| `moe_t512_e128_k8_sym` | T=512,k=8,E=128,N=1024,K=2048,g=128 | **772.30** | 0.29% | **22.2** | 11.3% | 1531.45 | 198.3% |
| `moe_t1024_e32_k2_g128` | T=1024,k=2,E=32,N=2048,K=2048,g=128 | **591.29** | 32.46% | **29.1** | 14.7% | 1305.07 | 220.7% |

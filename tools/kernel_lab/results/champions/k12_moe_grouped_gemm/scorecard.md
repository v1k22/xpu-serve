# Track B (Kernel Lab) Optimization Report: `k12_moe_grouped_gemm`

- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k12_moe_grouped_gemm_anthropic-claude-sonnet-5-5-high_20261212-065331` | **Date**: 2026-12-12T07:03:19
- **Seed**: `ref` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/moe/sycl_expert_gemm.cpp (expert_gemm_quant)`
- **Port Candidate**: No
- **Promoted to `results/champions/k12_moe_grouped_gemm/`**: `False`
- **Total LLM Time**: 544.2s | **Cost**: $0.8691

## Best Valid Result (Round 3)

- **Latency**: **`539.37 us`** | **Throughput**: **`19.8 TFLOPS`** (10.1% HW peak)
- **vs `ref_tuned`** (`1002.22 us`, `10.7 TFLOPS`): **`185.8%`** (Anchor Score `112.15`)
- **vs Live `xpu-serve`** (`527.65 us`, `20.3 TFLOPS`): **`97.8%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 1132.98 | 9.4 | 88.5% | 97.59 | 53.8 | NEW BEST |
| 2 | PASS | PASS | 1009.09 | 10.6 | 99.3% | 99.87 | 208.4 | NEW BEST |
| 3 | PASS | PASS | 539.37 | 19.8 | 185.8% | 112.15 | 282.0 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `moe_t256_e32_k4_g128` | T=256,k=4,E=32,N=1024,K=2048,g=128 | **273.68** | 1.87% | **15.7** | 8.0% | 428.67 | 156.6% |
| `moe_t512_e64_k4_sym` | T=512,k=4,E=64,N=1024,K=2048,g=128 | **426.63** | 2.10% | **20.1** | 10.2% | 786.71 | 184.4% |
| `moe_t256_e64_k8_g64` | T=256,k=8,E=64,N=1536,K=2048,g=64 | **710.36** | 6.72% | **18.1** | 9.2% | 1500.20 | 211.2% |
| `moe_t512_e128_k8_sym` | T=512,k=8,E=128,N=1024,K=2048,g=128 | **809.40** | 0.08% | **21.2** | 10.8% | 1531.45 | 189.2% |
| `moe_t1024_e32_k2_g128` | T=1024,k=2,E=32,N=2048,K=2048,g=128 | **679.93** | 39.29% | **25.3** | 12.8% | 1305.07 | 191.9% |

# Track B (Kernel Lab) Optimization Report: `k16_fused_fp16_geglu_gemm`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k16_fused_fp16_geglu_gemm_anthropic-claude-sonnet-5-5-high_20261212-062209` | **Date**: 2026-12-12T06:28:18
- **Seed**: `champion` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/gemm/sycl_geglu_gemm.cpp (geglu_gemm) & sycl_few_gemm.cpp (few_gemm_geglu)`
- **Port Candidate**: No
- **Promoted to `results/champions/k16_fused_fp16_geglu_gemm/`**: `False`
- **Total LLM Time**: 326.5s | **Cost**: $0.4895

## Best Valid Result (Round 2)

- **Latency**: **`422.49 us`** | **Throughput**: **`29.6 TFLOPS`** (15.0% HW peak)
- **vs `ref_tuned`** (`3588.17 us`, `3.5 TFLOPS`): **`849.3%`** (Anchor Score `145.05`)
- **vs Live `xpu-serve`** (`323.65 us`, `38.6 TFLOPS`): **`76.6%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 469.14 | 26.7 | 764.8% | 142.84 | 113.1 | NEW BEST |
| 2 | PASS | PASS | 422.49 | 29.6 | 849.3% | 145.05 | 163.4 | NEW BEST |
| 3 | PASS | PASS | 448.61 | 27.9 | 799.9% | 143.79 | 50.0 |  |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi05_expert_m50` | M=50,N=4096,K=1024 | **57.68** | 15.27% | **14.5** | 7.4% | 320.78 | 556.2% |
| `pi05_expert_m64` | M=64,N=4096,K=1024 | **47.16** | 6.37% | **22.8** | 11.6% | 322.32 | 683.5% |
| `gemma_m256_n8k` | M=256,N=8192,K=2048 | **428.03** | 3.37% | **40.1** | 20.4% | 4573.32 | 1068.5% |
| `pi05_vlm_3cam_m928` | M=928,N=16384,K=2048 | **3029.78** | 0.77% | **41.1** | 20.9% | 31603.81 | 1043.1% |
| `pi05_vlm_4cam_m1184` | M=1184,N=16384,K=2048 | **3816.51** | 0.72% | **41.6** | 21.1% | 39801.74 | 1042.9% |

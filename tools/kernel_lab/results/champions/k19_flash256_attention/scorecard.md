# Track B (Kernel Lab) Optimization Report: `k19_flash256_attention`

![Optimization Progress](progress.png)


- **Model**: `openai/gpt-6.3-astra:high` | **Campaign ID**: `tb_k19_flash256_attention_openai-gpt-6.3-astra-high_20261212-104700` | **Date**: 2026-12-12T11:07:32
- **Seed**: `xpu-serve` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_flash256_attention.cpp (flash256_attention)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k19_flash256_attention/`**: `True`
- **Total LLM Time**: 1141.0s | **Cost**: $2.4070

## Best Valid Result (Round 3)

- **Latency**: **`904.84 us`** | **Throughput**: **`39.1 TFLOPS`** (19.8% HW peak)
- **vs `ref_tuned`** (`21637.43 us`, `1.6 TFLOPS`): **`2391.3%`** (Anchor Score `206.01`)
- **vs Live `xpu-serve`** (`1138.54 us`, `31.1 TFLOPS`): **`125.8%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|
| 1 | FAIL | FAIL | — | — | — | 0.00 | 403.0 | 10261/17703/27964 | /tmp/xpu_serve_kernel_lab/work/eval_k19_flash256_attention_1797072830_404711/candidate.cpp |
| 2 | PASS | PASS | 1014.73 | 34.8 | 2132.3% | 202.18 | 323.0 | 12166/15694/27860 | NEW BEST |
| 3 | PASS | PASS | 904.84 | 39.1 | 2391.3% | 206.01 | 415.0 | 13584/19576/33160 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen35_4b_t512_fp16` | T=512,N=512,Hq=16,Hkv=4,D=256,FP16 | **75.52** | 16.27% | **28.5** | 14.5% | 1182.37 | 1565.7% |
| `qwen35_4b_t2048_fp16` | T=2048,N=2048,Hq=16,Hkv=4,D=256,FP16 | **818.01** | 1.63% | **42.0** | 21.3% | 17979.23 | 2197.9% |
| `qwen4_35b_t2048_fp16` | T=2048,N=2048,Hq=16,Hkv=2,D=256,FP16 | **887.82** | 6.42% | **38.7** | 19.7% | 17251.40 | 1943.1% |
| `qwen4_35b_chunk_n8k_i8` | T=2048,N=8192,Hq=16,Hkv=2,D=256,I8 | **5736.52** | 24.65% | **41.9** | 21.3% | 288305.71 | 5025.8% |
| `qwen38_27b_chunk_n4k` | T=1024,N=4096,Hq=24,Hkv=4,D=256,FP16 | **1927.96** | 68.49% | **46.8** | 23.8% | 44856.74 | 2326.6% |

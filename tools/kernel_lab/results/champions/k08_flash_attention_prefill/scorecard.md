# Track B (Kernel Lab) Optimization Report: `k08_flash_attention_prefill`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k08_flash_attention_prefill_anthropic-claude-sonnet-5-5-high_20261212-055923` | **Date**: 2026-12-12T06:10:07
- **Seed**: `ref` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_flash_attention.cpp (flash_attention)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k08_flash_attention_prefill/`**: `False`
- **Total LLM Time**: 608.6s | **Cost**: $0.9543

## Best Valid Result (Round 3)

- **Latency**: **`467.40 us`** | **Throughput**: **`17.9 TFLOPS`** (9.1% HW peak)
- **vs `ref_tuned`** (`2021.59 us`, `4.1 TFLOPS`): **`432.5%`** (Anchor Score `137.55`)
- **vs Live `xpu-serve`** (`806.32 us`, `10.4 TFLOPS`): **`172.5%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 958.25 | 8.7 | 211.0% | 119.14 | 104.4 | NEW BEST |
| 2 | PASS | PASS | 731.20 | 11.4 | 276.5% | 126.07 | 391.1 | NEW BEST |
| 3 | PASS | PASS | 467.40 | 17.9 | 432.5% | 137.55 | 113.1 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `prefill_t512_d64` | T=512,N=512,Hq=32,Hkv=8,D=64,causal | **74.29** | 6.81% | **14.5** | 7.4% | 359.06 | 483.4% |
| `prefill_t1024_d128` | T=1024,N=1024,Hq=32,Hkv=8,D=128,causal | **459.73** | 1.97% | **18.7** | 9.5% | 1983.10 | 431.4% |
| `prefill_t2048_d128` | T=2048,N=2048,Hq=32,Hkv=8,D=128,causal | **1666.07** | 0.47% | **20.6** | 10.5% | 7193.02 | 431.7% |
| `chunked_t512_n2048` | T=512,N=2048,Hq=32,Hkv=4,D=128,causal | **758.49** | 0.12% | **19.8** | 10.1% | 3394.41 | 447.5% |
| `full_t1024_noncausal` | T=1024,N=1024,Hq=16,Hkv=16,D=128,full | **516.89** | 8.07% | **16.6** | 8.4% | 1942.12 | 375.7% |

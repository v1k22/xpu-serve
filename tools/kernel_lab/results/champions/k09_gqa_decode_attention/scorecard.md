# Track B (Kernel Lab) Optimization Report: `k09_gqa_decode_attention`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k09_gqa_decode_attention_anthropic-claude-sonnet-5-5-high_20261212-055900` | **Date**: 2026-12-12T06:14:17
- **Seed**: `ref` | **XMX Header**: `False` | **Rounds**: 4/4
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_attention_rows.cpp (attention_rows + attention_combine)`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k09_gqa_decode_attention/`**: `False`
- **Total LLM Time**: 802.2s | **Cost**: $1.3156

## Best Valid Result (Round 4)

- **Latency**: **`303.95 us`** | **Throughput**: **`195.0 GB/s`** (42.8% HW peak)
- **vs `ref_tuned`** (`539.99 us`, `109.8 GB/s`): **`177.7%`** (Anchor Score `111.73`)
- **vs Live `xpu-serve`** (`664.11 us`, `89.2 GB/s`): **`218.5%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 359.00 | 165.1 | 150.4% | 108.33 | 237.9 | NEW BEST |
| 2 | PASS | PASS | 396.99 | 149.3 | 136.0% | 106.28 | 297.8 |  |
| 3 | PASS | PASS | 361.16 | 164.1 | 149.5% | 108.21 | 91.3 |  |
| 4 | PASS | PASS | 303.95 | 195.0 | 177.7% | 111.73 | 175.2 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `decode_t1_fp16_n16k` | T=1,Hq=32,Hkv=8,D=128,N=16384,FP16 | **208.58** | 90.74% | **321.9** | 70.6% | 245.87 | 117.9% |
| `decode_t1_fp16_n32k` | T=1,Hq=32,Hkv=4,D=128,N=32768,FP16 | **233.83** | 19.43% | **287.1** | 63.0% | 388.36 | 166.1% |
| `decode_t1_i8_n32k` | T=1,Hq=32,Hkv=8,D=128,N=32768,I8 | **286.48** | 18.95% | **241.7** | 53.0% | 402.41 | 140.5% |
| `verify_t4_fp16_n16k` | T=4,Hq=32,Hkv=8,D=128,N=16384,FP16 | **298.17** | 54.56% | **225.5** | 49.5% | 766.56 | 257.1% |
| `verify_t8_i8_n16k` | T=8,Hq=32,Hkv=8,D=128,N=16384,I8 | **622.69** | 19.04% | **56.0** | 12.3% | 1558.71 | 250.3% |

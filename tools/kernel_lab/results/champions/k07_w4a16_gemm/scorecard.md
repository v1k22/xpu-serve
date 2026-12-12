# Track B (Kernel Lab) Optimization Report: `k07_w4a16_gemm`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k07_w4a16_gemm_anthropic-claude-sonnet-5-5-high_20261212-070142` | **Date**: 2026-12-12T07:06:47
- **Seed**: `ref` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/gemm/sycl_quant_gemm.cpp (quant_gemm_tiled)`
- **Port Candidate**: No
- **Promoted to `results/champions/k07_w4a16_gemm/`**: `False`
- **Total LLM Time**: 270.7s | **Cost**: $0.5385

## Best Valid Result (Round 3)

- **Latency**: **`513.20 us`** | **Throughput**: **`23.4 TFLOPS`** (11.9% HW peak)
- **vs `ref_tuned`** (`623.93 us`, `19.3 TFLOPS`): **`121.6%`** (Anchor Score `105.42`)
- **vs Live `xpu-serve`** (`385.24 us`, `31.2 TFLOPS`): **`75.1%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 1066.81 | 11.3 | 58.5% | 85.11 | 92.3 | NEW BEST |
| 2 | PASS | PASS | 585.08 | 20.6 | 106.6% | 101.78 | 80.5 | NEW BEST |
| 3 | PASS | PASS | 513.20 | 23.4 | 121.6% | 105.42 | 97.9 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `prefill_m64_g128` | 64x4096x4096,g128,aff | **140.78** | 18.68% | **15.2** | 7.7% | 496.31 | 352.5% |
| `prefill_m128_sym_g64` | 128x4096x4096,g64,sym | **221.31** | 0.31% | **19.4** | 9.9% | 189.21 | 85.5% |
| `prefill_m512_g128` | 512x4096x4096,g128,aff | **661.84** | 0.29% | **26.0** | 13.2% | 620.77 | 93.8% |
| `prefill_m1024_g128` | 1024x4096x4096,g128,aff | **1165.73** | 0.39% | **29.5** | 15.0% | 1179.21 | 101.2% |
| `mlp_m512_n11008_sym` | 512x11008x4096,g64,sym | **1480.90** | 0.21% | **31.2** | 15.8% | 1375.53 | 92.9% |

# Track B (Kernel Lab) Optimization Report: `k17_block_attention_d72`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k17_block_attention_d72_anthropic-claude-sonnet-5-5-high_20261212-065016` | **Date**: 2026-12-12T07:01:12
- **Seed**: `champion` | **XMX Header**: `True` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/backend/sycl/attention/sycl_block_attention.cpp (block_attention_d72)`
- **Port Candidate**: No
- **Promoted to `results/champions/k17_block_attention_d72/`**: `False`
- **Total LLM Time**: 622.0s | **Cost**: $0.9088

## Best Valid Result (Round 3)

- **Latency**: **`112.10 us`** | **Throughput**: **`11.0 TFLOPS`** (5.6% HW peak)
- **vs `ref_tuned`** (`3037.73 us`, `0.4 TFLOPS`): **`2709.8%`** (Anchor Score `339.18`)
- **vs Live `xpu-serve`** (`65.07 us`, `19.0 TFLOPS`): **`58.0%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (TFLOPS) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 268.30 | 4.6 | 1132.2% | 275.92 | 114.3 | NEW BEST |
| 2 | PASS | PASS | 182.80 | 6.8 | 1661.8% | 303.74 | 135.8 | NEW BEST |
| 3 | PASS | PASS | 112.10 | 11.0 | 2709.8% | 339.18 | 371.9 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (TFLOPS) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi05_siglip_2cam` | B=2,blk=256,H=16,D=72 | **59.57** | 7.79% | **10.1** | 5.1% | 2557.70 | 4293.7% |
| `pi05_siglip_3cam` | B=3,blk=256,H=16,D=72 | **101.98** | 7.27% | **8.9** | 4.5% | 2590.07 | 2539.7% |
| `pi05_siglip_4cam` | B=4,blk=256,H=16,D=72 | **97.58** | 0.98% | **12.4** | 6.3% | 2655.54 | 2721.4% |
| `pi05_siglip_6cam` | B=6,blk=256,H=16,D=72 | **148.59** | 0.41% | **12.2** | 6.2% | 2764.81 | 1860.7% |
| `pi05_siglip_8cam` | B=8,blk=256,H=16,D=72 | **200.98** | 2.19% | **12.0** | 6.1% | 5318.25 | 2646.2% |

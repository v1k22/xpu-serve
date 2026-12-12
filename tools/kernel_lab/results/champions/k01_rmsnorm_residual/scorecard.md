# SYCL-Bench Scorecard: `k01_rmsnorm_residual` (Level 1 — Fused RMSNorm + Residual Add (FP16))

![Optimization Progress](progress.png)


- **Model**: `deepseek/deepseek-flash:low` (resolved: `deepseek/deepseek-flash`)
- **Run ID**: `k01_rmsnorm_residual_deepseek-deepseek-flash-low_20261211-180534` | **Date**: 2026-12-11T18:07:56 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 127.1s | **Tokens**: 1340 in / 27940 out | **Cost**: $0.0339

## SOTA-Normalized Score: **99.97 / 100**
*(Anchor Score vs `ref_tuned`: **99.97** | Current 100-pt Ceiling: `156.16 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **156.19** | 230.96 | 156.16 |
| Geometric Mean Throughput (GB/s) | **386.2** (84.7% peak) | 261.1 | 386.2 |
| Speedup vs Naive | **1.48x** | 1.00x | 1.48x |
| Efficiency vs Tuned Ref | **100.0%** | 67.6% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_tiny_odd` | 1 x 255 | edge | PASS | 0.00210 | 0.00080 |
| `edge_odd_prime` | 13 x 1537 | edge | PASS | 0.00210 | 0.00090 |
| `edge_wide_odd` | 37 x 4093 | edge | PASS | 0.00220 | 0.00090 |
| `narrow2048_h2560` | 2048 x 2560 | perf | PASS | 0.00220 | 0.00140 |
| `nonpow2_2048_h3072` | 2048 x 3072 | perf | PASS | 0.00220 | 0.00120 |
| `mid2048_h4096` | 2048 x 4096 | perf | PASS | 0.00220 | 0.00160 |
| `tall2048_h5120` | 2048 x 5120 | perf | PASS | 0.00220 | 0.00100 |
| `wide1024_h8192` | 1024 x 8192 | perf | PASS | 0.00220 | 0.00110 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `narrow2048_h2560` | 2048 x 2560 | **107.58** | 0.37% | **389.9** | 85.5% | 152.83 | 107.69 | 1.42x | 100.1% |
| `nonpow2_2048_h3072` | 2048 x 3072 | **129.58** | 0.37% | **388.5** | 85.2% | 197.86 | 129.94 | 1.53x | 100.3% |
| `mid2048_h4096` | 2048 x 4096 | **175.66** | 0.62% | **382.1** | 83.8% | 248.59 | 176.61 | 1.42x | 100.5% |
| `tall2048_h5120` | 2048 x 5120 | **216.93** | 0.15% | **386.7** | 84.8% | 315.35 | 216.28 | 1.45x | 99.7% |
| `wide1024_h8192` | 1024 x 8192 | **174.97** | 0.25% | **383.6** | 84.1% | 277.24 | 173.76 | 1.58x | 99.3% |

## Attempt Log

- **Attempt 1**: LLM `127.1s` (`27940` out tok), compile=`True`, correct=`True`

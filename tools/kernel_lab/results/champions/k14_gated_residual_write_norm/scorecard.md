# SYCL-Bench Scorecard: `k14_gated_residual_write_norm` (Level 3 — 4-Stream Gated Residual Write + RMSNorm (Qwen4 Hyper-Connections))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k14_gated_residual_write_norm_anthropic-claude-sonnet-5-5-high_20261211-211723` | **Date**: 2026-12-11T21:18:14 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 36.5s | **Tokens**: 4 in / 5427 out | **Cost**: $0.0583

## SOTA-Normalized Score: **98.85 / 100**
*(Anchor Score vs `ref_tuned`: **98.85** | Current 100-pt Ceiling: `338.67 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **341.58** | 614.42 | 338.67 |
| Geometric Mean Throughput (GB/s) | **389.8** (85.5% peak) | 216.7 | 393.1 |
| Speedup vs Naive | **1.80x** | 1.00x | 1.81x |
| Efficiency vs Tuned Ref | **99.1%** | 55.1% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_odd_d` | 7x4x137 | edge | PASS | 0.00100 | 0.00050 |
| `edge_s2_w1` | 11x2x515 | edge | PASS | 0.00100 | 0.00050 |
| `edge_large_d` | 3x4x10240 | edge | PASS | 0.00100 | 0.00170 |
| `prefill_r512_s4_d2048` | 512x4x2048 | perf | PASS | 0.00100 | 0.00100 |
| `prefill_r1024_s4_d4096` | 1024x4x4096 | perf | PASS | 0.00100 | 0.02260 |
| `prefill_r512_s4_d5120` | 512x4x5120 | perf | PASS | 0.00100 | 0.01000 |
| `prefill_r512_s4_d8192` | 512x4x8192 | perf | PASS | 0.00100 | 0.01030 |
| `prefill_r2048_s4_d2560` | 2048x4x2560 | perf | PASS | 0.00100 | 0.00330 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_r512_s4_d2048` | 512x4x2048 | **118.33** | 0.78% | **390.0** | 85.5% | 211.19 | 118.23 | 1.78x | 99.9% |
| `prefill_r1024_s4_d4096` | 1024x4x4096 | **472.71** | 0.11% | **390.4** | 85.6% | 837.73 | 467.32 | 1.77x | 98.9% |
| `prefill_r512_s4_d5120` | 512x4x5120 | **297.47** | 0.28% | **387.8** | 85.0% | 539.34 | 295.86 | 1.81x | 99.5% |
| `prefill_r512_s4_d8192` | 512x4x8192 | **475.59** | 0.64% | **388.1** | 85.1% | 898.22 | 466.06 | 1.89x | 98.0% |
| `prefill_r2048_s4_d2560` | 2048x4x2560 | **587.60** | 0.07% | **392.6** | 86.1% | 1021.64 | 584.83 | 1.74x | 99.5% |

## Attempt Log

- **Attempt 1**: LLM `36.5s` (`5427` out tok), compile=`True`, correct=`True`

# SYCL-Bench Scorecard: `k04_fp16_gemm` (Level 1 — Dense FP16 GEMM (A @ B^T, FP32 Accumulate))

![Optimization Progress](progress.png)


- **Model**: `github-copilot/gemini-4-neon:high` (resolved: `github-copilot/gemini-4-neon`)
- **Run ID**: `k04_fp16_gemm_github-copilot-gemini-4-neon-high_20261211-201410` | **Date**: 2026-12-11T20:20:58 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 197 TFLOPS)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 390.2s | **Tokens**: 1339 in / 56327 out | **Cost**: $0.8489

## SOTA-Normalized Score: **94.76 / 100**
*(Anchor Score vs `ref_tuned`: **94.76** | Current 100-pt Ceiling: `574.53 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **732.34** | 23389.24 | 574.53 |
| Geometric Mean Throughput (TFLOPS) | **28.6** (14.5% peak) | 0.9 | 36.4 |
| Speedup vs Naive | **31.94x** | 1.00x | 40.71x |
| Efficiency vs Tuned Ref | **78.5%** | 2.5% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_tiny_odd` | 17x19x33 | edge | PASS | 0.00000 | 0.00000 |
| `edge_nonpow2` | 63x129x97 | edge | PASS | 0.00000 | 0.00010 |
| `edge_tall_odd` | 131x77x257 | edge | PASS | 0.00000 | 0.00040 |
| `sq_1024` | 1024x1024x1024 | perf | PASS | 0.00000 | 0.00000 |
| `prefill_m512_k4096` | 512x4096x4096 | perf | PASS | 0.00000 | 0.00010 |
| `prefill_m1024_k4096` | 1024x4096x4096 | perf | PASS | 0.00000 | 0.02690 |
| `prefill_m2048_k4096` | 2048x4096x4096 | perf | PASS | 0.00000 | 0.00000 |
| `mlp_m512_n11008` | 512x11008x4096 | perf | PASS | 0.00000 | 0.00010 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (TFLOPS) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sq_1024` | 1024x1024x1024 | **179.55** | 9.32% | **12.0** | 6.1% | 2355.93 | 64.56 | 13.12x | 36.0% |
| `prefill_m512_k4096` | 512x4096x4096 | **619.63** | 1.62% | **27.7** | 14.1% | 19429.82 | 472.20 | 31.36x | 76.2% |
| `prefill_m1024_k4096` | 1024x4096x4096 | **940.15** | 0.75% | **36.5** | 18.6% | 38483.28 | 906.58 | 40.93x | 96.4% |
| `prefill_m2048_k4096` | 2048x4096x4096 | **1668.85** | 12.98% | **41.2** | 20.9% | 76684.74 | 1688.47 | 45.95x | 101.2% |
| `mlp_m512_n11008` | 512x11008x4096 | **1206.83** | 0.73% | **38.3** | 19.4% | 51816.55 | 1341.58 | 42.94x | 111.2% |

## Attempt Log

- **Attempt 1**: LLM `390.2s` (`56327` out tok), compile=`True`, correct=`True`

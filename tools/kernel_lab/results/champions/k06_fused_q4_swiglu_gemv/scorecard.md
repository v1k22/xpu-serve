# SYCL-Bench Scorecard: `k06_fused_q4_swiglu_gemv` (Level 2 — Fused Q4 Gate+Up GEMV + SwiGLU (xpu-serve Q4 Layout))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k06_fused_q4_swiglu_gemv_anthropic-claude-sonnet-5-5-high_20261211-211111` | **Date**: 2026-12-11T21:12:08 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 40.2s | **Tokens**: 4 in / 5887 out | **Cost**: $0.0646

## SOTA-Normalized Score: **71.35 / 100**
*(Anchor Score vs `ref_tuned`: **71.35** | Current 100-pt Ceiling: `185.79 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **324.34** | 880.39 | 185.79 |
| Geometric Mean Throughput (GB/s) | **178.5** (39.1% peak) | 65.8 | 311.6 |
| Speedup vs Naive | **2.71x** | 1.00x | 4.74x |
| Efficiency vs Tuned Ref | **57.3%** | 21.1% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_m1_sym_oddn` | M=1,N=137,K=384,g32,sym | edge | PASS | 0.00000 | 0.00000 |
| `edge_m3_aff_g64` | M=3,N=257,K=640,g64,aff | edge | PASS | 0.00000 | 0.00010 |
| `edge_m7_sym_g128` | M=7,N=513,K=1152,g128,sym | edge | PASS | 0.00000 | 0.00090 |
| `decode_m1_11k_g128` | M=1,N=11008,K=4096,g128,aff | perf | PASS | 0.00000 | 0.00040 |
| `decode_m1_14k_sym_g64` | M=1,N=14336,K=4096,g64,sym | perf | PASS | 0.00000 | 0.00020 |
| `decode_m1_12k_k5120` | M=1,N=12288,K=5120,g128,aff | perf | PASS | 0.00000 | 0.00020 |
| `verify_m4_11k_g128` | M=4,N=11008,K=4096,g128,aff | perf | PASS | 0.00000 | 0.00070 |
| `verify_m8_12k_sym_g64` | M=8,N=12288,K=5120,g64,sym | perf | PASS | 0.00000 | 0.00020 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_m1_11k_g128` | M=1,N=11008,K=4096,g128,aff | **123.09** | 3.74% | **389.7** | 85.5% | 419.59 | 119.99 | 3.41x | 97.5% |
| `decode_m1_14k_sym_g64` | M=1,N=14336,K=4096,g64,sym | **148.32** | 1.12% | **421.1** | 92.4% | 473.90 | 149.51 | 3.20x | 100.8% |
| `decode_m1_12k_k5120` | M=1,N=12288,K=5120,g128,aff | **159.09** | 2.45% | **420.6** | 92.2% | 576.71 | 163.03 | 3.63x | 102.5% |
| `verify_m4_11k_g128` | M=4,N=11008,K=4096,g128,aff | **659.28** | 0.18% | **73.0** | 16.0% | 1350.65 | 170.12 | 2.05x | 25.8% |
| `verify_m8_12k_sym_g64` | M=8,N=12288,K=5120,g64,sym | **1874.36** | 0.29% | **36.0** | 7.9% | 3414.73 | 444.89 | 1.82x | 23.7% |

## Attempt Log

- **Attempt 1**: LLM `40.2s` (`5887` out tok), compile=`True`, correct=`True`

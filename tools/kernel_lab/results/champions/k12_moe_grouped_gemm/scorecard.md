# SYCL-Bench Scorecard: `k12_moe_grouped_gemm` (Level 3 — MoE Token-Expert Grouping + Grouped Q4 Expert GEMM (FP32 Out))

- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k12_moe_grouped_gemm_anthropic-claude-sonnet-5-5-high_20261211-212105` | **Date**: 2026-12-11T21:22:29 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 197 TFLOPS)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 67.0s | **Tokens**: 4 in / 9611 out | **Cost**: $0.1016

## SOTA-Normalized Score: **80.02 / 100**
*(Anchor Score vs `ref_tuned`: **80.02** | Current 100-pt Ceiling: `1002.22 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **2775.52** | 59221.99 | 1002.22 |
| Geometric Mean Throughput (TFLOPS) | **3.9** (2.0% peak) | 0.2 | 10.7 |
| Speedup vs Naive | **21.34x** | 1.00x | 59.09x |
| Efficiency vs Tuned Ref | **36.1%** | 1.7% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_small_affine_skew` | T=13,k=2,E=8,N=72,K=128,g=32 | edge | PASS | 0.00150 | 1.06880 |
| `edge_sym_g64_skew` | T=19,k=3,E=12,N=96,K=256,g=64 | edge | PASS | 0.00080 | 0.57540 |
| `edge_hot_experts` | T=37,k=2,E=4,N=128,K=128,g=128 | edge | PASS | 0.00200 | 1.95890 |
| `moe_t256_e32_k4_g128` | T=256,k=4,E=32,N=1024,K=2048,g=128 | perf | PASS | 0.00560 | 2.59860 |
| `moe_t512_e64_k4_sym` | T=512,k=4,E=64,N=1024,K=2048,g=128 | perf | PASS | 0.00290 | 2.80090 |
| `moe_t256_e64_k8_g64` | T=256,k=8,E=64,N=1536,K=2048,g=64 | perf | PASS | 0.00610 | 5.41550 |
| `moe_t512_e128_k8_sym` | T=512,k=8,E=128,N=1024,K=2048,g=128 | perf | PASS | 0.00230 | 8.40050 |
| `moe_t1024_e32_k2_g128` | T=1024,k=2,E=32,N=2048,K=2048,g=128 | perf | PASS | 0.00640 | 6.28170 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (TFLOPS) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `moe_t256_e32_k4_g128` | T=256,k=4,E=32,N=1024,K=2048,g=128 | **1250.52** | 13.17% | **3.4** | 1.7% | 23656.93 | 428.67 | 18.92x | 34.3% |
| `moe_t512_e64_k4_sym` | T=512,k=4,E=64,N=1024,K=2048,g=128 | **2289.20** | 0.66% | **3.8** | 1.9% | 46972.22 | 786.71 | 20.52x | 34.4% |
| `moe_t256_e64_k8_g64` | T=256,k=8,E=64,N=1536,K=2048,g=64 | **3433.19** | 0.21% | **3.8** | 1.9% | 74445.99 | 1500.20 | 21.68x | 43.7% |
| `moe_t512_e128_k8_sym` | T=512,k=8,E=128,N=1024,K=2048,g=128 | **4339.93** | 0.38% | **4.0** | 2.0% | 93744.81 | 1531.45 | 21.60x | 35.3% |
| `moe_t1024_e32_k2_g128` | T=1024,k=2,E=32,N=2048,K=2048,g=128 | **3861.59** | 2.38% | **4.5** | 2.3% | 93934.88 | 1305.07 | 24.33x | 33.8% |

## Attempt Log

- **Attempt 1**: LLM `67.0s` (`9611` out tok), compile=`True`, correct=`True`

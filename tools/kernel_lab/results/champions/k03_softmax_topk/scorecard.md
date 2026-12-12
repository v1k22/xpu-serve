# SYCL-Bench Scorecard: `k03_softmax_topk` (Level 1 — Row Softmax + Deterministic Top-K Selection (FP32))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k03_softmax_topk_anthropic-claude-sonnet-5-5-high_20261211-210423` | **Date**: 2026-12-11T21:10:09 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 333.6s | **Tokens**: 4 in / 43410 out | **Cost**: $0.4389

## SOTA-Normalized Score: **97.39 / 100**
*(Anchor Score vs `ref_tuned`: **97.39** | Current 100-pt Ceiling: `255.67 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **287.87** | 9672.81 | 255.67 |
| Geometric Mean Throughput (GB/s) | **80.9** (17.7% peak) | 2.4 | 91.1 |
| Speedup vs Naive | **33.60x** | 1.00x | 37.83x |
| Efficiency vs Tuned Ref | **88.8%** | 2.6% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_odd_ties` | 7x73,k=5 | edge | PASS | 0.00000 | 0.00000 |
| `edge_router_odd_k9` | 13x513,k=9 | edge | PASS | 0.00000 | 0.00000 |
| `edge_vocab_odd_k33` | 3x4099,k=33 | edge | PASS | 0.00000 | 0.00000 |
| `moe_r8192_e256_k8` | 8192x256,k=8 | perf | PASS | 0.00000 | 0.00000 |
| `moe_r4096_e512_k16` | 4096x512,k=16 | perf | PASS | 0.00000 | 0.00000 |
| `vocab_r256_w32k_k32` | 256x32768,k=32 | perf | PASS | 0.00000 | 0.00000 |
| `vocab_r128_w128k_k50` | 128x128256,k=50 | perf | PASS | 0.00000 | 0.00000 |
| `vocab_r64_w152k_k64` | 64x152064,k=64 | perf | PASS | 0.00000 | 0.00000 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `moe_r8192_e256_k8` | 8192x256,k=8 | **185.49** | 17.95% | **48.0** | 10.5% | 447.56 | 104.48 | 2.41x | 56.3% |
| `moe_r4096_e512_k16` | 4096x512,k=16 | **149.78** | 0.05% | **59.5** | 13.0% | 818.92 | 188.20 | 5.47x | 125.6% |
| `vocab_r256_w32k_k32` | 256x32768,k=32 | **273.33** | 0.27% | **123.0** | 27.0% | 11881.34 | 364.25 | 43.47x | 133.3% |
| `vocab_r128_w128k_k50` | 128x128256,k=50 | **593.26** | 0.21% | **110.8** | 24.3% | 102425.94 | 511.39 | 172.65x | 86.2% |
| `vocab_r64_w152k_k64` | 64x152064,k=64 | **438.77** | 0.30% | **88.8** | 19.5% | 189845.13 | 298.27 | 432.68x | 68.0% |

## Attempt Log

- **Attempt 1**: LLM `333.6s` (`43410` out tok), compile=`True`, correct=`True`

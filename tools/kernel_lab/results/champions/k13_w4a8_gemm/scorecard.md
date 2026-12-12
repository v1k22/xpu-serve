# SYCL-Bench Scorecard: `k13_w4a8_gemm` (Level 3 — Dynamic Per-Group INT8 Activation Quant + W4A8 GEMM (FP32 Out))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k13_w4a8_gemm_anthropic-claude-sonnet-5-5-high_20261211-212229` | **Date**: 2026-12-11T21:23:38 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 394 TOPS)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 52.8s | **Tokens**: 4 in / 7880 out | **Cost**: $0.0847

## SOTA-Normalized Score: **81.75 / 100**
*(Anchor Score vs `ref_tuned`: **81.75** | Current 100-pt Ceiling: `1719.30 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **4427.10** | 108526.30 | 1719.30 |
| Geometric Mean Throughput (TOPS) | **6.2** (1.6% peak) | 0.2 | 16.1 |
| Speedup vs Naive | **24.51x** | 1.00x | 63.12x |
| Efficiency vs Tuned Ref | **38.8%** | 1.6% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_small_affine_g64` | 19x72x128,g=64,aff | edge | PASS | 0.00000 | 0.00010 |
| `edge_odd_m_sym_g128` | 37x96x256,g=128,sym | edge | PASS | 0.00000 | 0.00020 |
| `edge_m1_g64` | 1x128x256,g=64,aff | edge | PASS | 0.00000 | 0.00000 |
| `prefill_m256_n4k_g128` | 256x4096x4096,g=128,aff | perf | PASS | 0.00000 | 0.00880 |
| `prefill_m512_n4k_sym_g64` | 512x4096x4096,g=64,sym | perf | PASS | 0.00000 | 0.00360 |
| `prefill_m1024_n4k_g128` | 1024x4096x4096,g=128,aff | perf | PASS | 0.00000 | 0.00510 |
| `prefill_m512_n11k_sym_g128` | 512x11008x4096,g=128,sym | perf | PASS | 0.00000 | 0.01230 |
| `prefill_m1024_n8k_g64` | 1024x8192x4096,g=64,aff | perf | PASS | 0.00000 | 0.18020 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (TOPS) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_m256_n4k_g128` | 256x4096x4096,g=128,aff | **1567.31** | 22.52% | **5.5** | 1.4% | 44687.59 | 633.72 | 28.51x | 40.4% |
| `prefill_m512_n4k_sym_g64` | 512x4096x4096,g=64,sym | **2871.22** | 5.38% | **6.0** | 1.5% | 91494.33 | 816.68 | 31.87x | 28.4% |
| `prefill_m1024_n4k_g128` | 1024x4096x4096,g=128,aff | **5178.95** | 1.20% | **6.6** | 1.7% | 181916.39 | 2196.14 | 35.13x | 42.4% |
| `prefill_m512_n11k_sym_g128` | 512x11008x4096,g=128,sym | **6677.11** | 0.17% | **6.9** | 1.8% | 51480.76 | 2604.11 | 7.71x | 39.0% |
| `prefill_m1024_n8k_g64` | 1024x8192x4096,g=64,aff | **10928.00** | 0.12% | **6.3** | 1.6% | 393167.14 | 5075.60 | 35.98x | 46.4% |

## Attempt Log

- **Attempt 1**: LLM `52.8s` (`7880` out tok), compile=`True`, correct=`True`

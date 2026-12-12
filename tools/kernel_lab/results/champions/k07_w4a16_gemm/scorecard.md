# SYCL-Bench Scorecard: `k07_w4a16_gemm` (Level 2 — Tiled W4A16 Quantized GEMM (M=32..1024, xpu-serve Q4 Layout))

- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k07_w4a16_gemm_anthropic-claude-sonnet-5-5-high_20261211-211208` | **Date**: 2026-12-11T21:14:01 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 197 TFLOPS)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 101.2s | **Tokens**: 4 in / 13821 out | **Cost**: $0.1434

## SOTA-Normalized Score: **78.54 / 100**
*(Anchor Score vs `ref_tuned`: **78.54** | Current 100-pt Ceiling: `623.93 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **1351.65** | 11132.13 | 623.93 |
| Geometric Mean Throughput (TFLOPS) | **8.9** (4.5% peak) | 1.1 | 19.3 |
| Speedup vs Naive | **8.24x** | 1.00x | 17.84x |
| Efficiency vs Tuned Ref | **46.2%** | 5.6% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_odd_sym_g32` | 17x37x96,g32,sym | edge | PASS | 0.00030 | 0.07540 |
| `edge_odd_aff_g64` | 33x129x192,g64,aff | edge | PASS | 0.00090 | 2.65240 |
| `edge_odd_sym_g128` | 65x77x256,g128,sym | edge | PASS | 0.00070 | 2.15640 |
| `prefill_m64_g128` | 64x4096x4096,g128,aff | perf | PASS | 0.00330 | 0.38660 |
| `prefill_m128_sym_g64` | 128x4096x4096,g64,sym | perf | PASS | 0.00180 | 0.03720 |
| `prefill_m512_g128` | 512x4096x4096,g128,aff | perf | PASS | 0.00330 | 0.01560 |
| `prefill_m1024_g128` | 1024x4096x4096,g128,aff | perf | PASS | 0.00290 | 0.10650 |
| `mlp_m512_n11008_sym` | 512x11008x4096,g64,sym | perf | PASS | 0.00160 | 0.16990 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (TFLOPS) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_m64_g128` | 64x4096x4096,g128,aff | **536.84** | 12.97% | **4.0** | 2.0% | 2108.47 | 496.31 | 3.93x | 92.5% |
| `prefill_m128_sym_g64` | 128x4096x4096,g64,sym | **463.96** | 0.27% | **9.3** | 4.7% | 4058.85 | 189.21 | 8.75x | 40.8% |
| `prefill_m512_g128` | 512x4096x4096,g128,aff | **1516.61** | 0.31% | **11.3** | 5.8% | 15608.17 | 620.77 | 10.29x | 40.9% |
| `prefill_m1024_g128` | 1024x4096x4096,g128,aff | **3052.32** | 0.25% | **11.3** | 5.7% | 31204.84 | 1179.21 | 10.22x | 38.6% |
| `mlp_m512_n11008_sym` | 512x11008x4096,g64,sym | **3912.86** | 0.55% | **11.8** | 6.0% | 41015.45 | 1375.53 | 10.48x | 35.2% |

## Attempt Log

- **Attempt 1**: LLM `101.2s` (`13821` out tok), compile=`True`, correct=`True`

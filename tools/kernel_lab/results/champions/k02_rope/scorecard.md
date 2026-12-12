# SYCL-Bench Scorecard: `k02_rope` (Level 1 — Multi-Section & Interleaved RoPE (FP32))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k02_rope_anthropic-claude-sonnet-5-5-high_20261211-190045` | **Date**: 2026-12-11T19:02:35 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **2 / 2** *(retry triggered: Attempt 1 failed at done: 8 shape(s) failed: edge_partial_odd (Mismatch in y at idx=28 (got=-0.906658, ref=-0.906409)))*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 86.2s | **Tokens**: 8 in / 11327 out | **Cost**: $0.1325

## SOTA-Normalized Score: **99.54 / 100**
*(Anchor Score vs `ref_tuned`: **99.54** | Current 100-pt Ceiling: `199.03 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **199.60** | 324.76 | 199.03 |
| Geometric Mean Throughput (GB/s) | **386.3** (84.7% peak) | 237.4 | 387.4 |
| Speedup vs Naive | **1.63x** | 1.00x | 1.63x |
| Efficiency vs Tuned Ref | **99.7%** | 61.3% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_partial_odd` | T=7,H=13,D=99,R=54 | edge | PASS | 0.00000 | 0.00010 |
| `edge_interleaved_axes` | T=11,H=19,D=134,R=96,intlv,axes | edge | PASS | 0.00000 | 0.00040 |
| `edge_tiny_interleaved` | T=1,H=3,D=70,R=70,intlv | edge | PASS | 0.00000 | 0.00000 |
| `prefill_h32_d128` | T=2048,H=32,D=128,R=128 | perf | PASS | 0.00000 | 0.07920 |
| `partial_h32_d256_r64` | T=1024,H=32,D=256,R=64 | perf | PASS | 0.00000 | 0.01810 |
| `mrope3_axes_h32_d128` | T=2048,H=32,D=128,R=128,axes | perf | PASS | 0.00000 | 0.05730 |
| `interleaved_h32_d128` | T=2048,H=32,D=128,R=128,intlv | perf | PASS | 0.00000 | 0.02710 |
| `wide_h64_d128` | T=2048,H=64,D=128,R=128 | perf | PASS | 0.00000 | 0.08150 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_h32_d128` | T=2048,H=32,D=128,R=128 | **172.58** | 0.26% | **388.9** | 85.3% | 264.75 | 173.38 | 1.53x | 100.5% |
| `partial_h32_d256_r64` | T=1024,H=32,D=256,R=64 | **178.18** | 0.46% | **376.7** | 82.6% | 317.79 | 176.21 | 1.78x | 98.9% |
| `mrope3_axes_h32_d128` | T=2048,H=32,D=128,R=128,axes | **172.71** | 0.64% | **388.7** | 85.2% | 279.02 | 172.45 | 1.62x | 99.9% |
| `interleaved_h32_d128` | T=2048,H=32,D=128,R=128,intlv | **174.67** | 0.24% | **384.3** | 84.3% | 291.27 | 173.59 | 1.67x | 99.4% |
| `wide_h64_d128` | T=2048,H=64,D=128,R=128 | **341.54** | 0.14% | **393.0** | 86.2% | 528.31 | 341.52 | 1.55x | 100.0% |

## Attempt Log

- **Attempt 1**: LLM `60.2s` (`7671` out tok), compile=`True`, correct=`False`, error=`8 shape(s) failed: edge_partial_odd (Mismatch in y at idx=28 (got=-0.906658, ref=-0.906409))`
- **Attempt 2**: LLM `26.0s` (`3656` out tok), compile=`True`, correct=`True`

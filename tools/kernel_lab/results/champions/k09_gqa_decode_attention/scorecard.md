# SYCL-Bench Scorecard: `k09_gqa_decode_attention` (Level 2 — GQA Flash-Decoding Attention with Split-K (FP16 & INT8 KV Cache))

- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k09_gqa_decode_attention_anthropic-claude-sonnet-5-5-high_20261211-211842` | **Date**: 2026-12-11T21:21:05 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 123.1s | **Tokens**: 4 in / 17876 out | **Cost**: $0.1842

## SOTA-Normalized Score: **90.62 / 100**
*(Anchor Score vs `ref_tuned`: **90.62** | Current 100-pt Ceiling: `539.99 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **855.19** | 27199.99 | 539.99 |
| Geometric Mean Throughput (GB/s) | **69.3** (15.2% peak) | 2.2 | 109.8 |
| Speedup vs Naive | **31.81x** | 1.00x | 50.37x |
| Efficiency vs Tuned Ref | **63.1%** | 2.0% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_t1_fp16_d64_oddn` | T=1,Hq=6,Hkv=2,D=64,N=137,FP16 | edge | PASS | 0.00000 | 0.00030 |
| `edge_t3_i8_d128_oddn` | T=3,Hq=8,Hkv=2,D=128,N=259,I8 | edge | PASS | 0.00000 | 0.00040 |
| `edge_t2_fp16_d96_full` | T=2,Hq=4,Hkv=4,D=96,N=193,FP16 | edge | PASS | 0.00000 | 0.00000 |
| `decode_t1_fp16_n16k` | T=1,Hq=32,Hkv=8,D=128,N=16384,FP16 | perf | PASS | 0.00000 | 0.00030 |
| `decode_t1_fp16_n32k` | T=1,Hq=32,Hkv=4,D=128,N=32768,FP16 | perf | PASS | 0.00000 | 0.00010 |
| `decode_t1_i8_n32k` | T=1,Hq=32,Hkv=8,D=128,N=32768,I8 | perf | PASS | 0.00000 | 0.00030 |
| `verify_t4_fp16_n16k` | T=4,Hq=32,Hkv=8,D=128,N=16384,FP16 | perf | PASS | 0.00000 | 0.00040 |
| `verify_t8_i8_n16k` | T=8,Hq=32,Hkv=8,D=128,N=16384,I8 | perf | PASS | 0.00000 | 0.00280 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_t1_fp16_n16k` | T=1,Hq=32,Hkv=8,D=128,N=16384,FP16 | **453.46** | 78.17% | **148.1** | 32.5% | 20117.68 | 245.87 | 44.36x | 54.2% |
| `decode_t1_fp16_n32k` | T=1,Hq=32,Hkv=4,D=128,N=32768,FP16 | **680.93** | 29.29% | **98.6** | 21.6% | 40154.13 | 388.36 | 58.97x | 57.0% |
| `decode_t1_i8_n32k` | T=1,Hq=32,Hkv=8,D=128,N=32768,I8 | **623.18** | 20.68% | **111.1** | 24.4% | 42711.57 | 402.41 | 68.54x | 64.6% |
| `verify_t4_fp16_n16k` | T=4,Hq=32,Hkv=8,D=128,N=16384,FP16 | **1237.66** | 14.01% | **54.3** | 11.9% | 20225.35 | 766.56 | 16.34x | 61.9% |
| `verify_t8_i8_n16k` | T=8,Hq=32,Hkv=8,D=128,N=16384,I8 | **1920.66** | 0.11% | **18.1** | 4.0% | 21335.07 | 1558.71 | 11.11x | 81.2% |

## Attempt Log

- **Attempt 1**: LLM `123.1s` (`17876` out tok), compile=`True`, correct=`True`

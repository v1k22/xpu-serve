# SYCL-Bench Scorecard: `k08_flash_attention_prefill` (Level 2 — Causal GQA FlashAttention (Prefill, FP16 QKV -> FP32 Out))

- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k08_flash_attention_prefill_anthropic-claude-sonnet-5-5-high_20261211-211401` | **Date**: 2026-12-11T21:15:31 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 197 TFLOPS)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 74.7s | **Tokens**: 4 in / 10270 out | **Cost**: $0.1089

## SOTA-Normalized Score: **81.07 / 100**
*(Anchor Score vs `ref_tuned`: **81.07** | Current 100-pt Ceiling: `2021.59 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **4230.12** | 45789.99 | 2021.59 |
| Geometric Mean Throughput (TFLOPS) | **2.0** (1.0% peak) | 0.2 | 4.1 |
| Speedup vs Naive | **10.82x** | 1.00x | 22.65x |
| Efficiency vs Tuned Ref | **47.8%** | 4.4% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_odd_causal_gqa` | T=19,N=37,Hq=6,Hkv=2,D=64,causal | edge | PASS | 0.00000 | 0.00120 |
| `edge_noncausal_d96` | T=23,N=29,Hq=4,Hkv=4,D=96,full | edge | PASS | 0.00000 | 0.00460 |
| `edge_tiny_mqa_d128` | T=7,N=13,Hq=8,Hkv=1,D=128,causal | edge | PASS | 0.00000 | 0.00060 |
| `prefill_t512_d64` | T=512,N=512,Hq=32,Hkv=8,D=64,causal | perf | PASS | 0.00000 | 0.00050 |
| `prefill_t1024_d128` | T=1024,N=1024,Hq=32,Hkv=8,D=128,causal | perf | PASS | 0.00000 | 0.00140 |
| `prefill_t2048_d128` | T=2048,N=2048,Hq=32,Hkv=8,D=128,causal | perf | PASS | 0.00000 | 0.00070 |
| `chunked_t512_n2048` | T=512,N=2048,Hq=32,Hkv=4,D=128,causal | perf | PASS | 0.00000 | 0.00090 |
| `full_t1024_noncausal` | T=1024,N=1024,Hq=16,Hkv=16,D=128,full | perf | PASS | 0.00000 | 0.00140 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (TFLOPS) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_t512_d64` | T=512,N=512,Hq=32,Hkv=8,D=64,causal | **408.14** | 0.15% | **2.6** | 1.3% | 7661.09 | 359.06 | 18.77x | 88.0% |
| `prefill_t1024_d128` | T=1024,N=1024,Hq=32,Hkv=8,D=128,causal | **4507.58** | 0.14% | **1.9** | 1.0% | 40888.39 | 1983.10 | 9.07x | 44.0% |
| `prefill_t2048_d128` | T=2048,N=2048,Hq=32,Hkv=8,D=128,causal | **17461.89** | 0.04% | **2.0** | 1.0% | 188767.52 | 7193.02 | 10.81x | 41.2% |
| `chunked_t512_n2048` | T=512,N=2048,Hq=32,Hkv=4,D=128,causal | **8498.59** | 0.18% | **1.8** | 0.9% | 71100.09 | 3394.41 | 8.37x | 39.9% |
| `full_t1024_noncausal` | T=1024,N=1024,Hq=16,Hkv=16,D=128,full | **4961.11** | 0.21% | **1.7** | 0.9% | 47881.15 | 1942.12 | 9.65x | 39.1% |

## Attempt Log

- **Attempt 1**: LLM `74.7s` (`10270` out tok), compile=`True`, correct=`True`

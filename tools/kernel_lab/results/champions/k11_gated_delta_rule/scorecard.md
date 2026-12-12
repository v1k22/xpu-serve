# SYCL-Bench Scorecard: `k11_gated_delta_rule` (Level 3 — Gated DeltaNet Recurrent Rule (FP32, Qwen3.5/4 Linear Attention))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k11_gated_delta_rule_anthropic-claude-sonnet-5-5-high_20261211-211618` | **Date**: 2026-12-11T21:17:23 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 52.4s | **Tokens**: 4 in / 7174 out | **Cost**: $0.0786

## SOTA-Normalized Score: **100.00 / 100**  **NEW RECORD (beats ref_tuned!)**
*(Anchor Score vs `ref_tuned`: **102.98** | Current 100-pt Ceiling: `230.22 us` from `anthropic/claude-sonnet-5-5:high (k11_gated_delta_rule_anthropic-claude-sonnet-5-5-high_20261211-211618)`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **230.22** | 820.80 | 240.96 |
| Geometric Mean Throughput (GB/s) | **92.3** (20.2% peak) | 25.9 | 88.2 |
| Speedup vs Naive | **3.57x** | 1.00x | 3.41x |
| Efficiency vs Tuned Ref | **104.7%** | 29.4% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_t1_nonpow2` | T=1,Hk=3,Hv=6,D=48x48 | edge | PASS | 0.00000 | 0.00420 |
| `edge_t5_rect_nonorm` | T=5,Hk=2,Hv=8,D=64x96 | edge | PASS | 0.00000 | 0.00330 |
| `edge_t9_odd_hv` | T=9,Hk=5,Hv=15,D=32x64 | edge | PASS | 0.00000 | 0.00400 |
| `decode_t1_hv256_d128` | T=1,Hk=64,Hv=256,D=128x128 | perf | PASS | 0.00000 | 0.00230 |
| `verify_t4_hv256_d128` | T=4,Hk=64,Hv=256,D=128x128 | perf | PASS | 0.00000 | 0.01700 |
| `verify_t8_hv256_d128` | T=8,Hk=64,Hv=256,D=128x128 | perf | PASS | 0.00000 | 0.00220 |
| `prefill_t64_hv64_d128` | T=64,Hk=16,Hv=64,D=128x128 | perf | PASS | 0.00000 | 0.00250 |
| `prefill_t128_hv64_d64` | T=128,Hk=16,Hv=64,D=64x64 | perf | PASS | 0.00000 | 0.00350 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_t1_hv256_d128` | T=1,Hk=64,Hv=256,D=128x128 | **104.40** | 1.16% | **324.6** | 71.2% | 167.85 | 89.55 | 1.61x | 85.8% |
| `verify_t4_hv256_d128` | T=4,Hk=64,Hv=256,D=128x128 | **187.38** | 0.34% | **186.1** | 40.8% | 350.77 | 179.33 | 1.87x | 95.7% |
| `verify_t8_hv256_d128` | T=8,Hk=64,Hv=256,D=128x128 | **293.79** | 0.35% | **123.2** | 27.0% | 572.42 | 303.44 | 1.95x | 103.3% |
| `prefill_t64_hv64_d128` | T=64,Hk=16,Hv=64,D=128x128 | **520.38** | 0.77% | **26.3** | 5.8% | 3305.00 | 503.28 | 6.35x | 96.7% |
| `prefill_t128_hv64_d64` | T=128,Hk=16,Hv=64,D=64x64 | **216.26** | 2.61% | **34.2** | 7.5% | 3344.84 | 331.23 | 15.47x | 153.2% |

## Attempt Log

- **Attempt 1**: LLM `52.4s` (`7174` out tok), compile=`True`, correct=`True`

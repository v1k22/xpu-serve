# SYCL-Bench Scorecard: `k05_q4_gemv` (Level 2 — Group-wise W4A16 Quantized GEMV (xpu-serve Q4 Layout))

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` (resolved: `anthropic/claude-sonnet-5-5`)
- **Run ID**: `k05_q4_gemv_anthropic-claude-sonnet-5-5-high_20261211-211009` | **Date**: 2026-12-11T21:11:11 | **Track**: `A`
- **Device**: `Intel(R) Arc(TM) Pro B60 Graphics` (Peak: 456 GB/s)
- **Attempts Used**: **1 / 2** *(first-try pass)*
- **Compile**: PASS | **Correctness (8/8 shapes)**: PASS
- **Total LLM Time**: 46.5s | **Tokens**: 4 in / 6262 out | **Cost**: $0.0685

## SOTA-Normalized Score: **92.51 / 100**
*(Anchor Score vs `ref_tuned`: **92.51** | Current 100-pt Ceiling: `127.65 us` from `ref_tuned`)*

| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |
|---|---:|---:|---:|
| Geometric Mean Latency (us) | **151.25** | 781.72 | 127.65 |
| Geometric Mean Throughput (GB/s) | **260.1** (57.0% peak) | 50.3 | 308.1 |
| Speedup vs Naive | **5.17x** | 1.00x | 6.12x |
| Efficiency vs Tuned Ref | **84.4%** | 16.3% | 100.0% |

## Correctness Across All 8 Shapes (3 Hidden Edge + 5 Perf)

| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |
|---|---|---:|:---:|---:|---:|
| `edge_m1_sym_oddn` | M=1,N=137,K=384,g32,sym | edge | PASS | 0.00000 | 0.00000 |
| `edge_m3_aff_g64` | M=3,N=257,K=640,g64,aff | edge | PASS | 0.00000 | 0.00010 |
| `edge_m7_sym_g128` | M=7,N=513,K=1152,g128,sym | edge | PASS | 0.00000 | 0.00060 |
| `decode_m1_mlp_g128` | M=1,N=14336,K=4096,g128,aff | perf | PASS | 0.00000 | 0.00000 |
| `decode_m1_sym_g64` | M=1,N=12288,K=5120,g64,sym | perf | PASS | 0.00000 | 0.00010 |
| `decode_m1_lmhead_g32` | M=1,N=32768,K=4096,g32,aff | perf | PASS | 0.00000 | 0.00020 |
| `verify_m4_mlp_g128` | M=4,N=14336,K=4096,g128,aff | perf | PASS | 0.00000 | 0.00010 |
| `verify_m8_sym_g64` | M=8,N=12288,K=5120,g64,sym | perf | PASS | 0.00000 | 0.00030 |

## Per-Shape Performance Breakdown

| Shape Tag | Dimensions | Cand (us) | Jitter | Cand (GB/s) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `decode_m1_mlp_g128` | M=1,N=14336,K=4096,g128,aff | **74.98** | 3.22% | **417.0** | 91.5% | 346.85 | 80.47 | 4.63x | 107.3% |
| `decode_m1_sym_g64` | M=1,N=12288,K=5120,g64,sym | **80.39** | 0.52% | **416.6** | 91.4% | 336.90 | 79.93 | 4.19x | 99.4% |
| `decode_m1_lmhead_g32` | M=1,N=32768,K=4096,g32,aff | **199.44** | 2.00% | **421.3** | 92.4% | 804.51 | 203.36 | 4.03x | 102.0% |
| `verify_m4_mlp_g128` | M=4,N=14336,K=4096,g128,aff | **169.26** | 0.42% | **186.0** | 40.8% | 1226.14 | 113.77 | 7.24x | 67.2% |
| `verify_m8_sym_g64` | M=8,N=12288,K=5120,g64,sym | **388.99** | 0.47% | **87.3** | 19.2% | 2532.50 | 227.78 | 6.51x | 58.6% |

## Attempt Log

- **Attempt 1**: LLM `46.5s` (`6262` out tok), compile=`True`, correct=`True`

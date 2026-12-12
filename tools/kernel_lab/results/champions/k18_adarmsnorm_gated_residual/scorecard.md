# Track B (Kernel Lab) Optimization Report: `k18_adarmsnorm_gated_residual`

![Optimization Progress](progress.png)


- **Model**: `anthropic/claude-sonnet-5-5:high` | **Campaign ID**: `tb_k18_adarmsnorm_gated_residual_anthropic-claude-sonnet-5-5-high_20261212-065028` | **Date**: 2026-12-12T06:52:58
- **Seed**: `champion` | **XMX Header**: `False` | **Rounds**: 3/3
- **Target `xpu-serve` Counterpart**: `src/models/pi05/pi05_policy.cpp (adaptive_norm + gated residual) & src/backend/sycl/residual/sycl_norm.cpp`
- **Port Candidate**: YES — **PORT CANDIDATE FOR `xpu-serve`**
- **Promoted to `results/champions/k18_adarmsnorm_gated_residual/`**: `False`
- **Total LLM Time**: 114.1s | **Cost**: $0.2152

## Best Valid Result (Round 3)

- **Latency**: **`31.67 us`** | **Throughput**: **`443.0 GB/s`** (97.2% HW peak)
- **vs `ref_tuned`** (`32.96 us`, `425.6 GB/s`): **`104.1%`** (Anchor Score `100.89`)
- **vs Live `xpu-serve`** (`76.14 us`, `184.3 GB/s`): **`240.4%`**

## Optimization Trajectory

| Round | Compile | Correct | gmean (us) | Throughput (GB/s) | % of Ref | Anchor Score | LLM (s) | Notes |
|---:|:---:|:---:|---:|---:|---:|---:|---:|---|
| 1 | PASS | PASS | 34.02 | 412.4 | 96.9% | 99.30 | 37.6 | NEW BEST |
| 2 | PASS | PASS | 37.77 | 371.5 | 87.3% | 96.99 | 40.6 |  |
| 3 | PASS | PASS | 31.67 | 443.0 | 104.1% | 100.89 | 35.9 | NEW BEST |

## Best Candidate Per-Shape Breakdown

| Shape Tag | Dimensions | Best (us) | Jitter | Best (GB/s) | % Peak | Ref (us) | % of Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `pi05_expert_m50_d1024` | rows=50,width=1024 | **3.65** | 1.04% | **200.0** | 43.9% | 5.00 | 137.1% |
| `pi05_batch_m512_d1024` | rows=512,width=1024 | **6.47** | 0.37% | **1136.7** | 249.3% | 5.14 | 79.5% |
| `pi05_batch_m2048_d1024` | rows=2048,width=1024 | **69.03** | 0.61% | **425.5** | 93.3% | 70.81 | 102.6% |
| `dit_m1024_d2048` | rows=1024,width=2048 | **64.44** | 0.62% | **456.0** | 100.0% | 70.86 | 110.0% |
| `dit_m2048_d4096` | rows=2048,width=4096 | **303.73** | 0.51% | **386.8** | 84.8% | 301.60 | 99.3% |

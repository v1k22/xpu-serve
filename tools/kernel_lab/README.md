# `xpu-serve` Kernel Lab (`tools/kernel_lab/`)

Native, live-execution, zero-LLM-judge SYCL 2020 kernel benchmark and iterative kernel optimization engine targeting Intel Xe2 GPUs (Arc Pro B60, Panther Lake, Arrow Lake).

- **Track A (`sycl-bench`)**: Closed-book 1-shot AI model benchmark (`run` / `bench`, `run-suite`) with deterministic SOTA-normalized 0–100 scoring and KernelBench `fast_p` metrics.
- **Track B (`kernel-lab`)**: Multi-round profiling-guided optimization engine (`optimize` / `lab`) that iterates with per-shape latency/throughput feedback, optional Xe2 XMX intrinsics (`common/xmx_intrinsics.hpp`), and direct comparison against live `xpu-serve` production kernels (`ref_xpu_serve.cpp`).

## Prerequisites

- Bare-metal Linux (or a local Docker container with GPU pass-through) with an Intel GPU and Intel oneAPI DPC++ (`icpx` in `PATH`, `/opt/intel/oneapi/setvars.sh`, or `xs-env`).
- Python 3.10+.
- For Track A / Track B LLM runs: `pi` CLI configured with your model provider credentials.

## Quick Start

```bash
# List all kernels, calibration, live xpu-serve adapter, and champion status
python3 tools/kernel_lab/kernel_lab.py list

# Show current fastest candidate per kernel & xpu-serve port candidates
python3 tools/kernel_lab/kernel_lab.py champions

# Calibrate standalone refs + live xpu-serve HEAD locally on GPU 0
python3 tools/kernel_lab/kernel_lab.py calibrate k10 --with-xpu-serve --gpu 0

# Evaluate a standalone candidate .cpp file locally on GPU 0
python3 tools/kernel_lab/kernel_lab.py eval-file k10 path/to/candidate.cpp --gpu 0

# Track A (sycl-bench): closed-book 1-shot eval on one kernel or a suite
python3 tools/kernel_lab/kernel_lab.py bench --model anthropic/claude-sonnet-5-5:high --kernel k10 --gpu 0
python3 tools/kernel_lab/kernel_lab.py run-suite --model anthropic/claude-sonnet-5-5:high --level 2 --gpu 0

# Track B (kernel-lab): multi-round agentic optimization (single or sequential multi-model with cooldown)
#   --seed-from ref|scratch|champion : write/optimize from standalone ref_tuned.cpp / scratch / current champion
#   --seed-from xpu-serve            : seed Round 1 with live xpu-serve production source(s) + per-shape profile
python3 tools/kernel_lab/kernel_lab.py optimize --model anthropic/claude-opus-5-5:medium \
  --kernel k12 --rounds 5 --seed-from ref --xmx-header --gpu 0
python3 tools/kernel_lab/kernel_lab.py optimize --kernel k23 --rounds 5 --cooldown 30 \
  --seed-from xpu-serve --xmx-header --gpu 0 \
  --models "github-copilot/gemini-4-neon:high,github-copilot/claude-sonnet-5.5:high"
#   --levels L                       : evolutionary multi-level tree (each level branches all --models from previous level's winner)
#   --harness pi|agy                 : default LLM CLI harness (or mix harnesses inline via `agy/<model>`, `pi/<model>`)
#   start (via xpu-serve kernel-lab) : runs optimization with the live Tree Explorer Web UI enabled by default (127.0.0.1:8090; pass --headless to disable)
xpu-serve kernel-lab start --host 0.0.0.0 --port 8090 \
  --kernel k23_xmx_gemv_verify \
  --models "anthropic/claude-opus-5-5:high,anthropic/claude-sonnet-5-5:high,openai/gpt-6.3-astra:high,agy/gemini-4-neon-high" \
  --rounds 3 --levels 5 --cooldown 30 --seed-from xpu-serve --xmx-header --gpu 0

# Standalone live/historical Tree Explorer Web UI (read-only viewer)
xpu-serve kernel-lab ui --host 127.0.0.1 --port 8090
python3 tools/kernel_lab/kernel_lab.py harnesses

# Deterministically regenerate Track A leaderboard from results/runs_summary.json
python3 tools/kernel_lab/kernel_lab.py leaderboard

# Scaffold a new kernel benchmark in 1 command
python3 tools/kernel_lab/kernel_lab.py scaffold k22_my_op \
  --name "My Op (FP16)" --level 2 --category gemm --bottleneck memory_bw \
  --metric gbs --entry launch_my_op --xpu-serve-ref "src/backend/sycl/gemm/sycl_my_op.cpp" --with-live-adapter
```

By default, compilation artifacts and SHA-cached `.o` files live under `/tmp/xpu_serve_kernel_lab` (override via `KERNEL_LAB_CACHE_DIR`), and GPU execution is serialized per card via `/tmp/kernel_lab_gpu<N>.lock`. Use `--device <profile>` to select a hardware profile from `devices.json` (`arc-pro-b60`, `arc-b390`).

## Git Hygiene
- **Committed**: `results/runs_summary.json`, `results/track_b_summary.json`, `results/leaderboard.{md,json}`, and `results/champions/<kid>/` (ONLY the single fastest valid candidate per kernel).
- **Gitignored**: `results/runs/` and `results/track_b/` (full per-attempt raw transcripts and thinking traces).

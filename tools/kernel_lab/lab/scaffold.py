"""One-command kernel benchmark scaffolder for converting complex xpu-serve kernels into Kernel Lab tasks."""
from __future__ import annotations

import json
import re
import sys

from .config import KERNELS_DIR


def scaffold_kernel(
    kid: str,
    name: str,
    level: int,
    category: str,
    bottleneck: str,
    metric_kind: str,
    entry_symbol: str,
    xpu_serve_ref: str,
    with_live_adapter: bool = False,
):
    if not re.match(r"^k\d+_[a-z0-9_]+$", kid):
        sys.exit(f"Kernel ID must match `kNN_snake_case` (got `{kid}`).")
    kdir = KERNELS_DIR / kid
    if kdir.exists():
        sys.exit(f"Kernel directory already exists: {kdir}")
    kdir.mkdir(parents=True)

    metric_map = {
        "gbs": ("GB/s", "peak_gbs"),
        "tflops": ("TFLOPS", "peak_fp16_tflops"),
        "tops": ("TOPS", "peak_int8_tops"),
    }
    if metric_kind not in metric_map:
        sys.exit(f"Unknown metric_kind `{metric_kind}`; choose from {list(metric_map)}")
    metric_unit, peak_field = metric_map[metric_kind]

    spec = {
        "id": kid,
        "name": name,
        "level": level,
        "category": category,
        "bottleneck": bottleneck,
        "entry_symbol": entry_symbol,
        "metric_kind": metric_kind,
        "metric_unit": metric_unit,
        "peak_field": peak_field,
        "xpu_serve_ref": xpu_serve_ref,
        "compile_flags": [],
        "notes": f"Level {level} {name} benchmark mirroring {xpu_serve_ref}.",
    }
    (kdir / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")

    (kdir / "kernel_api.hpp").write_text(
        f"""#pragma once
#include <sycl/sycl.hpp>

// {name}
// Mirrors xpu-serve: {xpu_serve_ref}
// TODO: Fill in exact production tensor dtypes, layouts, and runtime shape parameters.
void {entry_symbol}(
    sycl::queue& q,
    const float* x,
    float* y,
    int rows,
    int cols);
"""
    )

    (kdir / "prompt.md").write_text(
        f"""# Task: High-Performance SYCL Kernel — {name}

Write a fast, general-purpose **SYCL 2020** GPU kernel implementing **{name}** targeting an **Intel Arc Pro B60** discrete GPU.

## Target Hardware & Toolchain
- **GPU**: Intel Arc Pro B60 (Xe2-HPG / Battlemage: 20 Xe2 cores, ~456 GB/s GDDR6, 18 MB L2, 128 KB SLM/Xe-core, native sub-group sizes 16 and 32)
- **Toolchain**: Intel oneAPI DPC++ (`icpx -fsycl -O2 -std=c++20`) on Level Zero backend.

## Exact Function Signature
```cpp
#include "kernel_api.hpp"

void {entry_symbol}(
    sycl::queue& q,
    const float* x,
    float* y,
    int rows,
    int cols);
```

## Mathematical Specification
TODO: Specify exact mathematical semantics, memory layouts, accumulation precision, and edge-case rules.

## Dynamic Shapes & Generalization Requirements
- Compiled **once** and executed across multiple unseen runtime shapes (including hidden odd / unaligned / non-power-of-2 shapes).
- Do **not** hardcode static shapes or assume dimensions are multiples of 8, 16, or 32.

## Constraints
- Standard SYCL 2020 and C++20 headers only (no oneMKL, no oneDNN, no external libraries, no `main()`, no host CPU fallback).
- Place your complete, self-contained C++ implementation inside a single `<code>...</code>` block.
"""
    )

    (kdir / "harness.cpp").write_text(
        f"""#include "bench_common.hpp"
#include "kernel_api.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {{

struct Shape {{
    int rows;
    int cols;
    int iters;
    bool timed;
    const char* tag;
}};

// TODO: Populate 2-3 hidden odd/unaligned edge shapes + 4-5 diverse perf shapes (> 18 MB L2 or use L2Flusher).
constexpr Shape kShapes[] = {{
    {{13,   257,  0,  false, "edge_odd_small"}},
    {{37,   1537, 0,  false, "edge_odd_med"}},
    {{2048, 2560, 60, true,  "perf_r2048_c2560"}},
    {{2048, 4096, 50, true,  "perf_r2048_c4096"}},
}};

}}  // namespace

int main() {{
    try {{
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{{}});
        std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
        sycl_bench::warmup_gpu_clocks(q);

        bool all_correct = true;
        std::vector<sycl_bench::ShapeReport> reports;
        uint32_t seed = 20261212u;

        for (const auto& sh : kShapes) {{
            const size_t n = static_cast<size_t>(sh.rows) * sh.cols;
            std::mt19937 rng(seed++);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            std::vector<float> hx(n), hy(n);
            std::vector<double> ref(n);
            for (size_t i = 0; i < n; ++i) {{
                hx[i] = dist(rng);
                ref[i] = static_cast<double>(hx[i]);  // TODO: replace with exact FP64 CPU reference
            }}

            float* dx = sycl::malloc_device<float>(n, q);
            float* dy = sycl::malloc_device<float>(n, q);
            q.memcpy(dx, hx.data(), n * sizeof(float));
            q.memset(dy, 0, n * sizeof(float));
            q.wait();

            {entry_symbol}(q, dx, dy, sh.rows, sh.cols);
            q.wait();

            q.memcpy(hy.data(), dy, n * sizeof(float)).wait();
            auto vr = sycl_bench::verify_f32(hy.data(), ref.data(), n, 1e-3, 1e-3);
            if (!vr.ok) all_correct = false;

            double median_us = 0.0, jitter_pct = 0.0, throughput = 0.0;
            if (vr.ok && sh.timed) {{
                auto tr = sycl_bench::time_kernel(q, sh.iters, [&]() {{
                    {entry_symbol}(q, dx, dy, sh.rows, sh.cols);
                }});
                median_us = tr.median_us;
                jitter_pct = tr.jitter_pct;
                double bytes = 2.0 * static_cast<double>(n) * sizeof(float);  // TODO: exact bytes or FLOPs
                throughput = (bytes / (median_us * 1e-6)) / 1e9;
            }}

            sycl::free(dx, q);
            sycl::free(dy, q);

            sycl_bench::ShapeReport sr;
            sr.tag = sh.tag;
            sr.desc = std::to_string(sh.rows) + " x " + std::to_string(sh.cols);
            sr.timed = sh.timed;
            sr.ok = vr.ok;
            sr.max_abs = vr.max_abs;
            sr.max_rel = vr.max_rel;
            sr.bad_count = vr.bad_count;
            sr.fail_msg = vr.fail_msg;
            sr.us = median_us;
            sr.jitter_pct = jitter_pct;
            sr.throughput = throughput;
            reports.push_back(sr);
        }}

        sycl_bench::emit_bench_json(dev_name, "{metric_unit}", all_correct, reports);
        return all_correct ? 0 : 2;
    }} catch (const std::exception& e) {{
        sycl_bench::emit_error_json(e.what());
        return 3;
    }}
}}
"""
    )

    naive_code = f"""#include "kernel_api.hpp"

// Simple baseline SYCL implementation (20-pt anchor).
void {entry_symbol}(
    sycl::queue& q,
    const float* x,
    float* y,
    int rows,
    int cols) {{
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {{
        y[i] = x[i];  // TODO: implement naive reference
    }});
}}
"""
    (kdir / "ref_naive.cpp").write_text(naive_code)
    (kdir / "ref_tuned.cpp").write_text(naive_code.replace("Simple baseline", "Hand-tuned Xe2 reference"))

    if with_live_adapter:
        (kdir / "ref_xpu_serve.cpp").write_text(
            f"""#include "kernel_api.hpp"
#include "backend/sycl/sycl_kernels.h"

// Thin live adapter calling xpu-serve's production SYCL kernel directly (linked via XS_BUILD_KERNEL_LAB=ON).
void {entry_symbol}(
    sycl::queue& q,
    const float* x,
    float* y,
    int rows,
    int cols) {{
    // TODO: forward to xs::sycl_be::... ({xpu_serve_ref})
    (void)q; (void)x; (void)y; (void)rows; (void)cols;
}}
"""
        )

    print(f"Scaffolded new kernel benchmark at {kdir}:")
    for f in sorted(kdir.iterdir()):
        print(f"  - {f.name}")
    print(f"\nNext steps:\n  1. Fill in kernel_api.hpp, prompt.md, harness.cpp, ref_naive.cpp, ref_tuned.cpp\n  2. Run: python3 tools/kernel_lab/kernel_lab.py calibrate {kid}")

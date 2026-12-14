#!/usr/bin/env python3
"""xpu-serve Kernel Lab CLI (native local SYCL 2020 execution):
  - Track A (`sycl-bench`): closed-book 1-shot AI model benchmark & SOTA leaderboard (`run` / `bench`, `run-suite`)
  - Track B (`kernel-lab`): iterative profiling-guided kernel optimizer for xpu-serve (`optimize` / `lab`)
  - Lifecycle tools: `list`, `calibrate [--with-xpu-serve]`, `eval-file`, `leaderboard`/`rescore`, `champions`, `scaffold`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lab.config import (
    DEFAULT_DEVICE,
    KERNELS_DIR,
    discover_kernels,
    load_device_profile,
    load_kernel_spec,
    resolve_gpu,
    resolve_kernel_id,
)
from lab.executor import build_harness, eval_cpp_local
from lab.harnesses import DEFAULT_HARNESS, describe_harnesses, list_harnesses
from lab.plotting import refresh_all_champion_plots
from lab.reporting import build_leaderboard, print_champions_table
from lab.scaffold import scaffold_kernel
from lab.scoring import compute_score, load_champion, scan_sota_ceilings
from lab.tracks import (
    calibrate_one,
    run_track_a_kernel,
    run_track_a_suite,
    run_track_b_multi,
    run_track_b_optimize,
    run_track_b_tree,
)
from lab.ui_server import DEFAULT_UI_HOST, DEFAULT_UI_PORT, start_ui_server


def _parse_models(model_arg: str | None, models_arg: str | None) -> list[str]:
    """Parse --model / --models (comma-separated, preserving order and duplicates)."""
    raw_items: list[str] = []
    for src in (model_arg, models_arg):
        if not src:
            continue
        for part in src.split(","):
            s = part.strip()
            if s:
                raw_items.append(s)
    if not raw_items:
        sys.exit("Specify --model <m> or --models m1,m2,...")
    return raw_items


def cmd_list(args):
    specs = discover_kernels(level=args.level)
    if not specs:
        print("No kernels found in kernels/.")
        return
    print(f"{'Kernel ID':30s} {'Lvl':>3s} {'Metric':>7s} {'Cal':>4s} {'LiveXS':>6s} {'Champ':>6s}  {'Name'}")
    print("-" * 112)
    for s in specs:
        kid = s["id"]
        cal = "yes" if (KERNELS_DIR / kid / "anchors.json").exists() else "no"
        lxs = "yes" if s.get("has_xpu_serve_adapter") else "no"
        ch = "yes" if load_champion(kid) else "no"
        print(f"{kid:30s} {s['level']:3d} {s['metric_unit']:>7s} {cal:>4s} {lxs:>6s} {ch:>6s}  {s['name']}")


def cmd_calibrate(args):
    if args.all:
        for s in discover_kernels():
            calibrate_one(
                s["id"], args.device, args.gpu,
                with_xpu_serve=args.with_xpu_serve, xpu_serve_only=args.xpu_serve_only,
            )
    elif args.kernel:
        calibrate_one(
            args.kernel, args.device, args.gpu,
            with_xpu_serve=args.with_xpu_serve, xpu_serve_only=args.xpu_serve_only,
        )
    else:
        sys.exit("Specify a kernel ID or --all.")


def cmd_eval_file(args):
    kid = resolve_kernel_id(args.kernel)
    kdir = KERNELS_DIR / kid
    spec = load_kernel_spec(kid)
    dev = load_device_profile(args.device)
    selector, lock_file = resolve_gpu(dev, args.gpu)
    anchors = json.loads((kdir / "anchors.json").read_text())
    ceilings = scan_sota_ceilings()
    sota_us = ceilings.get(kid, {}).get("best_us")

    build_harness(selector, kdir, spec)
    ev = eval_cpp_local(
        selector, lock_file, kdir, spec,
        Path(args.cpp_path), f"eval_{kid}_{int(time.time())}",
        allow_xmx_header=args.xmx_header,
    )
    sc = compute_score(ev, anchors, spec, dev, sota_us=sota_us)
    print(json.dumps({"kernel": kid, "eval": ev, "scoring": sc}, indent=2))


def main():
    p = argparse.ArgumentParser(description="xpu-serve Kernel Lab (Track A sycl-bench + Track B kernel optimizer)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="List available kernels, calibration, live xpu-serve adapter, and champion status")
    pl.add_argument("--level", default="all", help="Filter by level (1, 2, 3, or all)")

    pc = sub.add_parser("calibrate", help="Calibrate naive, tuned, and optional live xpu-serve anchors on local GPU")
    pc.add_argument("kernel", nargs="?", default=None, help="Kernel ID (e.g. k01 or k01_rmsnorm_residual)")
    pc.add_argument("--all", action="store_true", help="Calibrate all kernels")
    pc.add_argument("--with-xpu-serve", action="store_true", help="Also build & benchmark live xpu-serve ref_xpu_serve.cpp")
    pc.add_argument("--xpu-serve-only", action="store_true", help="Update only live xpu-serve baseline in existing anchors.json")
    pc.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json (default: arc-pro-b60)")
    pc.add_argument("--gpu", type=int, default=0, help="GPU index for ONEAPI_DEVICE_SELECTOR=level_zero:<gpu>")

    pe = sub.add_parser("eval-file", help="Compile, verify, benchmark, and score a local .cpp file on local GPU")
    pe.add_argument("kernel")
    pe.add_argument("cpp_path")
    pe.add_argument("--xmx-header", action="store_true", help="Allow #include \"xmx_intrinsics.hpp\"")
    pe.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json")
    pe.add_argument("--gpu", type=int, default=0)

    for alias in ("run", "bench"):
        pr = sub.add_parser(alias, help="Track A (sycl-bench): closed-book 1-shot LLM evaluation on one kernel")
        pr.add_argument("--model", default=None, help="Single model (or comma-separated list)")
        pr.add_argument("--models", default=None, help="Comma-separated list of models to run sequentially (duplicates allowed)")
        pr.add_argument("--kernel", required=True)
        pr.add_argument("--retries", type=int, default=1)
        pr.add_argument("--cooldown", type=int, default=0, help="Cooldown seconds between consecutive models")
        pr.add_argument("--timeout", type=int, default=900)
        pr.add_argument("--label", default=None)
        pr.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json")
        pr.add_argument("--gpu", type=int, default=0)
        pr.add_argument("--harness", choices=list_harnesses(), default=DEFAULT_HARNESS,
                        help=f"Default LLM CLI harness (default: {DEFAULT_HARNESS}). Per-model prefixes like `agy/<model>` override this.")

    ps = sub.add_parser("run-suite", help="Track A (sycl-bench): evaluate across multiple kernels with fast_p summary")
    ps.add_argument("--model", default=None, help="Single model (or comma-separated list)")
    ps.add_argument("--models", default=None, help="Comma-separated list of models to run sequentially")
    ps.add_argument("--level", default="all")
    ps.add_argument("--kernels", default=None, help="Comma-separated kernel IDs (e.g. k01,k02,k10)")
    ps.add_argument("--retries", type=int, default=1)
    ps.add_argument("--cooldown", type=int, default=0, help="Cooldown seconds between consecutive models")
    ps.add_argument("--timeout", type=int, default=900)
    ps.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json")
    ps.add_argument("--gpu", type=int, default=0)
    ps.add_argument("--harness", choices=list_harnesses(), default=DEFAULT_HARNESS,
                    help=f"Default LLM CLI harness (default: {DEFAULT_HARNESS}). Per-model prefixes like `agy/<model>` override this.")

    for alias in ("start", "optimize", "lab"):
        po = sub.add_parser(
            alias,
            help="Track B (kernel-lab): iterative / tree kernel optimizer"
                 + (" with live Web UI enabled by default" if alias == "start" else ""),
        )
        po.add_argument("--host", default=DEFAULT_UI_HOST,
                        help=f"Web UI bind address (default: {DEFAULT_UI_HOST}; use 0.0.0.0 for LAN access)")
        po.add_argument("--port", type=int, default=DEFAULT_UI_PORT,
                        help=f"Web UI port (default: {DEFAULT_UI_PORT})")
        po.add_argument("--headless", "--no-ui", dest="headless", action="store_true",
                        help="Disable the live Web UI server (CLI-only mode)")
        po.add_argument("--ui", action="store_true",
                        help="Enable the live Web UI server (already ON by default for `start`)")
        po.add_argument("--model", default=None, help="Single model (or comma-separated list)")
        po.add_argument("--models", default=None, help="Comma-separated list of models to run sequentially (duplicates allowed)")
        po.add_argument("--kernel", required=True)
        po.add_argument("--rounds", type=int, default=4, help="Number of profiling-guided optimization rounds per model")
        po.add_argument("--levels", type=int, default=1,
                        help="Evolutionary tree levels: at each level all --models run --rounds from the previous level's best kernel (default: 1)")
        po.add_argument("--stop-if-stalled", action="store_true",
                        help="With --levels > 1: stop tree search early if an entire level fails to beat the current best")
        po.add_argument("--cooldown", type=int, default=30, help="Cooldown seconds between rounds and between models (default: 30)")
        po.add_argument("--seed-from", choices=["scratch", "ref", "champion", "xpu-serve"], default="champion",
                        help="Round 1 seed mode: scratch (from spec only), ref (Part A: ref_tuned.cpp), "
                             "champion (current best or ref_tuned.cpp), xpu-serve (Part B: live xpu-serve source + per-shape profile)")
        po.add_argument("--xmx-header", action="store_true",
                        help="Provide common/xmx_intrinsics.hpp (Xe2 DPAS & 2D block loads)")
        po.add_argument("--no-promote", action="store_true",
                        help="Do not auto-promote a faster valid kernel into results/champions/<kid>/")
        po.add_argument("--timeout", type=int, default=900)
        po.add_argument("--label", default=None)
        po.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json")
        po.add_argument("--gpu", type=int, default=0)
        po.add_argument("--harness", choices=list_harnesses(), default=DEFAULT_HARNESS,
                        help=f"Default LLM CLI harness (default: {DEFAULT_HARNESS}). Per-model prefixes like `agy/<model>` override this.")

    pui = sub.add_parser("ui", help="Launch standalone Kernel Lab Tree Explorer Web UI (live + historical runs)")
    pui.add_argument("--host", default=DEFAULT_UI_HOST, help=f"Bind address (default: {DEFAULT_UI_HOST})")
    pui.add_argument("--port", type=int, default=DEFAULT_UI_PORT, help=f"Port (default: {DEFAULT_UI_PORT})")
    pui.add_argument("--run", default=None, help="Optional default run/tree ID to highlight")

    sub.add_parser("harnesses", help="List available pluggable LLM CLI harnesses")

    for alias in ("leaderboard", "rescore"):
        pb = sub.add_parser(alias, help="Deterministically recompute Track A SOTA-normalized leaderboard")
        pb.add_argument("--device", default=DEFAULT_DEVICE, help="Hardware profile key in devices.json")
        pb.add_argument("--write-scorecards", action="store_true")

    pch = sub.add_parser("champions", help="Show current fastest candidate per kernel and xpu-serve port candidates")
    pch.add_argument("--refresh-plots", action="store_true",
                     help="Generate/refresh progress.png and embed at top of scorecard.md for every champion")

    psc = sub.add_parser("scaffold", help="Scaffold a new kernel benchmark under kernels/kNN_<name>/")
    psc.add_argument("kernel_id", help="New kernel ID, e.g. k15_paged_kv_quant")
    psc.add_argument("--name", required=True, help="Human-readable kernel name")
    psc.add_argument("--level", type=int, choices=[1, 2, 3], default=2)
    psc.add_argument("--category", default="general")
    psc.add_argument("--bottleneck", default="memory_bw")
    psc.add_argument("--metric", choices=["gbs", "tflops", "tops"], default="gbs")
    psc.add_argument("--entry", required=True, help="C++ entry function symbol, e.g. launch_my_kernel")
    psc.add_argument("--xpu-serve-ref", required=True, help="Path to counterpart in src/backend/sycl/...")
    psc.add_argument("--with-live-adapter", action="store_true", help="Also generate ref_xpu_serve.cpp template")

    args = p.parse_args()
    if args.cmd == "list":
        cmd_list(args)
    elif args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "eval-file":
        cmd_eval_file(args)
    elif args.cmd == "harnesses":
        print(f"{'Harness':12s} {'Default':8s}  {'Description'}")
        print("-" * 96)
        for name, desc in describe_harnesses():
            d = "yes" if name == DEFAULT_HARNESS else ""
            print(f"{name:12s} {d:8s}  {desc}")
    elif args.cmd in ("run", "bench"):
        models = _parse_models(args.model, args.models)
        for idx, m in enumerate(models, 1):
            lbl = f"{args.label}_m{idx}" if (args.label and len(models) > 1) else args.label
            run_track_a_kernel(
                model=m, kid=args.kernel, retries=args.retries, timeout=args.timeout,
                device=args.device, label=lbl, gpu_id=args.gpu, harness=args.harness,
            )
            if idx < len(models) and args.cooldown > 0:
                print(f"[Cooldown] Waiting {args.cooldown}s before next model (m{idx + 1}/{len(models)})...", flush=True)
                time.sleep(args.cooldown)
    elif args.cmd == "run-suite":
        models = _parse_models(args.model, args.models)
        for idx, m in enumerate(models, 1):
            args.model = m
            run_track_a_suite(args)
            if idx < len(models) and args.cooldown > 0:
                print(f"[Cooldown] Waiting {args.cooldown}s before next model (m{idx + 1}/{len(models)})...", flush=True)
                time.sleep(args.cooldown)
    elif args.cmd == "ui":
        start_ui_server(host=args.host, port=args.port, active_run_id=args.run, blocking=True)
    elif args.cmd in ("start", "optimize", "lab"):
        if args.levels < 1:
            sys.exit("--levels must be >= 1")
        models = _parse_models(args.model, args.models)
        want_ui = (args.cmd == "start" and not args.headless) or (args.ui and not args.headless)
        ui_srv = None
        if want_ui:
            ui_srv = start_ui_server(host=args.host, port=args.port, active_run_id=args.label, blocking=False)
        try:
            if args.levels > 1:
                run_track_b_tree(
                    models=models, kid=args.kernel, rounds=args.rounds, levels=args.levels,
                    seed_from=args.seed_from, xmx_header=args.xmx_header, promote=not args.no_promote,
                    timeout=args.timeout, device=args.device, label=args.label, gpu_id=args.gpu,
                    cooldown=args.cooldown, stop_if_stalled=args.stop_if_stalled, harness=args.harness,
                )
            elif len(models) == 1:
                run_track_b_optimize(
                    model=models[0], kid=args.kernel, rounds=args.rounds, seed_from=args.seed_from,
                    xmx_header=args.xmx_header, promote=not args.no_promote, timeout=args.timeout,
                    device=args.device, label=args.label, gpu_id=args.gpu, cooldown=args.cooldown,
                    harness=args.harness,
                )
            else:
                run_track_b_multi(
                    models=models, kid=args.kernel, rounds=args.rounds, seed_from=args.seed_from,
                    xmx_header=args.xmx_header, promote=not args.no_promote, timeout=args.timeout,
                    device=args.device, label=args.label, gpu_id=args.gpu, cooldown=args.cooldown,
                    harness=args.harness,
                )
        finally:
            if ui_srv is not None:
                ui_srv.shutdown()
                ui_srv.server_close()
    elif args.cmd in ("leaderboard", "rescore"):
        build_leaderboard(device=args.device, write_scorecards=args.write_scorecards)
    elif args.cmd == "champions":
        if args.refresh_plots:
            n_plotted = refresh_all_champion_plots()
            print(f"Refreshed progress charts for {n_plotted} champion(s).\n")
        print_champions_table()
    elif args.cmd == "scaffold":
        scaffold_kernel(
            kid=args.kernel_id, name=args.name, level=args.level, category=args.category,
            bottleneck=args.bottleneck, metric_kind=args.metric, entry_symbol=args.entry,
            xpu_serve_ref=args.xpu_serve_ref, with_live_adapter=args.with_live_adapter,
        )


if __name__ == "__main__":
    main()

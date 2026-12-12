"""Paths, hardware device profiles, and kernel specification discovery."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = LAB_ROOT.parent.parent  # xpu-serve repository root
COMMON_DIR = LAB_ROOT / "common"
KERNELS_DIR = LAB_ROOT / "kernels"
RESULTS_DIR = LAB_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"            # gitignored full Track A transcripts
TRACK_B_DIR = RESULTS_DIR / "track_b"      # gitignored full Track B round transcripts
CHAMPIONS_DIR = RESULTS_DIR / "champions"  # committed: best valid candidate per kernel
RUNS_SUMMARY_FILE = RESULTS_DIR / "runs_summary.json"
TRACK_B_SUMMARY_FILE = RESULTS_DIR / "track_b_summary.json"
DEVICES_FILE = LAB_ROOT / "devices.json"
DEFAULT_DEVICE = "arc-pro-b60"

_LEGACY_DEVICE_ALIASES = {
    "b60-dgpu": "arc-pro-b60",
    "b60": "arc-pro-b60",
    "b390": "arc-b390",
}


def load_device_profile(device: str) -> dict:
    key = _LEGACY_DEVICE_ALIASES.get(device, device)
    if DEVICES_FILE.exists():
        data = json.loads(DEVICES_FILE.read_text())
        if key in data:
            return data[key]
    return {
        "name": device,
        "arch": "Intel Xe",
        "device_selector": "level_zero:0",
        "peak_gbs": 456.0,
        "peak_fp16_tflops": 197.0,
        "peak_int8_tops": 394.0,
    }


def resolve_gpu(dev: dict, gpu_id: int | None) -> tuple[str, str]:
    base_sel = dev.get("device_selector", "level_zero:0")
    if gpu_id is None:
        m = re.search(r":(\d+)$", base_sel)
        gid = int(m.group(1)) if m else 0
        return base_sel, f"/tmp/kernel_lab_gpu{gid}.lock"
    backend = base_sel.split(":", 1)[0] if ":" in base_sel else "level_zero"
    return f"{backend}:{gpu_id}", f"/tmp/kernel_lab_gpu{gpu_id}.lock"


def load_kernel_spec(kid: str) -> dict:
    kdir = KERNELS_DIR / kid
    spec_path = kdir / "spec.json"
    if not spec_path.exists():
        sys.exit(f"Unknown kernel `{kid}`: missing {spec_path}")
    spec = json.loads(spec_path.read_text())
    spec.setdefault("id", kid)
    spec.setdefault("level", 1)
    spec.setdefault("category", "general")
    spec.setdefault("bottleneck", "memory_bw")
    spec.setdefault("metric_kind", "gbs")
    spec.setdefault("metric_unit", "GB/s")
    spec.setdefault("peak_field", "peak_gbs")
    spec.setdefault("compile_flags", [])
    spec["has_xpu_serve_adapter"] = (kdir / "ref_xpu_serve.cpp").exists()
    return spec


def discover_kernels(level=None, kernel_ids: list[str] | None = None) -> list[dict]:
    specs: list[dict] = []
    if not KERNELS_DIR.exists():
        return specs
    for p in sorted(KERNELS_DIR.iterdir()):
        if p.is_dir() and (p / "spec.json").exists():
            specs.append(load_kernel_spec(p.name))
    if kernel_ids:
        wanted = set(kernel_ids)
        specs = [s for s in specs if s["id"] in wanted or s["id"].split("_", 1)[0] in wanted]
    if level is not None and str(level).lower() != "all":
        lvl = int(level)
        specs = [s for s in specs if int(s["level"]) == lvl]
    return specs


def resolve_kernel_id(name: str) -> str:
    if (KERNELS_DIR / name / "spec.json").exists():
        return name
    matches = [
        p.name
        for p in sorted(KERNELS_DIR.iterdir())
        if p.is_dir() and (p / "spec.json").exists() and p.name.startswith(name + "_")
    ]
    if len(matches) == 1:
        return matches[0]
    sys.exit(f"Could not resolve kernel `{name}` (matches={matches})")

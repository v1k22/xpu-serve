"""Zero-dependency Live Web UI server for Kernel Lab tree & campaign exploration.

Serves a real-time dark-mode Tree Explorer (interactive Level -> Branch -> Round graph,
latency progress chart, per-shape profiling breakdown, token/cost telemetry, and C++ code
inspector) using Python's stdlib `http.server`.

Supports:
  - Active live runs writing atomic `live_state.json` (started via `kernel-lab start`)
  - Already-running trees auto-assembled from `results/track_b/<prefix>_L*_b*/`
  - Completed trees (`tree.json`) and single/multi Track B campaigns (`campaign.json`)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .config import CHAMPIONS_DIR, KERNELS_DIR, TRACK_B_DIR, load_kernel_spec
from .scoring import get_anchor_gmeans, get_live_xpu_serve_gmean

DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 8090

_TREE_BRANCH_RE = re.compile(r"^(.*)_L(\d+)_b(\d+)$")
_ROUND_FILE_RE = re.compile(r"^round_(\d+)_(?:candidate\.cpp|response\.md)$")


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def write_live_state(path: Path, state: dict) -> None:
    """Atomically write live UI state JSON so concurrent HTTP readers never see partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(tmp, path)


def _load_kernel_anchors(kid: str) -> dict:
    if not kid:
        return {}
    ap = KERNELS_DIR / kid / "anchors.json"
    if not ap.exists():
        return {}
    try:
        anc = json.loads(ap.read_text())
    except Exception:
        return {}
    naive_us, tuned_us, naive_tp, tuned_tp = get_anchor_gmeans(anc)
    xs_us, xs_tp = get_live_xpu_serve_gmean(anc)
    xs_shapes = {}
    for s in (anc.get("xpu_serve") or {}).get("shapes", []):
        if s.get("timed") and s.get("us", 0) > 0:
            xs_shapes[s["tag"]] = {"us": round(float(s["us"]), 2), "throughput": round(float(s.get("throughput", 0) or 0), 1)}
    unit = anc.get("metric_unit", "GB/s")
    try:
        spec = load_kernel_spec(kid)
        unit = spec.get("metric_unit", unit)
    except Exception:
        pass
    return {
        "kernel": kid,
        "metric_unit": unit,
        "naive_us": round(naive_us, 2),
        "tuned_us": round(tuned_us, 2),
        "tuned_tp": round(tuned_tp, 1),
        "xpu_serve_us": round(xs_us, 2),
        "xpu_serve_tp": round(xs_tp, 1),
        "xpu_serve_shapes": xs_shapes,
    }


def _rel_track_b(path: Path) -> str:
    try:
        return str(path.relative_to(TRACK_B_DIR))
    except ValueError:
        return ""


def _campaign_rounds_to_ui(rdir: Path, camp: dict) -> list[dict]:
    out = []
    for r in camp.get("rounds", []):
        rnd = int(r.get("round", len(out) + 1))
        sc = r.get("scoring") or {}
        u = r.get("usage") or {}
        cpp = rdir / f"round_{rnd}_candidate.cpp"
        ok = bool(r.get("all_correct")) and float(sc.get("gmean_us", 0) or 0) > 0
        out.append({
            "round": rnd,
            "status": "pass" if ok else "fail",
            "stage": r.get("stage", "done" if ok else "fail"),
            "compile_ok": bool(r.get("compile_ok")),
            "all_correct": ok,
            "gmean_us": round(float(sc.get("gmean_us", 0.0) or 0.0), 3) if ok else 0.0,
            "throughput": round(float(sc.get("gmean_throughput", 0.0) or 0.0), 2) if ok else 0.0,
            "pct_hw_peak": round(float(sc.get("pct_hw_peak", 0.0) or 0.0), 1) if ok else 0.0,
            "per_shape": sc.get("per_shape", []) if ok else [],
            "llm_seconds": round(float(r.get("llm_seconds", 0.0) or 0.0), 1),
            "tokens": {
                "input": int(u.get("input", 0) or 0),
                "output": int(u.get("output", 0) or 0),
                "reasoning": int(u.get("reasoning", 0) or 0),
                "cacheRead": int(u.get("cacheRead", 0) or 0),
                "total": int(u.get("totalTokens", 0) or 0),
            },
            "cost": round(float(u.get("cost", 0.0) or 0.0), 4),
            "error_short": r.get("error_short", ""),
            "is_new_best": bool(r.get("is_new_best")),
            "cpp_path": _rel_track_b(cpp) if cpp.exists() else "",
        })
    return out


def _infer_active_branch(bdir: Path, max_rounds: int = 3) -> dict:
    """Build live branch view for an in-progress branch directory before `campaign.json` exists."""
    live_p = bdir / "live_state.json"
    if live_p.exists():
        try:
            st = json.loads(live_p.read_text())
            if st.get("rounds"):
                return st
        except Exception:
            pass

    seen_rounds: set[int] = set()
    latest_mtime = bdir.stat().st_mtime
    for child in bdir.iterdir():
        m = _ROUND_FILE_RE.match(child.name)
        if m:
            seen_rounds.add(int(m.group(1)))
            latest_mtime = max(latest_mtime, child.stat().st_mtime)
    max_seen = max(seen_rounds) if seen_rounds else 0
    rounds = []
    # Any round file already written is complete or compiling; next round is actively querying
    n_slots = max(max_rounds, max_seen + 1 if max_seen < max_rounds else max_seen)
    for rnd in range(1, n_slots + 1):
        cpp = bdir / f"round_{rnd}_candidate.cpp"
        resp = bdir / f"round_{rnd}_response.md"
        if resp.exists() or cpp.exists():
            # Distinguish last written round (could be compiling/cooldown) vs finished earlier round
            is_last = rnd == max_seen and (time.time() - latest_mtime) < 1200
            rounds.append({
                "round": rnd,
                "status": "evaluating" if (is_last and not (bdir / f"round_{rnd+1}_response.md").exists() and rnd == max_seen and (time.time() - cpp.stat().st_mtime < 120 if cpp.exists() else False)) else "completed_in_branch",
                "stage": "in_progress",
                "compile_ok": cpp.exists(),
                "all_correct": False,
                "gmean_us": 0.0,
                "throughput": 0.0,
                "pct_hw_peak": 0.0,
                "per_shape": [],
                "llm_seconds": 0.0,
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "total": 0},
                "cost": 0.0,
                "error_short": "Branch still running (exact timings appear when branch completes)",
                "is_new_best": False,
                "cpp_path": _rel_track_b(cpp) if cpp.exists() else "",
            })
        elif rnd == max_seen + 1:
            rounds.append({
                "round": rnd,
                "status": "running",
                "stage": "llm",
                "compile_ok": False,
                "all_correct": False,
                "gmean_us": 0.0,
                "throughput": 0.0,
                "pct_hw_peak": 0.0,
                "per_shape": [],
                "llm_seconds": 0.0,
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "total": 0},
                "cost": 0.0,
                "error_short": "Querying LLM...",
                "is_new_best": False,
                "cpp_path": "",
            })
        else:
            rounds.append({
                "round": rnd,
                "status": "pending",
                "stage": "pending",
                "compile_ok": False,
                "all_correct": False,
                "gmean_us": 0.0,
                "throughput": 0.0,
                "pct_hw_peak": 0.0,
                "per_shape": [],
                "llm_seconds": 0.0,
                "tokens": {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "total": 0},
                "cost": 0.0,
                "error_short": "",
                "is_new_best": False,
                "cpp_path": "",
            })
    return {
        "status": "running",
        "rounds": rounds,
        "mtime": latest_mtime,
    }


def _discover_all_runs(active_run_id: str | None = None) -> tuple[list[dict], dict[str, dict]]:
    """Scan `TRACK_B_DIR` and build normalized run summaries + tree/campaign detail loaders."""
    if not TRACK_B_DIR.exists():
        return [], {}

    tree_groups: dict[str, dict[tuple[int, int], Path]] = {}
    tree_dirs: dict[str, Path] = {}
    standalone_dirs: dict[str, Path] = {}

    for entry in sorted(TRACK_B_DIR.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        if (entry / "live_state.json").exists() or (entry / "tree.json").exists():
            tree_dirs[name] = entry
            continue
        m = _TREE_BRANCH_RE.match(name)
        if m:
            prefix, lvl, br = m.group(1), int(m.group(2)), int(m.group(3))
            tree_groups.setdefault(prefix, {})[(lvl, br)] = entry
        elif (entry / "campaign.json").exists():
            standalone_dirs[name] = entry

    all_ids = set(tree_dirs.keys()) | set(tree_groups.keys()) | set(standalone_dirs.keys())
    summaries: list[dict] = []
    details_map: dict[str, dict] = {}

    for rid in all_ids:
        tdir = tree_dirs.get(rid)
        branches_map = tree_groups.get(rid, {})

        # Case 1: Live state file exists directly (created by `kernel-lab start` / updated `tracks.py`)
        if tdir and (tdir / "live_state.json").exists():
            try:
                live = json.loads((tdir / "live_state.json").read_text())
                if "anchors" not in live or not live["anchors"]:
                    live["anchors"] = _load_kernel_anchors(live.get("kernel", ""))
                mtime = (tdir / "live_state.json").stat().st_mtime
                # Mark stale running if file untouched > 30 min and not active_run_id
                if live.get("status") == "running" and rid != active_run_id and (time.time() - mtime) > 1800:
                    live["status"] = "interrupted"
                details_map[rid] = live
                best = live.get("best") or {}
                summaries.append({
                    "id": rid,
                    "kind": live.get("mode", "tree"),
                    "kernel": live.get("kernel", ""),
                    "status": live.get("status", "done"),
                    "levels": live.get("max_levels", len(live.get("levels", []))),
                    "levels_completed": live.get("levels_completed", len(live.get("levels", []))),
                    "branches": len(live.get("models", [])) or 1,
                    "rounds": live.get("rounds_per_branch", 0),
                    "best_gmean_us": round(float(best.get("gmean_us", 0.0) or 0.0), 2),
                    "best_throughput": round(float(best.get("throughput", 0.0) or 0.0), 1),
                    "best_model": best.get("model", ""),
                    "cost": round(float((live.get("total_usage") or {}).get("cost", 0.0) or 0.0), 3),
                    "total_tokens": int((live.get("total_usage") or {}).get("totalTokens", 0) or 0),
                    "updated_at": live.get("updated_at") or live.get("timestamp", ""),
                    "mtime": mtime,
                    "is_active": rid == active_run_id or live.get("status") == "running",
                })
                continue
            except Exception:
                pass

        # Case 2: Tree run (completed `tree.json` OR in-progress sibling `*_L<l>_b<b>` dirs!)
        if tdir or branches_map:
            tjson = {}
            mtime = 0.0
            if tdir and (tdir / "tree.json").exists():
                try:
                    tjson = json.loads((tdir / "tree.json").read_text())
                    mtime = max(mtime, (tdir / "tree.json").stat().st_mtime)
                except Exception:
                    tjson = {}

            # Inspect every branch directory for full round/per-shape/code details
            loaded_branches: dict[tuple[int, int], dict] = {}
            kid = tjson.get("kernel", "")
            inferred_models: dict[int, str] = {}
            max_rounds_seen = int(tjson.get("rounds_per_branch", 0) or 0)
            has_running_branch = False

            for (lvl, br), bdir in sorted(branches_map.items()):
                mtime = max(mtime, bdir.stat().st_mtime)
                cpath = bdir / "campaign.json"
                if cpath.exists():
                    try:
                        camp = json.loads(cpath.read_text())
                        mtime = max(mtime, cpath.stat().st_mtime)
                        if not kid:
                            kid = camp.get("kernel", "")
                        inferred_models[br] = camp.get("model", f"branch-{br}")
                        max_rounds_seen = max(max_rounds_seen, int(camp.get("max_rounds", 0) or 0))
                        b_best = camp.get("best") or {}
                        u = camp.get("total_usage") or {}
                        loaded_branches[(lvl, br)] = {
                            "branch": br,
                            "slot": f"L{lvl}_b{br}",
                            "run_id": camp.get("run_id", bdir.name),
                            "model": camp.get("model", f"branch-{br}"),
                            "status": "done",
                            "best_round": b_best.get("round"),
                            "best_gmean_us": round(float(b_best.get("gmean_us", 0.0) or 0.0), 3),
                            "best_throughput": round(float((b_best.get("scoring") or {}).get("gmean_throughput", 0.0) or 0.0), 2),
                            "cost": round(float(u.get("cost", 0.0) or 0.0), 4),
                            "total_tokens": int(u.get("totalTokens", 0) or 0),
                            "llm_seconds": round(float(camp.get("total_llm_seconds", 0.0) or 0.0), 1),
                            "rounds": _campaign_rounds_to_ui(bdir, camp),
                            "best_cpp": _rel_track_b(bdir / "best_candidate.cpp") if (bdir / "best_candidate.cpp").exists() else "",
                        }
                    except Exception:
                        continue
                else:
                    # Active in-progress branch directory!
                    inf = _infer_active_branch(bdir, max_rounds=max_rounds_seen or 3)
                    mtime = max(mtime, inf["mtime"])
                    if (time.time() - inf["mtime"]) < 1200:
                        has_running_branch = True
                    loaded_branches[(lvl, br)] = {
                        "branch": br,
                        "slot": f"L{lvl}_b{br}",
                        "run_id": bdir.name,
                        "model": inferred_models.get(br, f"branch-{br} (running)"),
                        "status": "running" if (time.time() - inf["mtime"]) < 1200 else "incomplete",
                        "best_round": None,
                        "best_gmean_us": 0.0,
                        "best_throughput": 0.0,
                        "cost": 0.0,
                        "total_tokens": 0,
                        "llm_seconds": 0.0,
                        "rounds": inf["rounds"],
                        "best_cpp": "",
                    }

            anchors = _load_kernel_anchors(kid)
            models_list = tjson.get("models") or [inferred_models[k] for k in sorted(inferred_models.keys())]
            # Infer planned max_levels / rounds from run_id name like `_L5R3` if tree.json not yet written
            m_lr = re.search(r"_L(\d+)R(\d+)", rid)
            max_lvl_found = max((k[0] for k in loaded_branches), default=len(tjson.get("levels", [])))
            max_levels = int(tjson.get("max_levels") or (int(m_lr.group(1)) if m_lr else max_lvl_found) or 1)
            rounds_per = max_rounds_seen or (int(m_lr.group(2)) if m_lr else 3)

            # Reconstruct level-by-level structure & monotonic tree_best
            levels_out = []
            running_best: dict | None = None
            total_cost = 0.0
            total_tokens = 0
            total_llm_sec = 0.0
            total_usage = {"input": 0, "output": 0, "reasoning": 0, "cacheRead": 0, "totalTokens": 0, "cost": 0.0}

            tjson_levels = {int(lv["level"]): lv for lv in tjson.get("levels", [])}
            for lvl in range(1, max(max_levels, max_lvl_found) + 1):
                lv_meta = tjson_levels.get(lvl)
                brs = []
                level_best = None
                level_status = "pending"
                for b_idx in range(1, max(len(models_list), 1) + 1):
                    if (lvl, b_idx) in loaded_branches:
                        bobj = loaded_branches[(lvl, b_idx)]
                        if bobj["status"] == "running":
                            level_status = "running"
                        elif level_status == "pending":
                            level_status = "done"
                        brs.append(bobj)
                        total_cost += bobj["cost"]
                        total_tokens += bobj["total_tokens"]
                        total_llm_sec += bobj["llm_seconds"]
                        for r in bobj["rounds"]:
                            tu = r.get("tokens") or {}
                            total_usage["input"] += tu.get("input", 0)
                            total_usage["output"] += tu.get("output", 0)
                            total_usage["reasoning"] += tu.get("reasoning", 0)
                            total_usage["cacheRead"] += tu.get("cacheRead", 0)
                        if bobj["best_gmean_us"] > 0:
                            if level_best is None or bobj["best_gmean_us"] < level_best["gmean_us"]:
                                level_best = {
                                    "level": lvl,
                                    "branch": b_idx,
                                    "model": bobj["model"],
                                    "round": bobj["best_round"],
                                    "gmean_us": bobj["best_gmean_us"],
                                    "throughput": bobj["best_throughput"],
                                    "run_id": bobj["run_id"],
                                }
                    else:
                        m_name = models_list[b_idx - 1] if b_idx - 1 < len(models_list) else f"branch-{b_idx}"
                        brs.append({
                            "branch": b_idx,
                            "slot": f"L{lvl}_b{b_idx}",
                            "run_id": f"{rid}_L{lvl}_b{b_idx}",
                            "model": m_name,
                            "status": "pending",
                            "best_round": None,
                            "best_gmean_us": 0.0,
                            "best_throughput": 0.0,
                            "cost": 0.0,
                            "total_tokens": 0,
                            "llm_seconds": 0.0,
                            "rounds": [
                                {"round": r_i, "status": "pending", "stage": "pending", "gmean_us": 0.0, "throughput": 0.0, "tokens": {}, "cost": 0.0}
                                for r_i in range(1, rounds_per + 1)
                            ],
                            "best_cpp": "",
                        })

                if level_status == "done" and any(b["status"] == "pending" for b in brs):
                    # Check if the level is currently in cooldown between branches
                    if (time.time() - mtime) < 1200 and not tjson:
                        level_status = "running"

                root_us = (
                    float(lv_meta["root_us"]) if lv_meta
                    else (running_best["gmean_us"] if running_best else (anchors.get("xpu_serve_us") or anchors.get("tuned_us") or 0.0))
                )
                root_label = (
                    lv_meta["root_label"] if lv_meta
                    else (f"L{running_best['level']}·b{running_best['branch']} ({running_best['model']} R{running_best['round']})" if running_best else tjson.get("seed_from", "xpu-serve"))
                )

                improved = False
                if level_status == "done" and level_best is not None:
                    if running_best is None or level_best["gmean_us"] < running_best["gmean_us"]:
                        improved = True
                        running_best = dict(level_best)
                elif lv_meta:
                    improved = bool(lv_meta.get("improved"))
                    if lv_meta.get("tree_best_after_level"):
                        running_best = dict(lv_meta["tree_best_after_level"])

                levels_out.append({
                    "level": lvl,
                    "status": level_status,
                    "root_label": root_label,
                    "root_us": round(root_us, 2),
                    "improved": improved,
                    "level_best": level_best,
                    "tree_best_after_level": dict(running_best) if running_best else None,
                    "branches": brs,
                })

            total_usage["totalTokens"] = total_tokens
            total_usage["cost"] = round(total_cost, 4)

            is_live = has_running_branch or (not tjson and (time.time() - mtime) < 1200)
            status = "running" if is_live else "done"
            done_levels = sum(1 for lv in levels_out if lv["status"] == "done")

            detail = {
                "id": rid,
                "mode": "tree",
                "status": status,
                "kernel": kid,
                "seed_from": tjson.get("seed_from", "xpu-serve"),
                "models": models_list,
                "rounds_per_branch": rounds_per,
                "max_levels": max_levels,
                "levels_completed": done_levels,
                "anchors": anchors,
                "best": running_best,
                "total_llm_seconds": round(total_llm_sec, 1),
                "total_usage": total_usage,
                "promoted_champion": bool(tjson.get("promoted_champion", False)),
                "updated_at": dt.datetime.fromtimestamp(mtime).isoformat(timespec="seconds") if mtime else "",
                "levels": levels_out,
            }
            details_map[rid] = detail
            summaries.append({
                "id": rid,
                "kind": "tree",
                "kernel": kid,
                "status": status,
                "levels": max_levels,
                "levels_completed": done_levels,
                "branches": len(models_list),
                "rounds": rounds_per,
                "best_gmean_us": round(float((running_best or {}).get("gmean_us", 0.0) or 0.0), 2),
                "best_throughput": round(float((running_best or {}).get("throughput", 0.0) or 0.0), 1),
                "best_model": (running_best or {}).get("model", ""),
                "cost": round(total_cost, 3),
                "total_tokens": total_tokens,
                "updated_at": detail["updated_at"],
                "mtime": mtime,
                "is_active": is_live or rid == active_run_id,
            })
            continue

        # Case 3: Standalone Track B campaign
        sdir = standalone_dirs.get(rid)
        if sdir:
            try:
                camp = json.loads((sdir / "campaign.json").read_text())
                mtime = (sdir / "campaign.json").stat().st_mtime
            except Exception:
                continue
            kid = camp.get("kernel", "")
            anchors = _load_kernel_anchors(kid)
            b_best = camp.get("best") or {}
            u = camp.get("total_usage") or {}
            best_obj = (
                {
                    "level": 1,
                    "branch": 1,
                    "model": camp.get("model", ""),
                    "round": b_best.get("round"),
                    "gmean_us": round(float(b_best.get("gmean_us", 0.0) or 0.0), 3),
                    "throughput": round(float((b_best.get("scoring") or {}).get("gmean_throughput", 0.0) or 0.0), 2),
                    "run_id": rid,
                }
                if b_best
                else None
            )
            br_obj = {
                "branch": 1,
                "slot": "L1_b1",
                "run_id": rid,
                "model": camp.get("model", ""),
                "status": "done",
                "best_round": b_best.get("round"),
                "best_gmean_us": best_obj["gmean_us"] if best_obj else 0.0,
                "best_throughput": best_obj["throughput"] if best_obj else 0.0,
                "cost": round(float(u.get("cost", 0.0) or 0.0), 4),
                "total_tokens": int(u.get("totalTokens", 0) or 0),
                "llm_seconds": round(float(camp.get("total_llm_seconds", 0.0) or 0.0), 1),
                "rounds": _campaign_rounds_to_ui(sdir, camp),
                "best_cpp": _rel_track_b(sdir / "best_candidate.cpp") if (sdir / "best_candidate.cpp").exists() else "",
            }
            seed_us = anchors.get("xpu_serve_us") if camp.get("seed_from") == "xpu-serve" else anchors.get("tuned_us", 0.0)
            detail = {
                "id": rid,
                "mode": "campaign",
                "status": "done",
                "kernel": kid,
                "seed_from": camp.get("seed_from", "ref"),
                "models": [camp.get("model", "")],
                "rounds_per_branch": int(camp.get("max_rounds", len(br_obj["rounds"])) or 0),
                "max_levels": 1,
                "levels_completed": 1,
                "anchors": anchors,
                "best": best_obj,
                "total_llm_seconds": br_obj["llm_seconds"],
                "total_usage": u,
                "promoted_champion": bool(camp.get("promoted_champion", False)),
                "updated_at": camp.get("timestamp", ""),
                "levels": [{
                    "level": 1,
                    "status": "done",
                    "root_label": camp.get("seed_from", "ref"),
                    "root_us": round(float(seed_us or 0.0), 2),
                    "improved": bool(best_obj),
                    "level_best": best_obj,
                    "tree_best_after_level": best_obj,
                    "branches": [br_obj],
                }],
            }
            details_map[rid] = detail
            summaries.append({
                "id": rid,
                "kind": "campaign",
                "kernel": kid,
                "status": "done",
                "levels": 1,
                "levels_completed": 1,
                "branches": 1,
                "rounds": detail["rounds_per_branch"],
                "best_gmean_us": best_obj["gmean_us"] if best_obj else 0.0,
                "best_throughput": best_obj["throughput"] if best_obj else 0.0,
                "best_model": camp.get("model", ""),
                "cost": br_obj["cost"],
                "total_tokens": br_obj["total_tokens"],
                "updated_at": detail["updated_at"],
                "mtime": mtime,
                "is_active": rid == active_run_id,
            })

    summaries.sort(key=lambda x: (1 if x["is_active"] else 0, x["mtime"]), reverse=True)
    return summaries, details_map


def _safe_read_code(rel_path: str) -> tuple[str | None, str]:
    if not rel_path or ".." in rel_path or rel_path.startswith("/"):
        return None, "Invalid path"
    for base in (TRACK_B_DIR, CHAMPIONS_DIR):
        cand = (base / rel_path).resolve()
        try:
            cand.relative_to(base.resolve())
        except ValueError:
            continue
        if cand.exists() and cand.is_file():
            return cand.read_text(errors="replace"), ""
    return None, "File not found"


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta name="color-scheme" content="light dark" />
<title>xpu-serve · Kernel Lab</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%231f1e1c'/%3E%3Crect x='7' y='7' width='7.5' height='7.5' rx='2' fill='%23faf9f5'/%3E%3Crect x='17.5' y='7' width='7.5' height='7.5' rx='2' fill='%23d97757'/%3E%3Crect x='7' y='17.5' width='7.5' height='7.5' rx='2' fill='%23faf9f5' fill-opacity='.5'/%3E%3Crect x='17.5' y='17.5' width='7.5' height='7.5' rx='2' fill='%23faf9f5'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet" />
<script>
(function () {
  try {
    var pref = localStorage.getItem("klab.theme") || "system";
    var dark = pref === "dark" || (pref === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  } catch (e) { document.documentElement.dataset.theme = "light"; }
})();
</script>
<style>
/* xpu-serve Kernel Lab — editorial report UI inspired by PACE design language.
   Color carries meaning only: clay = selected/accent, green = beats baseline / winner,
   amber = kept root / partial, red = failed, blue = running, muted grey = pending. */
:root {
  --serif: "Source Serif 4", "Iowan Old Style", Georgia, serif;
  --sans: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --w: 1140px;
  --r: 12px;
  --r-sm: 8px;
  --ease: cubic-bezier(.2, .7, .2, 1);
}

[data-theme="light"] {
  color-scheme: light;
  --paper: #faf9f5;
  --card: #ffffff;
  --sunk: #f4f2ec;
  --sunk-2: #eeebe3;
  --line: #e8e5dc;
  --line-2: #d9d5c9;
  --ink: #1f1e1c;
  --ink-2: #47453f;
  --mute: #78756c;
  --faint: #a29f95;
  --clay: #c15f3c; --clay-hover: #ad5232; --clay-ink: #a14a2b; --clay-soft: #f7e9e2; --clay-line: #ecc9ba;
  --ok: #2c7a4b; --ok-soft: #e8f2eb; --ok-line: #c4dfcc; --ok-bar: #3f9463;
  --warn: #9a6210; --warn-soft: #f8efdc; --warn-line: #ebd5a6; --warn-bar: #d39a34;
  --bad: #b02a20; --bad-soft: #faeae7; --bad-line: #efc3bd;
  --run: #2d5fa3; --run-soft: #e8eff8; --run-line: #c6d6ec;
  --shadow: 0 1px 2px rgba(31, 30, 28, .04);
  --lift: 0 1px 2px rgba(31, 30, 28, .04), 0 10px 28px -14px rgba(31, 30, 28, .16);
  --pop: 0 18px 50px -12px rgba(31, 30, 28, .26), 0 2px 8px rgba(31, 30, 28, .06);
  --scrim: rgba(31, 30, 28, .32);
  --code-bg: #f6f4ee;
}

[data-theme="dark"] {
  color-scheme: dark;
  --paper: #1d1c1a;
  --card: #252421;
  --sunk: #201f1c;
  --sunk-2: #2b2a26;
  --line: #34322d;
  --line-2: #46433c;
  --ink: #f1eee6;
  --ink-2: #cfcabe;
  --mute: #9b978b;
  --faint: #6e6a61;
  --clay: #d97757; --clay-hover: #e3876a; --clay-ink: #eb9a7f; --clay-soft: rgba(217, 119, 87, .13); --clay-line: rgba(217, 119, 87, .38);
  --ok: #74c493; --ok-soft: rgba(116, 196, 147, .11); --ok-line: rgba(116, 196, 147, .32); --ok-bar: #5fae7f;
  --warn: #e2ad55; --warn-soft: rgba(226, 173, 85, .11); --warn-line: rgba(226, 173, 85, .32); --warn-bar: #c99336;
  --bad: #f08174; --bad-soft: rgba(240, 129, 116, .11); --bad-line: rgba(240, 129, 116, .34);
  --run: #86aee8; --run-soft: rgba(134, 174, 232, .11); --run-line: rgba(134, 174, 232, .32);
  --shadow: 0 1px 2px rgba(0, 0, 0, .24);
  --lift: 0 1px 2px rgba(0, 0, 0, .3), 0 12px 30px -14px rgba(0, 0, 0, .58);
  --pop: 0 20px 60px -12px rgba(0, 0, 0, .72), 0 2px 8px rgba(0, 0, 0, .35);
  --scrim: rgba(0, 0, 0, .55);
  --code-bg: #181715;
}

* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-padding-top: 80px; }
body {
  margin: 0; background: var(--paper); color: var(--ink);
  font: 14.5px/1.55 var(--sans); font-feature-settings: "cv11", "ss01";
  -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
}
button, select { font: inherit; color: inherit; }
button { cursor: pointer; }
::selection { background: var(--clay-soft); color: var(--ink); }
:focus-visible { outline: 2px solid var(--clay); outline-offset: 2px; border-radius: 5px; }
.mono { font-family: var(--mono); font-size: .9em; font-variant-ligatures: none; }
.num { font-variant-numeric: tabular-nums lining-nums; }
.wrap { max-width: var(--w); margin: 0 auto; padding: 0 28px; }
@media (max-width: 720px) { .wrap { padding: 0 16px; } }

/* ── Sticky Top Bar ── */
.top {
  position: sticky; top: 0; z-index: 40;
  background: color-mix(in srgb, var(--paper) 88%, transparent);
  backdrop-filter: saturate(1.4) blur(12px);
  border-bottom: 1px solid var(--line);
}
.top .wrap { display: flex; align-items: center; gap: 16px; min-height: 60px; flex-wrap: wrap; padding-top: 8px; padding-bottom: 8px; }
.brand { display: flex; align-items: center; gap: 11px; color: var(--ink); text-decoration: none; }
.brand .mark {
  width: 28px; height: 28px; border-radius: 8px; background: var(--ink);
  display: grid; place-items: center; box-shadow: 0 1px 2px rgba(0,0,0,.12);
}
.brand .mark svg { width: 19px; height: 19px; fill: none; stroke-linecap: round; stroke-linejoin: round; }
.brand .word { font: 700 13.5px/1 var(--sans); letter-spacing: .2em; margin-right: -.2em; }
.brand .subword {
  font: 500 12px/1 var(--sans); color: var(--mute); padding-left: 10px;
  border-left: 1px solid var(--line-2); letter-spacing: .01em;
}
.top .end { margin-left: auto; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

.run-sel {
  height: 32px; max-width: 380px; padding: 0 28px 0 11px;
  border: 1px solid var(--line-2); border-radius: 999px;
  background: var(--card); color: var(--ink-2);
  font: 500 12.5px var(--mono); cursor: pointer; transition: border-color .12s;
}
.run-sel:hover { border-color: var(--mute); color: var(--ink); }

.seg {
  display: inline-flex; padding: 2px; border-radius: 9px;
  background: var(--sunk); border: 1px solid var(--line);
}
.seg button {
  border: 0; background: transparent; color: var(--mute); height: 26px;
  padding: 0 9px; border-radius: 7px; font-size: 12px; font-weight: 500;
  display: inline-flex; align-items: center; gap: 5px;
}
.seg button:hover { color: var(--ink); }
.seg button.on { background: var(--card); color: var(--ink); box-shadow: var(--shadow), 0 0 0 1px var(--line); }

.btn {
  height: 32px; padding: 0 12px; border-radius: 9px; border: 1px solid var(--line-2);
  background: var(--card); color: var(--ink-2); display: inline-flex; align-items: center;
  gap: 6px; font-size: 12.5px; font-weight: 500; transition: border-color .12s, background .12s, color .12s;
}
.btn:hover { border-color: var(--mute); color: var(--ink); }
.btn.sm { height: 28px; padding: 0 10px; font-size: 12px; border-radius: 7px; }
.btn.primary { background: var(--clay); border-color: var(--clay); color: #fff; }
.btn.primary:hover { background: var(--clay-hover); border-color: var(--clay-hover); }

.chip {
  display: inline-flex; align-items: center; gap: 6px; height: 23px; padding: 0 9px;
  border-radius: 999px; font-size: 12px; font-weight: 500; background: var(--sunk);
  color: var(--ink-2); white-space: nowrap; border: 1px solid transparent;
}
.chip .d { width: 7px; height: 7px; border-radius: 50%; background: currentColor; flex: none; }
.chip.ok { background: var(--ok-soft); color: var(--ok); border-color: var(--ok-line); }
.chip.warn { background: var(--warn-soft); color: var(--warn); border-color: var(--warn-line); }
.chip.bad { background: var(--bad-soft); color: var(--bad); border-color: var(--bad-line); }
.chip.run { background: var(--run-soft); color: var(--run); border-color: var(--run-line); }
.chip.clay { background: var(--clay-soft); color: var(--clay-ink); border-color: var(--clay-line); }
.chip.line { background: var(--card); border-color: var(--line); color: var(--mute); }
.chip.pulse .d { animation: pulse 1.6s var(--ease) infinite; }
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 color-mix(in srgb, currentColor 45%, transparent); }
  70% { box-shadow: 0 0 0 6px transparent; }
  100% { box-shadow: 0 0 0 0 transparent; }
}

/* ── Main Editorial Report Layout ── */
main { padding: 36px 0 110px; }
.kick { font-size: 11.5px; font-weight: 600; letter-spacing: .09em; text-transform: uppercase; color: var(--mute); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.hero {
  font: 400 34px/1.2 var(--serif); letter-spacing: -.018em; margin: 10px 0 0;
  max-width: 26em; font-variation-settings: "opsz" 48; text-wrap: balance; color: var(--ink);
}
.hero b { font-weight: 600; }
.hero .g { color: var(--ok); }
.hero .c { color: var(--clay-ink); }
.hero .bl { color: var(--run); }
.lede {
  margin: 12px 0 0; color: var(--mute); font-size: 14px;
  display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center;
}
.lede > span { display: inline-flex; align-items: center; gap: 6px; }

/* ── Editorial Metric Strip (few, large, hairline dividers) ── */
.metrics {
  margin-top: 26px; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  background: var(--card); border: 1px solid var(--line); border-radius: var(--r);
  box-shadow: var(--shadow); overflow: hidden;
}
@media (max-width: 860px) { .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.metric { padding: 18px 20px; border-right: 1px solid var(--line); }
.metric:last-child { border-right: 0; }
.metric .m-lbl { font-size: 11.5px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--mute); }
.metric .m-val { margin-top: 6px; font: 600 26px/1.1 var(--sans); letter-spacing: -.02em; color: var(--ink); }
.metric .m-val.ok { color: var(--ok); }
.metric .m-val.clay { color: var(--clay-ink); }
.metric .m-sub { margin-top: 5px; font-size: 12.5px; color: var(--mute); }

/* ── Section Headings ── */
.sec { margin-top: 44px; }
.sec-h { display: flex; align-items: baseline; gap: 12px; margin-bottom: 14px; flex-wrap: wrap; }
.sec-h h2 { margin: 0; font: 600 21px/1.25 var(--serif); letter-spacing: -.01em; font-variation-settings: "opsz" 30; }
.sec-h .sub { color: var(--mute); font-size: 13px; }
.sec-h .end { margin-left: auto; display: flex; align-items: center; gap: 10px; font-size: 12.5px; color: var(--mute); flex-wrap: wrap; }

.card { background: var(--card); border: 1px solid var(--line); border-radius: var(--r); box-shadow: var(--shadow); }
.pad { padding: 20px 22px; }

/* ── Tree Exploration Graph ── */
.tree-flow { display: flex; flex-direction: column; align-items: stretch; gap: 0; }
.root-card {
  align-self: center; display: inline-flex; align-items: center; gap: 12px;
  padding: 10px 18px; border-radius: 999px; background: var(--card);
  border: 1px solid var(--line-2); box-shadow: var(--shadow);
}
.root-card .r-k { font-size: 11px; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; color: var(--mute); }
.root-card .r-v { font: 600 13.5px var(--mono); color: var(--ink); }

.connector { display: flex; flex-direction: column; align-items: center; padding: 2px 0; }
.connector .line { width: 1.5px; height: 18px; background: var(--line-2); }
.connector.ok .line { background: var(--ok-bar); }
.connector .arrow { font-size: 10px; line-height: 1; color: var(--faint); margin-top: -2px; }
.connector.ok .arrow { color: var(--ok); }

.level-card {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--r);
  box-shadow: var(--shadow); padding: 16px 18px; transition: border-color .2s;
}
.level-card.running { border-color: var(--run-line); box-shadow: var(--lift); }
.level-card.pending { opacity: .62; background: var(--sunk); box-shadow: none; }
.level-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; padding-bottom: 11px; border-bottom: 1px solid var(--line); }
.lvl-num { font: 600 12px/1 var(--mono); letter-spacing: .05em; padding: 4px 8px; border-radius: 6px; background: var(--sunk-2); color: var(--ink-2); }
.lvl-root { font-size: 13px; color: var(--mute); }
.lvl-root b { color: var(--ink-2); font-weight: 600; font-family: var(--mono); font-size: 12.5px; }
.lvl-end { margin-left: auto; display: flex; align-items: center; gap: 8px; }

.branches { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 12px; }
.branch {
  background: var(--sunk); border: 1px solid var(--line); border-radius: 10px;
  padding: 12px 13px; display: flex; flex-direction: column; gap: 10px;
  transition: border-color .15s, box-shadow .15s, background .15s;
}
.branch.winner {
  background: var(--card); border-color: var(--ok-line);
  box-shadow: 0 0 0 1px var(--ok-line), var(--shadow);
}
.branch.running { background: var(--card); border-color: var(--run-line); }
.branch-h { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
.branch-m { font: 600 12.5px/1.3 var(--mono); color: var(--ink); word-break: break-word; }
.branch-idx { color: var(--faint); font-weight: 500; margin-right: 4px; }
.branch-score { font: 600 13.5px/1.2 var(--mono); white-space: nowrap; }
.branch-score.ok { color: var(--ok); }
.branch-score.run { color: var(--run); }
.branch-score.bad { color: var(--bad); }
.branch-score.mute { color: var(--faint); }
.branch-meta { font: 400 11.5px var(--mono); color: var(--mute); display: flex; gap: 10px; flex-wrap: wrap; }

.rounds { display: grid; grid-template-columns: repeat(auto-fit, minmax(66px, 1fr)); gap: 6px; }
.rbtn {
  border: 1px solid var(--line); border-radius: 8px; background: var(--card);
  padding: 7px 6px; text-align: center; transition: transform .1s var(--ease), border-color .12s, box-shadow .12s;
  display: flex; flex-direction: column; gap: 2px;
}
.rbtn:hover:not(:disabled) { transform: translateY(-1px); border-color: var(--clay); box-shadow: var(--shadow); }
.rbtn.sel { border-color: var(--clay); box-shadow: 0 0 0 2px var(--clay-soft); }
.rbtn.ok { background: var(--ok-soft); border-color: var(--ok-line); color: var(--ok); }
.rbtn.pass { background: var(--card); border-color: var(--line-2); color: var(--ink); }
.rbtn.win { box-shadow: inset 0 0 0 1px var(--ok); }
.rbtn.fail { background: var(--bad-soft); border-color: var(--bad-line); color: var(--bad); }
.rbtn.run { background: var(--run-soft); border-color: var(--run-line); color: var(--run); }
.rbtn:disabled { opacity: .48; cursor: default; background: transparent; }
.rbtn .rk { font: 500 10.5px/1 var(--mono); opacity: .75; }
.rbtn .rv { font: 600 12px/1.2 var(--mono); }

/* ── Chart ── */
svg.chart { width: 100%; height: 270px; display: block; }
.legend-dot { display: inline-flex; align-items: center; gap: 5px; font-family: var(--mono); font-size: 11.5px; color: var(--ink-2); }
.legend-dot i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

/* ── Slide-over Node Inspector Drawer ── */
.scrim {
  position: fixed; inset: 0; z-index: 60; background: var(--scrim);
  opacity: 0; pointer-events: none; transition: opacity .2s var(--ease);
}
.scrim.open { opacity: 1; pointer-events: auto; }
.drawer {
  position: fixed; top: 0; right: 0; bottom: 0; z-index: 65;
  width: min(760px, 95vw); background: var(--paper); border-left: 1px solid var(--line);
  box-shadow: var(--pop); transform: translateX(100%); transition: transform .26s var(--ease);
  display: flex; flex-direction: column;
}
.drawer.open { transform: translateX(0); }
.drawer-h {
  padding: 18px 22px; border-bottom: 1px solid var(--line); background: var(--card);
  display: flex; align-items: flex-start; gap: 12px;
}
.drawer-h h3 { margin: 2px 0 0; font: 600 19px/1.25 var(--serif); }
.drawer-b { padding: 20px 22px 40px; overflow: auto; flex: 1; display: flex; flex-direction: column; gap: 20px; }

table.tbl { width: 100%; border-collapse: collapse; font: 12.5px var(--mono); }
table.tbl th, table.tbl td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: right; }
table.tbl th:first-child, table.tbl td:first-child, table.tbl th:nth-child(2), table.tbl td:nth-child(2) { text-align: left; }
table.tbl th { font: 600 11px var(--sans); text-transform: uppercase; letter-spacing: .05em; color: var(--mute); background: var(--sunk); }
table.tbl td.ok { color: var(--ok); font-weight: 600; }
table.tbl td.bad { color: var(--bad); }

.err-banner {
  padding: 12px 14px; border-radius: var(--r-sm); background: var(--bad-soft);
  border: 1px solid var(--bad-line); color: var(--bad); font: 12.5px/1.5 var(--mono);
  white-space: pre-wrap; word-break: break-word;
}
.code-hdr { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
pre.code {
  margin: 0; max-height: 460px; overflow: auto; padding: 14px 16px;
  border-radius: var(--r-sm); background: var(--code-bg); border: 1px solid var(--line);
  font: 12px/1.55 var(--mono); color: var(--ink); tab-size: 4;
}
.empty { text-align: center; padding: 40px 20px; color: var(--mute); }
.empty .big { font: 400 20px/1.3 var(--serif); color: var(--ink-2); margin-bottom: 4px; }
</style>
</head>
<body>

<header class="top">
  <div class="wrap">
    <a class="brand" href="#" onclick="return false;">
      <span class="mark" aria-hidden="true">
        <svg viewBox="0 0 24 24">
          <rect x="4" y="4" width="6.5" height="6.5" rx="1.8" fill="var(--paper)" />
          <rect x="13.5" y="4" width="6.5" height="6.5" rx="1.8" fill="var(--clay)" />
          <rect x="4" y="13.5" width="6.5" height="6.5" rx="1.8" fill="var(--paper)" opacity="0.5" />
          <rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.8" fill="var(--paper)" />
        </svg>
      </span>
      <span class="word">XPU-SERVE</span>
      <span class="subword">Kernel Lab</span>
    </a>

    <div class="end">
      <select id="runSelect" class="run-sel" aria-label="Select Tree or Campaign"></select>
      <span id="statusChip" class="chip line">Loading</span>
      <div class="seg" role="group" aria-label="Theme">
        <button id="thLight" onclick="setTheme('light')" title="Light theme">Light</button>
        <button id="thDark" onclick="setTheme('dark')" title="Dark theme">Dark</button>
        <button id="thSys" onclick="setTheme('system')" title="System theme">Auto</button>
      </div>
      <button id="autoBtn" class="btn sm" onclick="toggleAuto()">Live · 3s</button>
      <button class="btn sm" onclick="refreshAll()">Refresh</button>
    </div>
  </div>
</header>

<main>
  <div class="wrap">
    <div class="kick" id="heroKicker">KERNEL LAB · TREE EXPLORATION</div>
    <h1 class="hero" id="heroTitle">Loading kernel optimization runs…</h1>
    <div class="lede" id="heroLede"></div>

    <section class="metrics" id="metricStrip"></section>

    <section class="sec">
      <div class="sec-h">
        <h2>Latency frontier</h2>
        <span class="sub">Lower is faster · solid green tracks running best</span>
        <div class="end" id="chartLegend"></div>
      </div>
      <div class="card pad" id="chartCard"></div>
    </section>

    <section class="sec">
      <div class="sec-h">
        <h2>Tree exploration</h2>
        <span class="sub" id="treeSub">Click any round to inspect per-shape profiling &amp; SYCL code.</span>
        <div class="end" id="treeUpdated"></div>
      </div>
      <div class="tree-flow" id="treeFlow"><div class="empty"><div class="big">Loading runs…</div></div></div>
    </section>
  </div>
</main>

<div class="scrim" id="scrim" onclick="closeDrawer()"></div>
<aside class="drawer" id="drawer" aria-label="Round Inspector">
  <div class="drawer-h">
    <div style="min-width:0;flex:1">
      <div class="kick" id="drawerKicker">ROUND INSPECTOR</div>
      <h3 id="drawerTitle">—</h3>
      <div class="lede" id="drawerSub" style="margin-top:6px;font-size:13px"></div>
    </div>
    <button class="btn sm" onclick="closeDrawer()">Esc · Close</button>
  </div>
  <div class="drawer-b" id="drawerBody"></div>
</aside>

<script>
let runsList = [];
let currentRunId = null;
let currentTree = null;
let selectedNode = null;
let autoRefresh = true;
let lastCodeText = "";
const SERIES_COLORS = ["var(--ok-bar)", "var(--run)", "var(--clay)", "var(--warn-bar)", "#8b5cf6", "#0d9488"];

function applyTheme(pref) {
  try { localStorage.setItem("klab.theme", pref); } catch (e) {}
  const dark = pref === "dark" || (pref === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  ["thLight","thDark","thSys"].forEach(id => document.getElementById(id).classList.remove("on"));
  document.getElementById(pref === "light" ? "thLight" : pref === "dark" ? "thDark" : "thSys").classList.add("on");
}
function setTheme(pref) { applyTheme(pref); }
applyTheme((function(){ try { return localStorage.getItem("klab.theme") || "system"; } catch(e){ return "system"; } })());
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  try { if ((localStorage.getItem("klab.theme") || "system") === "system") applyTheme("system"); } catch(e){}
});

function fmtNum(n) { return (n || 0).toLocaleString(); }
function esc(s) { return String(s || "").replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function shortModel(m) {
  if (!m) return "—";
  return m.replace(/^github-copilot\//, "gh/").replace(/^anthropic\//, "ant/").replace(/^openai\//, "oai/");
}
function toggleAuto() {
  autoRefresh = !autoRefresh;
  document.getElementById("autoBtn").textContent = autoRefresh ? "Live · 3s" : "Paused";
}
function closeDrawer() {
  document.getElementById("scrim").classList.remove("open");
  document.getElementById("drawer").classList.remove("open");
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

async function copyCode() {
  if (!lastCodeText) return;
  try {
    await navigator.clipboard.writeText(lastCodeText);
    const b = document.getElementById("copyCodeBtn");
    if (b) { b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy C++", 1400); }
  } catch (e) {}
}

async function fetchRuns() {
  const res = await fetch("/api/runs");
  const data = await res.json();
  runsList = data.runs || [];
  const sel = document.getElementById("runSelect");
  const prev = currentRunId || sel.value;
  sel.innerHTML = "";
  for (const r of runsList) {
    const opt = document.createElement("option");
    opt.value = r.id;
    const dot = r.status === "running" ? "● " : "";
    const us = r.best_gmean_us > 0 ? ` · ${r.best_gmean_us.toFixed(2)}us` : "";
    opt.textContent = `${dot}${r.id} (L${r.levels}×B${r.branches}×R${r.rounds}${us})`;
    sel.appendChild(opt);
  }
  if (prev && runsList.some(r => r.id === prev)) currentRunId = prev;
  else if (runsList.length) currentRunId = runsList[0].id;
  sel.value = currentRunId || "";
}

document.getElementById("runSelect").addEventListener("change", (e) => {
  currentRunId = e.target.value;
  selectedNode = null;
  closeDrawer();
  fetchTree();
});

async function fetchTree() {
  if (!currentRunId) return;
  const res = await fetch("/api/tree/" + encodeURIComponent(currentRunId));
  if (!res.ok) return;
  currentTree = await res.json();
  renderAll();
}

function renderAll() {
  const t = currentTree;
  if (!t) return;
  const anc = t.anchors || {};
  const unit = anc.metric_unit || "GB/s";
  const xsUs = anc.xpu_serve_us || 0;
  const tunedUs = anc.tuned_us || 0;
  const best = t.best;
  const u = t.total_usage || {};

  // Top status chip
  const sc = document.getElementById("statusChip");
  if (t.status === "running") {
    sc.className = "chip run pulse";
    sc.innerHTML = `<span class="d"></span>Running`;
  } else if (t.promoted_champion) {
    sc.className = "chip ok";
    sc.innerHTML = `<span class="d"></span>Champion`;
  } else {
    sc.className = "chip line";
    sc.textContent = (t.status || "Done").replace(/^./, c => c.toUpperCase());
  }

  // Editorial Hero sentence
  document.getElementById("heroKicker").innerHTML =
    `<span>${esc(t.kernel || "KERNEL LAB")}</span> · <span>${t.mode === "tree" ? "EVOLUTIONARY TREE" : "TRACK B CAMPAIGN"}</span> · <span class="mono">seed=${esc(t.seed_from)}</span>`;

  let heroHtml = "";
  if (best && best.gmean_us > 0) {
    const beatsXs = xsUs > 0 && best.gmean_us < xsUs;
    const gainTxt = xsUs > 0
      ? (beatsXs ? `<span class="g"><b>${(xsUs / best.gmean_us).toFixed(2)}×</b> faster</span> than live xpu-serve` : `at <b>${(100 * xsUs / best.gmean_us).toFixed(1)}%</b> of live xpu-serve`)
      : (tunedUs > 0 ? `<span class="g"><b>${(tunedUs / best.gmean_us).toFixed(1)}×</b> faster</span> than ref_tuned` : "");
    const leadState = t.status === "running"
      ? `Level ${Math.min(t.levels_completed + 1, t.max_levels)} of ${t.max_levels} is running — `
      : `Finished ${t.levels_completed} of ${t.max_levels} levels — `;
    heroHtml = `${leadState}<b>${best.gmean_us.toFixed(2)} us</b> (${best.throughput.toFixed(1)} ${unit}), ${gainTxt}.`;
  } else {
    heroHtml = t.status === "running"
      ? `Level 1 of ${t.max_levels} is exploring <span class="bl">in progress</span>.`
      : `Completed with no passing candidate yet.`;
  }
  document.getElementById("heroTitle").innerHTML = heroHtml;

  const ledeParts = [];
  if (best && best.gmean_us > 0) {
    ledeParts.push(`<span>Leader: <b class="mono">${esc(shortModel(best.model))}</b> (L${best.level}·b${best.branch}·R${best.round})</span>`);
  }
  ledeParts.push(`<span>${(t.models || []).length} models × ${t.rounds_per_branch} rounds/level</span>`);
  if (xsUs > 0) ledeParts.push(`<span>Live xpu-serve: <b class="mono">${xsUs.toFixed(2)} us</b></span>`);
  if (u.totalTokens > 0) ledeParts.push(`<span>${fmtNum(u.totalTokens)} tokens · $${(u.cost || 0).toFixed(2)}</span>`);
  document.getElementById("heroLede").innerHTML = ledeParts.join("");

  // 4-column metric strip
  const beatsXs = best && best.gmean_us > 0 && xsUs > 0 && best.gmean_us < xsUs;
  document.getElementById("metricStrip").innerHTML = `
    <div class="metric">
      <div class="m-lbl">Best Latency</div>
      <div class="m-val num ${beatsXs ? "ok" : ""}">${best && best.gmean_us > 0 ? best.gmean_us.toFixed(2) + " us" : "—"}</div>
      <div class="m-sub">${best ? `L${best.level}·b${best.branch}·R${best.round} · ${esc(shortModel(best.model))}` : "Awaiting first pass"}</div>
    </div>
    <div class="metric">
      <div class="m-lbl">Throughput</div>
      <div class="m-val num">${best && best.throughput > 0 ? best.throughput.toFixed(1) + " " + unit : "—"}</div>
      <div class="m-sub">${xsUs > 0 && best && best.gmean_us > 0 ? `${(100 * xsUs / best.gmean_us).toFixed(1)}% of live xpu-serve` : (tunedUs > 0 && best ? `${(tunedUs / best.gmean_us).toFixed(1)}× vs ref_tuned` : "—")}</div>
    </div>
    <div class="metric">
      <div class="m-lbl">Live Baseline</div>
      <div class="m-val num">${xsUs > 0 ? xsUs.toFixed(2) + " us" : (tunedUs > 0 ? tunedUs.toFixed(2) + " us" : "—")}</div>
      <div class="m-sub">${xsUs > 0 ? `${(anc.xpu_serve_tp || 0).toFixed(1)} ${unit} · ref ${tunedUs.toFixed(1)} us` : "ref_tuned anchor"}</div>
    </div>
    <div class="metric">
      <div class="m-lbl">Compute &amp; Cost</div>
      <div class="m-val num ${t.status === "running" ? "clay" : ""}">$${(u.cost || 0).toFixed(2)}</div>
      <div class="m-sub">${fmtNum(u.totalTokens)} tok (${fmtNum(u.reasoning)} think) · ${((t.total_llm_seconds || 0) / 60).toFixed(1)}m</div>
    </div>
  `;

  document.getElementById("treeUpdated").textContent = t.updated_at ? `Updated ${t.updated_at}` : "";
  renderTree(t, xsUs, unit);
  renderChart(t, xsUs, tunedUs, unit);
  if (document.getElementById("drawer").classList.contains("open") && selectedNode) {
    renderDrawerContent();
  }
}

function renderTree(t, xsUs, unit) {
  const wrap = document.getElementById("treeFlow");
  const levels = t.levels || [];
  if (!levels.length) { wrap.innerHTML = `<div class="empty"><div class="big">No levels recorded yet</div></div>`; return; }

  const r0 = levels[0];
  let html = `
    <div class="root-card">
      <span class="r-k">Root (${esc(t.seed_from || "seed")})</span>
      <span class="r-v num">${esc(t.kernel || "")} · ${r0.root_us > 0 ? r0.root_us.toFixed(2) + " us" : "—"}</span>
    </div>
  `;

  for (const lv of levels) {
    const connOk = lv.level > 1 && levels[lv.level - 2] && levels[lv.level - 2].improved;
    html += `<div class="connector ${connOk ? "ok" : ""}"><div class="line"></div><div class="arrow">▼</div></div>`;

    let badge = "";
    if (lv.status === "running") {
      badge = `<span class="chip run pulse"><span class="d"></span>Running</span>`;
    } else if (lv.status === "pending") {
      badge = `<span class="chip line">Pending</span>`;
    } else if (lv.improved && lv.level_best) {
      badge = `<span class="chip ok"><span class="d"></span>New best ${lv.level_best.gmean_us.toFixed(2)} us → next root</span>`;
    } else {
      const kept = lv.tree_best_after_level ? lv.tree_best_after_level.gmean_us.toFixed(2) + " us" : "root";
      badge = `<span class="chip warn"><span class="d"></span>Kept ${kept}</span>`;
    }

    html += `<div class="level-card ${lv.status}">
      <div class="level-top">
        <span class="lvl-num">LEVEL ${lv.level}</span>
        <span class="lvl-root">Root <b>${esc(lv.root_label)}</b> ${lv.root_us > 0 ? `(${lv.root_us.toFixed(2)} us)` : ""}</span>
        <div class="lvl-end">${badge}</div>
      </div>
      <div class="branches">`;

    for (const br of (lv.branches || [])) {
      const isWinner = lv.level_best && lv.level_best.branch === br.branch && br.best_gmean_us > 0;
      const bCls = isWinner ? "winner" : (br.status === "running" ? "running" : "");
      let sCls = "mute", sTxt = "pending";
      if (br.best_gmean_us > 0) {
        sCls = (xsUs > 0 && br.best_gmean_us < xsUs) ? "ok" : "";
        sTxt = `${isWinner ? "★ " : ""}${br.best_gmean_us.toFixed(2)} us`;
      } else if (br.status === "running") { sCls = "run"; sTxt = "running…"; }
      else if (br.status === "done") { sCls = "bad"; sTxt = "failed"; }

      html += `<div class="branch ${bCls}">
        <div class="branch-h">
          <div class="branch-m"><span class="branch-idx">b${br.branch}</span>${esc(shortModel(br.model))}</div>
          <div class="branch-score num ${sCls}">${sTxt}</div>
        </div>
        <div class="branch-meta num">
          ${br.best_throughput > 0 ? `<span>${br.best_throughput.toFixed(1)} ${unit}</span>` : ""}
          ${br.total_tokens > 0 ? `<span>${fmtNum(br.total_tokens)} tok</span>` : ""}
          ${br.cost > 0 ? `<span>$${br.cost.toFixed(2)}</span>` : ""}
        </div>
        <div class="rounds">`;

      for (const r of (br.rounds || [])) {
        const isSel = selectedNode && selectedNode.level === lv.level && selectedNode.branch === br.branch && selectedNode.round === r.round;
        const isWinRnd = isWinner && br.best_round === r.round;
        let cls = "rbtn";
        let disabled = "";
        let valTxt = "—";
        if (r.status === "pass") {
          cls += (xsUs > 0 && r.gmean_us < xsUs) ? " ok" : " pass";
          if (isWinRnd) cls += " win";
          valTxt = `${r.gmean_us.toFixed(1)}us`;
        } else if (r.status === "fail") {
          cls += " fail"; valTxt = "fail";
        } else if (r.status === "running" || r.status === "evaluating") {
          cls += " run"; valTxt = r.status === "evaluating" ? "GPU…" : "LLM…";
        } else if (r.status === "completed_in_branch") {
          cls += " pass"; valTxt = "code ✓";
        } else {
          disabled = "disabled";
        }
        if (isSel) cls += " sel";
        html += `<button class="${cls}" ${disabled} onclick="openNode(${lv.level},${br.branch},${r.round})"><span class="rk">R${r.round}</span><span class="rv num">${valTxt}</span></button>`;
      }
      html += `</div></div>`;
    }
    html += `</div></div>`;
  }
  wrap.innerHTML = html;
}

function renderChart(t, xsUs, tunedUs, unit) {
  const card = document.getElementById("chartCard");
  const pts = [];
  let step = 0;
  for (const lv of (t.levels || [])) {
    for (const br of (lv.branches || [])) {
      for (const r of (br.rounds || [])) {
        if (["pending","running","evaluating","completed_in_branch"].includes(r.status)) continue;
        step++;
        pts.push({
          x: step, level: lv.level, branch: br.branch, round: r.round, model: br.model,
          ok: r.status === "pass" && r.gmean_us > 0, us: r.gmean_us || 0, tp: r.throughput || 0,
          color: SERIES_COLORS[(br.branch - 1) % SERIES_COLORS.length],
        });
      }
    }
  }
  const valid = pts.filter(p => p.ok);
  if (!valid.length) {
    card.innerHTML = `<div class="empty"><div class="big">Waiting for passing rounds</div>Latency frontier will appear after the first passing kernel.</div>`;
    return;
  }

  const W = 1040, H = 260, padL = 56, padR = 24, padT = 22, padB = 34;
  const ys = valid.map(p => p.us);
  if (xsUs > 0) ys.push(xsUs);
  const yMin = Math.max(0, Math.min(...ys) * 0.85);
  const yMax = Math.max(...ys) * 1.12;
  const xMax = Math.max(pts.length, 2);

  const sx = x => padL + ((x - 1) / Math.max(1, xMax - 1)) * (W - padL - padR);
  const sy = y => padT + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - padT - padB);

  let bestSoFar = Infinity, frontierD = "";
  for (const p of valid) {
    if (p.us < bestSoFar) bestSoFar = p.us;
    const px = sx(p.x).toFixed(1), py = sy(bestSoFar).toFixed(1);
    frontierD += frontierD ? ` L ${px} ${py}` : `M ${px} ${py}`;
  }

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yp = sy(yv).toFixed(1);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="var(--line)" stroke-width="1"/>`;
    grid += `<text x="${padL-10}" y="${+yp+4}" fill="var(--mute)" font-size="11" text-anchor="end" font-family="var(--mono)">${yv.toFixed(0)}us</text>`;
  }

  let refs = "";
  if (xsUs > 0 && xsUs >= yMin && xsUs <= yMax) {
    const yp = sy(xsUs).toFixed(1);
    refs += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="var(--run)" stroke-dasharray="5,4" stroke-width="1.4"/>`;
    refs += `<text x="${W-padR}" y="${+yp-6}" fill="var(--run)" font-size="11" text-anchor="end" font-family="var(--mono)">Live xpu-serve · ${xsUs.toFixed(2)} us</text>`;
  }

  let dots = "";
  for (const p of pts) {
    const cx = sx(p.x).toFixed(1);
    if (p.ok) {
      const cy = sy(p.us).toFixed(1);
      dots += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${p.color}" stroke="var(--card)" stroke-width="2" style="cursor:pointer" onclick="openNode(${p.level},${p.branch},${p.round})"><title>L${p.level}·b${p.branch}·R${p.round} (${shortModel(p.model)}): ${p.us.toFixed(2)} us (${p.tp.toFixed(1)} ${unit})</title></circle>`;
    } else {
      const cy = (H - padB - 6).toFixed(1);
      dots += `<text x="${cx}" y="${cy}" fill="var(--bad)" font-size="12" text-anchor="middle" style="cursor:pointer" onclick="openNode(${p.level},${p.branch},${p.round})"><title>L${p.level}·b${p.branch}·R${p.round} FAIL</title>×</text>`;
    }
  }

  document.getElementById("chartLegend").innerHTML = (t.models || [])
    .map((m, i) => `<span class="legend-dot"><i style="background:${SERIES_COLORS[i % SERIES_COLORS.length]}"></i>b${i+1} ${esc(shortModel(m))}</span>`)
    .join("");

  card.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}">
    ${grid}${refs}
    <path d="${frontierD}" fill="none" stroke="var(--ok-bar)" stroke-width="2.4" stroke-linejoin="round"/>
    ${dots}
    <text x="${W/2}" y="${H-6}" fill="var(--mute)" font-size="11" text-anchor="middle" font-family="var(--mono)">Round step across tree levels (click any point to inspect)</text>
  </svg>`;
}

function openNode(level, branch, round) {
  selectedNode = { level, branch, round };
  renderTree(currentTree, (currentTree.anchors || {}).xpu_serve_us || 0, (currentTree.anchors || {}).metric_unit || "GB/s");
  document.getElementById("scrim").classList.add("open");
  document.getElementById("drawer").classList.add("open");
  renderDrawerContent();
}

async function renderDrawerContent() {
  if (!currentTree || !selectedNode) return;
  const lv = (currentTree.levels || []).find(l => l.level === selectedNode.level);
  const br = lv && (lv.branches || []).find(b => b.branch === selectedNode.branch);
  const r = br && (br.rounds || []).find(x => x.round === selectedNode.round);
  if (!r) return;

  const anc = currentTree.anchors || {};
  const unit = anc.metric_unit || "GB/s";
  const xsMap = anc.xpu_serve_shapes || {};
  const tok = r.tokens || {};

  document.getElementById("drawerKicker").textContent = `LEVEL ${lv.level} · BRANCH ${br.branch} · ROUND ${r.round}`;
  document.getElementById("drawerTitle").textContent = `${shortModel(br.model)} — ${r.gmean_us > 0 ? r.gmean_us.toFixed(2) + " us" : r.status.toUpperCase()}`;
  document.getElementById("drawerSub").innerHTML = `
    ${r.throughput > 0 ? `<span><b>${r.throughput.toFixed(1)} ${unit}</b> (${r.pct_hw_peak.toFixed(1)}% peak)</span>` : ""}
    <span>${fmtNum(tok.total)} tok (${fmtNum(tok.reasoning)} think)</span>
    <span>$${(r.cost || 0).toFixed(3)}</span>
    <span>${(r.llm_seconds || 0).toFixed(0)}s</span>
  `;

  let body = "";
  if (r.error_short) {
    body += `<div class="err-banner">${esc(r.error_short)}</div>`;
  }
  if (r.per_shape && r.per_shape.length) {
    body += `<div><div class="kick" style="margin-bottom:8px">Per-shape profile</div>
      <div class="card" style="overflow:hidden"><table class="tbl"><thead><tr>
        <th>Shape</th><th>Dims</th><th>Time (us)</th><th>${unit}</th><th>% Peak</th><th>Live XS</th><th>vs Live</th>
      </tr></thead><tbody>`;
    for (const s of r.per_shape) {
      const x = xsMap[s.tag];
      const xUs = x ? x.us : 0;
      const ratio = (xUs > 0 && s.us > 0) ? (100 * xUs / s.us) : 0;
      const cls = ratio >= 100 ? "ok" : (ratio > 0 ? "bad" : "");
      body += `<tr>
        <td>${esc(s.tag)}</td><td>${esc(s.desc)}</td>
        <td class="num"><b>${s.us.toFixed(2)}</b></td><td class="num">${s.throughput.toFixed(1)}</td>
        <td class="num">${s.pct_hw_peak.toFixed(1)}%</td>
        <td class="num">${xUs > 0 ? xUs.toFixed(2) : "—"}</td>
        <td class="num ${cls}">${ratio > 0 ? ratio.toFixed(1) + "%" : "—"}</td>
      </tr>`;
    }
    body += `</tbody></table></div></div>`;
  }

  lastCodeText = "";
  if (r.cpp_path) {
    body += `<div>
      <div class="code-hdr">
        <span class="kick">Candidate SYCL C++ · <span class="mono" style="text-transform:none">${esc(r.cpp_path)}</span></span>
        <button id="copyCodeBtn" class="btn sm" onclick="copyCode()">Copy C++</button>
      </div>
      <pre class="code" id="codePre">Loading source…</pre>
    </div>`;
  } else {
    body += `<div class="empty">No C++ artifact saved for this round.</div>`;
  }

  document.getElementById("drawerBody").innerHTML = body;
  if (r.cpp_path) {
    const resp = await fetch("/api/code?path=" + encodeURIComponent(r.cpp_path));
    if (resp.ok) {
      lastCodeText = await resp.text();
      const pre = document.getElementById("codePre");
      if (pre) pre.textContent = lastCodeText;
    }
  }
}

async function refreshAll() {
  await fetchRuns();
  await fetchTree();
}
refreshAll();
setInterval(() => { if (autoRefresh) refreshAll(); }, 3000);
</script>
</body>
</html>
"""


def _make_handler(active_run_id: str | None = None):
    class KernelLabUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            # Silence per-poll HTTP access logs so terminal output stays clean.
            pass

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: dict, status: int = HTTPStatus.OK):
            self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send_bytes(UI_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/runs":
                summaries, _ = _discover_all_runs(active_run_id=active_run_id)
                self._send_json({"runs": summaries, "active_run_id": active_run_id})
                return
            if path.startswith("/api/tree/"):
                rid = unquote(path[len("/api/tree/"):]).strip("/")
                _, details = _discover_all_runs(active_run_id=active_run_id)
                if rid not in details:
                    self._send_json({"error": f"Unknown run `{rid}`"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(details[rid])
                return
            if path == "/api/code":
                qs = parse_qs(parsed.query)
                rel = (qs.get("path") or [""])[0]
                text, err = _safe_read_code(rel)
                if text is None:
                    self._send_json({"error": err}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(text.encode("utf-8"), "text/plain; charset=utf-8")
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return KernelLabUIHandler


def start_ui_server(
    host: str = DEFAULT_UI_HOST,
    port: int = DEFAULT_UI_PORT,
    active_run_id: str | None = None,
    blocking: bool = False,
) -> ThreadingHTTPServer:
    """Start the Kernel Lab Web UI HTTP server (daemon thread when blocking=False)."""
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, int(port)), _make_handler(active_run_id=active_run_id))
    actual_port = server.server_address[1]
    urls = []
    if host in ("0.0.0.0", "::"):
        lan = detect_lan_ip()
        urls.append(f"http://{lan}:{actual_port}/")
        urls.append(f"http://127.0.0.1:{actual_port}/")
    else:
        urls.append(f"http://{host}:{actual_port}/")

    print("\n" + "=" * 78, flush=True)
    print(f"[Kernel Lab UI] Tree Explorer live at: {'  |  '.join(urls)}", flush=True)
    if active_run_id:
        print(f"[Kernel Lab UI] Tracking active run: {active_run_id}", flush=True)
    print("=" * 78 + "\n", flush=True)

    if blocking:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[Kernel Lab UI] Stopped.")
        finally:
            server.server_close()
        return server

    t = threading.Thread(target=server.serve_forever, name="kernel-lab-ui", daemon=True)
    t.start()
    return server

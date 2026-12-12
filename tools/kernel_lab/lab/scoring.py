"""Pure deterministic scoring, SOTA ceiling scanning, and champion tracking."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from .config import CHAMPIONS_DIR, KERNELS_DIR, RUNS_DIR, RUNS_SUMMARY_FILE, discover_kernels


def gmean(vals) -> float:
    if not vals or any(v <= 0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def shape_throughput(s: dict) -> float:
    if "throughput" in s and s["throughput"] is not None:
        return float(s["throughput"])
    return float(s.get("effective_gbs", 0.0) or 0.0)


def shape_desc(s: dict) -> str:
    if s.get("desc"):
        return str(s["desc"])
    if "rows" in s and "hidden" in s:
        return f"{s['rows']} x {s['hidden']}"
    return s.get("tag", "")


def shape_max_abs(s: dict) -> float:
    if "max_abs" in s and s["max_abs"] is not None:
        return float(s["max_abs"])
    return max(float(s.get("max_abs_norm", 0.0) or 0.0), float(s.get("max_abs_resid", 0.0) or 0.0))


def shape_max_rel(s: dict) -> float:
    if "max_rel" in s and s["max_rel"] is not None:
        return float(s["max_rel"])
    return float(s.get("max_rel_norm", 0.0) or 0.0)


def extract_timed_gmean(eval_res: dict) -> tuple[float, float, float]:
    """Return (gmean_us, gmean_throughput, max_jitter_pct) from raw eval payload."""
    if not eval_res or not eval_res.get("compile_ok") or not eval_res.get("all_correct"):
        return 0.0, 0.0, 0.0
    timed = [s for s in eval_res.get("shapes", []) if s.get("timed")]
    if not timed:
        return 0.0, 0.0, 0.0
    gm_us = gmean([float(s["us"]) for s in timed])
    tputs = [shape_throughput(s) for s in timed]
    gm_tp = gmean(tputs) if all(v > 0 for v in tputs) else 0.0
    max_jit = max((float(s.get("jitter_pct", 0.0) or 0.0) for s in timed), default=0.0)
    return gm_us, gm_tp, max_jit


def compute_normalized_score(cand_us: float, naive_us: float, ceiling_us: float, cap: bool = True) -> float:
    """Deterministic score purely from raw latencies (us):
      - Fail: 0.00
      - Correct, slower than ref_naive (cand_us > naive_us): 10 + 10 * (naive_us / cand_us) in (10, 20)
      - Correct, equal to ref_naive: 20.00
      - Correct, faster than ref_naive: 20 + 80 * ln(naive_us / cand_us) / ln(naive_us / ceiling_us)
        - cap=True  -> [20, 100] (SOTA-normalized leaderboard score; ceiling = min(ref_tuned, best_cand))
        - cap=False -> uncapped (anchor score vs ref_tuned; >100 flags a kernel beating ref_tuned!)
    """
    if cand_us <= 0.0 or naive_us <= 0.0 or ceiling_us <= 0.0:
        return 0.0
    if cand_us > naive_us:
        return round(10.0 + 10.0 * (naive_us / cand_us), 2)
    if naive_us > ceiling_us * 1.0001:
        frac = math.log(naive_us / cand_us) / math.log(naive_us / ceiling_us)
        frac = min(1.0, max(0.0, frac)) if cap else max(0.0, frac)
        return round(20.0 + 80.0 * frac, 2)
    ratio = ceiling_us / cand_us
    if cap:
        ratio = min(1.0, max(0.0, ratio))
    return round(20.0 + 80.0 * ratio, 2)


def get_anchor_gmeans(anchors: dict) -> tuple[float, float, float, float]:
    naive_us = float(anchors.get("naive_gmean_us", 0.0) or 0.0)
    tuned_us = float(anchors.get("tuned_gmean_us", 0.0) or 0.0)
    naive_tp = float(anchors.get("naive_gmean_throughput", anchors.get("naive_gmean_gbs", 0.0)) or 0.0)
    tuned_tp = float(anchors.get("tuned_gmean_throughput", anchors.get("tuned_gmean_gbs", 0.0)) or 0.0)
    return naive_us, tuned_us, naive_tp, tuned_tp


def get_live_xpu_serve_gmean(anchors: dict) -> tuple[float, float]:
    xs_us = float(anchors.get("xpu_serve_gmean_us", 0.0) or 0.0)
    xs_tp = float(anchors.get("xpu_serve_gmean_throughput", 0.0) or 0.0)
    return xs_us, xs_tp


def compute_score(
    eval_res: dict,
    anchors: dict,
    spec: dict,
    dev_profile: dict,
    sota_us: float | None = None,
) -> dict:
    metric_unit = spec.get("metric_unit", "GB/s")
    peak_hw = float(dev_profile.get(spec.get("peak_field", "peak_gbs"), 0.0) or 0.0)
    naive_us, tuned_us, _, _ = get_anchor_gmeans(anchors)
    xs_us, _ = get_live_xpu_serve_gmean(anchors)
    ceiling_us = min(tuned_us, sota_us) if (sota_us and sota_us > 0) else tuned_us

    if not eval_res or not eval_res.get("compile_ok") or not eval_res.get("all_correct"):
        return {
            "score": 0.0,
            "anchor_score": 0.0,
            "sota_score": 0.0,
            "ceiling_us": round(ceiling_us, 3),
            "beats_ref": False,
            "beats_xpu_serve": False,
            "gmean_us": 0.0,
            "gmean_throughput": 0.0,
            "gmean_gbs": 0.0,
            "metric_unit": metric_unit,
            "pct_hw_peak": 0.0,
            "speedup_vs_naive": 0.0,
            "ratio_vs_ref": 0.0,
            "ratio_vs_xpu_serve": 0.0,
            "ratio_vs_sota": 0.0,
            "max_jitter_pct": 0.0,
            "per_shape": [],
        }

    timed = [s for s in eval_res.get("shapes", []) if s.get("timed")]
    naive_by_tag = {s["tag"]: s for s in anchors["naive"]["shapes"] if s.get("timed")}
    ref_by_tag = {s["tag"]: s for s in anchors["tuned"]["shapes"] if s.get("timed")}
    xs_by_tag = {
        s["tag"]: s
        for s in (anchors.get("xpu_serve") or {}).get("shapes", [])
        if s.get("timed")
    }

    gm_cand, gm_tp, max_jit = extract_timed_gmean(eval_res)
    matched_naive_us = [float(naive_by_tag[s["tag"]]["us"]) for s in timed if s["tag"] in naive_by_tag]
    matched_ref_us = [float(ref_by_tag[s["tag"]]["us"]) for s in timed if s["tag"] in ref_by_tag]
    matched_xs_us = [float(xs_by_tag[s["tag"]]["us"]) for s in timed if s["tag"] in xs_by_tag]

    gm_naive = gmean(matched_naive_us) if matched_naive_us else naive_us
    gm_ref = gmean(matched_ref_us) if matched_ref_us else tuned_us
    gm_xs = gmean(matched_xs_us) if matched_xs_us else xs_us
    eff_ceiling = min(gm_ref, sota_us) if (sota_us and sota_us > 0) else gm_ref

    sp_naive = gm_naive / gm_cand if gm_cand > 0 else 0.0
    ratio_ref = gm_ref / gm_cand if gm_cand > 0 else 0.0
    ratio_xs = gm_xs / gm_cand if (gm_cand > 0 and gm_xs > 0) else 0.0
    ratio_sota = eff_ceiling / gm_cand if gm_cand > 0 else 0.0

    anchor_score = compute_normalized_score(gm_cand, gm_naive, gm_ref, cap=False)
    sota_score = compute_normalized_score(gm_cand, gm_naive, eff_ceiling, cap=True)
    pct_hw = (100.0 * gm_tp / peak_hw) if (peak_hw > 0 and gm_tp > 0) else 0.0

    per_shape = []
    for s in timed:
        tag = s["tag"]
        c_us = float(s["us"])
        c_tp = shape_throughput(s)
        n_us = float(naive_by_tag[tag]["us"]) if tag in naive_by_tag else 0.0
        r_us = float(ref_by_tag[tag]["us"]) if tag in ref_by_tag else 0.0
        x_us = float(xs_by_tag[tag]["us"]) if tag in xs_by_tag else 0.0
        per_shape.append({
            "tag": tag,
            "desc": shape_desc(s),
            "us": round(c_us, 3),
            "jitter_pct": round(float(s.get("jitter_pct", 0.0) or 0.0), 2),
            "throughput": round(c_tp, 2),
            "pct_hw_peak": round(100.0 * c_tp / peak_hw, 1) if (peak_hw > 0 and c_tp > 0) else 0.0,
            "naive_us": round(n_us, 3),
            "ref_us": round(r_us, 3),
            "xpu_serve_us": round(x_us, 3),
            "speedup_vs_naive": round(n_us / c_us, 2) if (c_us > 0 and n_us > 0) else 0.0,
            "pct_of_ref": round(100.0 * r_us / c_us, 1) if (c_us > 0 and r_us > 0) else 0.0,
            "pct_of_xpu_serve": round(100.0 * x_us / c_us, 1) if (c_us > 0 and x_us > 0) else 0.0,
            "max_abs": shape_max_abs(s),
            "max_rel": shape_max_rel(s),
        })

    return {
        "score": sota_score,
        "anchor_score": anchor_score,
        "sota_score": sota_score,
        "ceiling_us": round(eff_ceiling, 3),
        "beats_ref": gm_cand < gm_ref,
        "beats_xpu_serve": (gm_xs > 0 and gm_cand < gm_xs),
        "gmean_us": round(gm_cand, 3),
        "gmean_throughput": round(gm_tp, 2),
        "gmean_gbs": round(gm_tp, 2) if spec.get("metric_kind") == "gbs" else 0.0,
        "metric_unit": metric_unit,
        "pct_hw_peak": round(pct_hw, 1),
        "speedup_vs_naive": round(sp_naive, 2),
        "ratio_vs_ref": round(ratio_ref, 3),
        "ratio_vs_xpu_serve": round(ratio_xs, 3),
        "ratio_vs_sota": round(ratio_sota, 3),
        "max_jitter_pct": round(max_jit, 2),
        "per_shape": per_shape,
    }


def load_all_track_a_records() -> dict[str, dict]:
    """Merge committed runs_summary.json with any local gitignored results/runs/*/result.json."""
    records: dict[str, dict] = {}
    if RUNS_SUMMARY_FILE.exists():
        try:
            records.update(json.loads(RUNS_SUMMARY_FILE.read_text()))
        except Exception:
            pass
    if RUNS_DIR.exists():
        for rjson in sorted(RUNS_DIR.glob("*/result.json")):
            try:
                data = json.loads(rjson.read_text())
            except Exception:
                continue
            if data.get("track", "A") != "A":
                continue
            rid = data.get("run_id", rjson.parent.name)
            ev = data.get("eval", {})
            compact_ev = {
                "device": ev.get("device", ""),
                "stage": ev.get("stage", ""),
                "compile_ok": bool(ev.get("compile_ok", False)),
                "all_correct": bool(ev.get("all_correct", False)),
                "shapes": ev.get("shapes", []),
            }
            if ev.get("error"):
                compact_ev["error"] = str(ev["error"])[:400]
            records[rid] = {
                "schema_version": data.get("schema_version", 2),
                "track": "A",
                "run_id": rid,
                "timestamp": data.get("timestamp", ""),
                "device_profile": data.get("device_profile") or data.get("host") or "arc-pro-b60",
                "kernel": data.get("kernel"),
                "level": data.get("level", 1),
                "model": data.get("model", "unknown"),
                "model_resolved": data.get("model_resolved"),
                "attempts_used": data.get("attempts_used", 1),
                "max_attempts": data.get("max_attempts", 2),
                "retry_triggered": bool(data.get("retry_triggered", False)),
                "total_llm_seconds": data.get("total_llm_seconds", 0.0),
                "cost": float((data.get("total_usage") or {}).get("cost", 0.0) or 0.0),
                "eval": compact_ev,
            }
    return records


def save_track_a_summary(records: dict[str, dict]):
    RUNS_SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUNS_SUMMARY_FILE.write_text(json.dumps(records, indent=2) + "\n")


def scan_sota_ceilings() -> dict[str, dict]:
    """Find fastest valid Track A latency per kernel across anchors + all Track A runs."""
    ceilings: dict[str, dict] = {}
    for spec in discover_kernels():
        kid = spec["id"]
        ap = KERNELS_DIR / kid / "anchors.json"
        if not ap.exists():
            continue
        anc = json.loads(ap.read_text())
        _, tuned_us, _, tuned_tp = get_anchor_gmeans(anc)
        xs_us, xs_tp = get_live_xpu_serve_gmean(anc)
        ceilings[kid] = {
            "best_us": tuned_us,
            "best_throughput": tuned_tp,
            "best_source": "ref_tuned",
            "ref_tuned_us": tuned_us,
            "xpu_serve_us": xs_us,
            "xpu_serve_throughput": xs_tp,
        }

    for data in load_all_track_a_records().values():
        kid = data.get("kernel")
        if not kid or kid not in ceilings:
            continue
        gm_us, gm_tp, _ = extract_timed_gmean(data.get("eval", {}))
        if gm_us > 0 and gm_us < ceilings[kid]["best_us"]:
            ceilings[kid]["best_us"] = gm_us
            ceilings[kid]["best_throughput"] = gm_tp
            ceilings[kid]["best_source"] = f"{data.get('model')} ({data.get('run_id')})"
    return ceilings


def load_champion(kid: str) -> dict | None:
    cjson = CHAMPIONS_DIR / kid / "champion.json"
    if not cjson.exists():
        return None
    try:
        return json.loads(cjson.read_text())
    except Exception:
        return None


def maybe_promote_champion(
    kid: str,
    track: str,
    run_id: str,
    model: str,
    timestamp: str,
    eval_res: dict,
    candidate_cpp: Path,
    scorecard_md: str,
    trajectory: list[dict] | None = None,
    anchors: dict | None = None,
    spec: dict | None = None,
) -> tuple[bool, float]:
    """Promote candidate into committed results/champions/<kid>/ if strictly faster than current champion."""
    gm_us, _, _ = extract_timed_gmean(eval_res)
    if gm_us <= 0 or not candidate_cpp.exists():
        return False, 0.0
    cur = load_champion(kid)
    if cur and float(cur.get("gmean_us", 1e18)) <= gm_us:
        return False, float(cur.get("gmean_us", 0.0))

    cdir = CHAMPIONS_DIR / kid
    cdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate_cpp, cdir / "best_candidate.cpp")
    compact_ev = {
        "device": eval_res.get("device", ""),
        "stage": eval_res.get("stage", "done"),
        "compile_ok": True,
        "all_correct": True,
        "shapes": eval_res.get("shapes", []),
    }
    meta = {
        "kernel": kid,
        "track": track,
        "run_id": run_id,
        "model": model,
        "timestamp": timestamp,
        "gmean_us": round(gm_us, 3),
        "eval": compact_ev,
    }
    if trajectory:
        meta["round_trajectory"] = trajectory
    (cdir / "champion.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Render autoresearch-style progress.png and embed it at the top of scorecard.md
    final_md = scorecard_md
    try:
        from .plotting import ensure_progress_image_in_md, render_champion_progress

        png = render_champion_progress(
            kid, meta, trajectory=trajectory, scorecard_text=scorecard_md, anchors=anchors, spec=spec
        )
        if png is not None:
            final_md = ensure_progress_image_in_md(scorecard_md)
    except Exception as exc:
        print(f"[champion] Warning: failed to render progress chart for {kid}: {exc}")

    (cdir / "scorecard.md").write_text(final_md)
    return True, gm_us

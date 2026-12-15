"""Karpathy-autoresearch-style optimization progress charts for Kernel Lab champions."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .config import CHAMPIONS_DIR, KERNELS_DIR, TRACK_B_SUMMARY_FILE, discover_kernels, load_kernel_spec
from .scoring import (
    extract_timed_gmean,
    get_anchor_gmeans,
    get_live_xpu_serve_gmean,
    load_all_track_a_records,
    load_champion,
)

PROGRESS_IMG_NAME = "progress.png"
PROGRESS_MD_LINE = f"![Optimization Progress]({PROGRESS_IMG_NAME})"


def _short_model(model: str) -> str:
    """Compact model label for diagonal annotations (drop provider prefix if long)."""
    if "/" in model:
        model = model.split("/", 1)[1]
    model = model.replace("claude-", "").replace("gemini-", "gem-")
    return model[:28]


def ensure_progress_image_in_md(md_text: str, img_name: str = PROGRESS_IMG_NAME) -> str:
    """Insert `![Optimization Progress](progress.png)` right below the H1 heading (idempotent)."""
    marker = f"![Optimization Progress]({img_name})"
    if marker in md_text:
        return md_text
    lines = md_text.splitlines()
    if lines and lines[0].startswith("# "):
        out = [lines[0], "", marker, ""] + lines[1:]
        return "\n".join(out) + ("\n" if md_text.endswith("\n") else "")
    return f"{marker}\n\n{md_text}"


def _parse_track_b_rounds_from_scorecard(scorecard_text: str) -> list[dict]:
    """Parse `## Optimization Trajectory` markdown table as fallback for older champions."""
    pts: list[dict] = []
    # | Round | Compile | Correct | gmean (us) | Throughput (...) | % of Ref | ...
    pat = re.compile(
        r"^\|\s*(\d+)\s*\|\s*(PASS|FAIL)\s*\|\s*(PASS|FAIL)\s*\|\s*([^|]+)\|\s*([^|]+)\|",
        re.M,
    )
    for m in pat.finditer(scorecard_text):
        rnd = int(m.group(1))
        comp_ok = m.group(2) == "PASS"
        corr_ok = m.group(3) == "PASS"
        us_s = m.group(4).strip()
        tp_s = m.group(5).strip()
        try:
            us = float(us_s) if corr_ok else 0.0
        except ValueError:
            us = 0.0
        try:
            tp = float(tp_s) if corr_ok else 0.0
        except ValueError:
            tp = 0.0
        pts.append({
            "x": rnd,
            "ok": corr_ok and us > 0,
            "compile_ok": comp_ok,
            "us": us,
            "tp": tp,
            "label": f"R{rnd}",
        })
    return pts


def collect_champion_points(
    kid: str,
    champ_meta: dict,
    trajectory: list[dict] | None = None,
    scorecard_text: str | None = None,
) -> tuple[list[dict], str]:
    """Collect ordered round/experiment points and x-axis label for a champion."""
    track = champ_meta.get("track", "A")
    run_id = champ_meta.get("run_id", "")

    if track == "B":
        raw_traj = trajectory or champ_meta.get("round_trajectory")
        if not raw_traj and TRACK_B_SUMMARY_FILE.exists():
            try:
                tb = json.loads(TRACK_B_SUMMARY_FILE.read_text())
                for entry in tb:
                    if entry.get("run_id") == run_id and entry.get("round_trajectory"):
                        raw_traj = entry["round_trajectory"]
                        break
            except Exception:
                pass
        if raw_traj:
            pts = []
            for r in raw_traj:
                rnd = int(r.get("round", len(pts) + 1))
                ok = bool(r.get("all_correct")) and float(r.get("gmean_us", 0.0) or 0.0) > 0
                pts.append({
                    "x": rnd,
                    "ok": ok,
                    "compile_ok": bool(r.get("compile_ok", ok)),
                    "us": float(r.get("gmean_us", 0.0) or 0.0) if ok else 0.0,
                    "tp": float(r.get("throughput", 0.0) or 0.0) if ok else 0.0,
                    "label": str(r.get("label") or f"R{rnd}"),
                })
            if pts:
                return pts, "Round #"

        # Fallback: parse trajectory table directly from scorecard.md
        if scorecard_text is None:
            sp = CHAMPIONS_DIR / kid / "scorecard.md"
            if sp.exists():
                scorecard_text = sp.read_text()
        if scorecard_text:
            pts = _parse_track_b_rounds_from_scorecard(scorecard_text)
            if pts:
                return pts, "Round #"

    # Track A (or fallback): chronological experiments for this kernel from runs_summary.json
    records = load_all_track_a_records()
    k_runs = [r for r in records.values() if r.get("kernel") == kid]
    k_runs.sort(key=lambda r: (r.get("timestamp", ""), r.get("run_id", "")))
    pts = []
    for idx, r in enumerate(k_runs, 1):
        ev = r.get("eval") or {}
        gm_us, gm_tp, _ = extract_timed_gmean(ev)
        ok = bool(ev.get("all_correct")) and gm_us > 0
        pts.append({
            "x": idx,
            "ok": ok,
            "compile_ok": bool(ev.get("compile_ok", ok)),
            "us": float(gm_us) if ok else 0.0,
            "tp": float(gm_tp) if ok else 0.0,
            "label": _short_model(r.get("model", f"Run {idx}")),
        })
    if not pts and float(champ_meta.get("gmean_us", 0.0) or 0.0) > 0:
        gm_us, gm_tp, _ = extract_timed_gmean(champ_meta.get("eval", {}))
        pts = [{
            "x": 1,
            "ok": True,
            "compile_ok": True,
            "us": float(champ_meta["gmean_us"]),
            "tp": float(gm_tp),
            "label": _short_model(champ_meta.get("model", "Champion")),
        }]
    return pts, "Experiment #"


def plot_progress_chart(
    out_png: Path,
    kernel_id: str,
    spec: dict,
    anchors: dict,
    points: list[dict],
    model: str,
    track: str = "B",
    xlabel: str = "Round #",
) -> bool:
    """Render an autoresearch-style optimization progress PNG with dotted baseline."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_klab")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except Exception as exc:
        print(f"[plotting] Warning: matplotlib unavailable ({exc}); skipping {out_png.name}")
        return False

    if not points:
        return False

    _, tuned_us, _, _ = get_anchor_gmeans(anchors)
    xs_us, _ = get_live_xpu_serve_gmean(anchors)
    if xs_us > 0:
        baseline_us = xs_us
        baseline_short = "Live xpu-serve"
    else:
        baseline_us = tuned_us
        baseline_short = "Tuned Ref"
    unit = spec.get("metric_unit", "GB/s")

    # Classify points into Kept (strictly improving running best), Discarded, Failed
    kept: list[dict] = []
    discarded: list[dict] = []
    failed: list[dict] = []
    running_best = float("inf")

    for p in points:
        if not p.get("ok") or p.get("us", 0.0) <= 0:
            failed.append(p)
            continue
        if p["us"] < running_best:
            running_best = p["us"]
            kept.append(p)
        else:
            discarded.append(p)

    if not kept:
        return False

    best_pt = kept[-1]
    best_us = best_pt["us"]
    best_tp = best_pt.get("tp", 0.0)
    x_min = min(p["x"] for p in points)
    x_max = max(p["x"] for p in points)

    # Compute sensible Y range, clipping extreme >6x outliers so the main curve stays clear
    core_vals = [p["us"] for p in kept]
    if baseline_us > 0:
        core_vals.append(baseline_us)
    core_hi = max(core_vals)
    core_lo = min(core_vals)
    outlier_cap = max(core_hi * 4.5, best_us * 6.0)

    inlier_disc = [p["us"] for p in discarded if p["us"] <= outlier_cap]
    visible_vals = core_vals + inlier_disc
    y_data_lo = min(visible_vals)
    y_data_hi = max(visible_vals)
    y_span = max(y_data_hi - y_data_lo, y_data_lo * 0.25, 1.0)

    y_lo = max(0.0, y_data_lo - 0.14 * y_span)
    y_fail = y_data_hi + 0.25 * y_span
    y_hi = y_data_hi + (0.36 if failed else 0.30) * y_span

    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, color="#E5E7EB", linewidth=0.75, alpha=0.9, zorder=0)
    for sp in ax.spines.values():
        sp.set_color("#374151")
        sp.set_linewidth(0.9)

    # Dotted baseline reference line
    if baseline_us > 0:
        ax.axhline(
            baseline_us,
            color="#B45309",
            linestyle=":",
            linewidth=2.1,
            alpha=0.92,
            zorder=2,
            label=f"Baseline ({baseline_short}: {baseline_us:.2f} us)",
        )

    # Discarded valid points (with outlier cap triangles if any)
    disc_in = [p for p in discarded if p["us"] <= outlier_cap]
    disc_out = [p for p in discarded if p["us"] > outlier_cap]
    if disc_in:
        ax.scatter(
            [p["x"] for p in disc_in],
            [p["us"] for p in disc_in],
            color="#9CA3AF",
            s=32,
            alpha=0.60,
            edgecolors="none",
            zorder=3,
            label="Discarded",
        )
    if disc_out:
        ax.scatter(
            [p["x"] for p in disc_out],
            [y_fail * 0.985 for _ in disc_out],
            marker="^",
            color="#9CA3AF",
            s=42,
            alpha=0.75,
            zorder=3,
            label="Discarded (clipped)" if not disc_in else None,
        )
        for p in disc_out:
            ax.annotate(
                f"{p['us']:.0f} us",
                (p["x"], y_fail * 0.985),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=7.5,
                color="#6B7280",
            )

    # Failed rounds (compile / verify) pinned cleanly at top band
    if failed:
        ax.scatter(
            [p["x"] for p in failed],
            [y_fail for _ in failed],
            marker="x",
            color="#DC2626",
            s=52,
            linewidths=1.8,
            alpha=0.85,
            zorder=4,
            label="Failed (compile/verify)",
        )
        if track == "B" and len(failed) <= 4:
            for p in failed:
                ax.annotate(
                    f"{p['label']}: FAIL",
                    (p["x"], y_fail),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=7.8,
                    color="#B91C1C",
                )

    # Running-best step frontier line (extends flat to x_max like autoresearch/progress.png)
    step_x = [p["x"] for p in kept]
    step_y = [p["us"] for p in kept]
    if step_x[-1] < x_max:
        step_x.append(x_max)
        step_y.append(step_y[-1])
    if len(step_x) >= 2:
        ax.step(
            step_x,
            step_y,
            where="post",
            color="#2BB673",
            linewidth=2.3,
            alpha=0.90,
            zorder=4,
            label="Running best",
        )

    # Kept improvement circles
    ax.scatter(
        [p["x"] for p in kept],
        [p["us"] for p in kept],
        color="#22C55E",
        edgecolors="#14532D",
        linewidths=1.2,
        s=74,
        zorder=5,
        label="Kept",
    )

    # Diagonal green annotations on kept improvements
    for idx, p in enumerate(kept):
        is_final = idx == len(kept) - 1
        tp_part = f", {p['tp']:.1f} {unit}" if p.get("tp", 0.0) > 0 else ""
        if is_final and baseline_us > 0:
            ratio = baseline_us / p["us"]
            txt = f"{p['label']}: {p['us']:.2f} us ({ratio:.2f}x vs base{tp_part})"
        else:
            txt = f"{p['label']}: {p['us']:.2f} us{tp_part}"

        # Gentle anti-collision vertical offset if adjacent kept points have very similar Y
        dy = 7
        if idx > 0 and abs(p["x"] - kept[idx - 1]["x"]) <= 1 and abs(p["us"] - kept[idx - 1]["us"]) < 0.06 * y_span:
            dy = -16 if (idx % 2 == 1) else 10
        ax.annotate(
            txt,
            (p["x"], p["us"]),
            xytext=(6, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="semibold" if is_final else "normal",
            color="#14532D" if is_final else "#166534",
            rotation=22 if len(points) >= 3 else 0,
            ha="left",
            va="bottom",
            zorder=6,
        )

    # Inline baseline label at left edge (above or below line depending on clearance)
    if baseline_us > 0:
        x_pad_left = max(0.35, 0.08 * max(1, x_max - x_min))
        ax.text(
            x_min - x_pad_left * 0.7,
            baseline_us + 0.018 * y_span,
            f"baseline: {baseline_us:.2f} us ({baseline_short})",
            fontsize=8.5,
            color="#92400E",
            ha="left",
            va="bottom",
            zorder=3,
        )

    # Axes bounds, integer x-ticks (strictly within actual experiment/round range), titles
    x_span = max(1, x_max - x_min)
    x_pad_l = max(0.45, 0.08 * x_span)
    x_pad_r = max(1.15, 0.28 * x_span)
    ax.set_xlim(x_min - x_pad_l, x_max + x_pad_r)
    ax.set_ylim(y_lo, y_hi)
    if x_span <= 15:
        ax.set_xticks(list(range(x_min, x_max + 1)))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.set_xlabel(xlabel, fontsize=11.5, fontweight="medium", color="#111827", labelpad=8)
    ax.set_ylabel("Geometric Mean Latency (us, lower is better)", fontsize=11.5, fontweight="medium", color="#111827", labelpad=8)
    ax.tick_params(axis="both", labelsize=10, colors="#1F2937")

    n_total = len(points)
    n_kept = len(kept)
    unit_word = "Rounds" if track == "B" else "Experiments"
    title = f"Kernel Lab Progress — {kernel_id}: {n_total} {unit_word}, {n_kept} Kept"
    if baseline_us > 0:
        pct = 100.0 * baseline_us / best_us
        sub = f"Champion: {model} (Track {track})  |  Best: {best_us:.2f} us ({best_tp:.1f} {unit})  |  {pct:.1f}% of {baseline_short}"
    else:
        sub = f"Champion: {model} (Track {track})  |  Best: {best_us:.2f} us ({best_tp:.1f} {unit})"
    ax.set_title(f"{title}\n{sub}", fontsize=12.5, fontweight="semibold", color="#111827", pad=12)

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D1D5DB",
        framealpha=0.94,
        fontsize=9.2,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return True


def render_champion_progress(
    kid: str,
    champ_meta: dict,
    trajectory: list[dict] | None = None,
    scorecard_text: str | None = None,
    anchors: dict | None = None,
    spec: dict | None = None,
) -> Path | None:
    """Generate results/champions/<kid>/progress.png and return its path if created."""
    kdir = KERNELS_DIR / kid
    if spec is None:
        spec = load_kernel_spec(kid)
    if anchors is None:
        ap = kdir / "anchors.json"
        if not ap.exists():
            return None
        anchors = json.loads(ap.read_text())

    points, xlabel = collect_champion_points(kid, champ_meta, trajectory=trajectory, scorecard_text=scorecard_text)
    if not points:
        return None

    out_png = CHAMPIONS_DIR / kid / PROGRESS_IMG_NAME
    ok = plot_progress_chart(
        out_png=out_png,
        kernel_id=kid,
        spec=spec,
        anchors=anchors,
        points=points,
        model=champ_meta.get("model", "unknown"),
        track=champ_meta.get("track", "A"),
        xlabel=xlabel,
    )
    return out_png if ok else None


def refresh_all_champion_plots() -> int:
    """Generate progress.png and embed it at the top of scorecard.md for every champion directory."""
    count = 0
    for spec in discover_kernels():
        kid = spec["id"]
        cdir = CHAMPIONS_DIR / kid
        ch = load_champion(kid)
        if not ch or not cdir.exists():
            continue
        sp = cdir / "scorecard.md"
        sc_text = sp.read_text() if sp.exists() else ""
        ap = KERNELS_DIR / kid / "anchors.json"
        if not ap.exists():
            continue
        anchors = json.loads(ap.read_text())
        out_png = render_champion_progress(kid, ch, scorecard_text=sc_text, anchors=anchors, spec=spec)
        if out_png and sp.exists():
            new_md = ensure_progress_image_in_md(sc_text)
            if new_md != sc_text:
                sp.write_text(new_md)
            count += 1
            print(f"  [plot] {kid}: wrote {out_png.relative_to(CHAMPIONS_DIR.parent)} and updated scorecard.md")
    return count

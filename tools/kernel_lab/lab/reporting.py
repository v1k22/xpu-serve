"""Scorecards, Track B campaign reports, deterministic Track A leaderboard, and champions summary."""
from __future__ import annotations

import datetime as dt
import json

from .config import (
    CHAMPIONS_DIR,
    DEFAULT_DEVICE,
    KERNELS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
    TRACK_B_SUMMARY_FILE,
    discover_kernels,
    load_device_profile,
)
from .scoring import (
    compute_score,
    get_anchor_gmeans,
    get_live_xpu_serve_gmean,
    load_all_track_a_records,
    load_champion,
    save_track_a_summary,
    scan_sota_ceilings,
    shape_desc,
    shape_max_abs,
    shape_max_rel,
)


def format_scorecard_md(
    run_meta: dict,
    anchors: dict,
    spec: dict,
    dev_profile: dict,
    sota_info: dict | None = None,
) -> str:
    sc = run_meta["scoring"]
    ev = run_meta["eval"]
    unit = spec.get("metric_unit", "GB/s")
    peak_hw = float(dev_profile.get(spec.get("peak_field", "peak_gbs"), 0.0) or 0.0)
    naive_us, tuned_us, naive_tp, tuned_tp = get_anchor_gmeans(anchors)
    xs_us, xs_tp = get_live_xpu_serve_gmean(anchors)
    peak_str = f"Peak: {peak_hw:.0f} {unit}" if peak_hw > 0 else ""

    beat_badge = ""
    if sc.get("beats_xpu_serve"):
        beat_badge = "  **PORT CANDIDATE (beats live xpu-serve!)**"
    elif sc.get("beats_ref"):
        beat_badge = "  **NEW RECORD (beats ref_tuned!)**"
    sota_src = sota_info["best_source"] if sota_info else "ref_tuned"

    lines = [
        f"# Kernel Lab Scorecard: `{run_meta['kernel']}` (Level {spec['level']} — {spec['name']})",
        "",
        f"- **Model**: `{run_meta['model']}` (resolved: `{run_meta.get('model_resolved')}`)",
        f"- **Run ID**: `{run_meta['run_id']}` | **Date**: {run_meta['timestamp']} | **Track**: `{run_meta.get('track', 'A')}`",
        f"- **Device**: `{ev.get('device', dev_profile['name'])}` ({peak_str})",
        f"- **Attempts Used**: **{run_meta['attempts_used']} / {run_meta['max_attempts']}**"
        + (
            f" *(retry triggered: {run_meta['retry_reason']})*"
            if run_meta.get("retry_triggered")
            else (" *(first-try pass)*" if ev.get("all_correct") else " *(failed on attempt 1)*")
        ),
        f"- **Compile**: {'PASS' if ev.get('compile_ok') else 'FAIL'} | "
        f"**Correctness ({sum(1 for s in ev.get('shapes', []) if s.get('ok'))}/{len(ev.get('shapes', []))} shapes)**: "
        f"{'PASS' if ev.get('all_correct') else 'FAIL'}",
        f"- **Total LLM Time**: {run_meta['total_llm_seconds']:.1f}s | "
        f"**Tokens**: {run_meta['total_usage']['input']} in / {run_meta['total_usage']['output']} out | "
        f"**Cost**: ${run_meta['total_usage']['cost']:.4f}",
        "",
        f"## SOTA-Normalized Score: **{sc['sota_score']:.2f} / 100**{beat_badge}",
        f"*(Anchor Score vs `ref_tuned`: **{sc['anchor_score']:.2f}** | Current 100-pt Ceiling: `{sc['ceiling_us']:.2f} us` from `{sota_src}`)*",
        "",
    ]

    if xs_us > 0:
        lines += [
            "| Metric | Candidate | Naive (20 pts) | Tuned Ref | Live `xpu-serve` |",
            "|---|---:|---:|---:|---:|",
            f"| Geometric Mean Latency (us) | **{sc['gmean_us']:.2f}** | {naive_us:.2f} | {tuned_us:.2f} | {xs_us:.2f} |",
            f"| Geometric Mean Throughput ({unit}) | **{sc['gmean_throughput']:.1f}** ({sc.get('pct_hw_peak', 0.0):.1f}% peak) | {naive_tp:.1f} | {tuned_tp:.1f} | {xs_tp:.1f} |",
            f"| Speedup vs Naive | **{sc['speedup_vs_naive']:.2f}x** | 1.00x | {naive_us / tuned_us:.2f}x | {naive_us / xs_us:.2f}x |",
            f"| Efficiency vs Live `xpu-serve` | **{100.0 * sc['ratio_vs_xpu_serve']:.1f}%** | {100.0 * xs_us / naive_us:.1f}% | {100.0 * xs_us / tuned_us:.1f}% | 100.0% |",
            "",
        ]
    else:
        lines += [
            "| Metric | Candidate | Naive Baseline (20 pts) | Tuned Ref (`ref_tuned`) |",
            "|---|---:|---:|---:|",
            f"| Geometric Mean Latency (us) | **{sc['gmean_us']:.2f}** | {naive_us:.2f} | {tuned_us:.2f} |",
            f"| Geometric Mean Throughput ({unit}) | **{sc['gmean_throughput']:.1f}** ({sc.get('pct_hw_peak', 0.0):.1f}% peak) | {naive_tp:.1f} | {tuned_tp:.1f} |",
            f"| Speedup vs Naive | **{sc['speedup_vs_naive']:.2f}x** | 1.00x | {naive_us / tuned_us:.2f}x |",
            f"| Efficiency vs Tuned Ref | **{100.0 * sc['ratio_vs_ref']:.1f}%** | {100.0 * tuned_us / naive_us:.1f}% | 100.0% |",
            "",
        ]

    shapes = ev.get("shapes") or []
    if shapes:
        n_edge = sum(1 for s in shapes if not s.get("timed"))
        n_perf = sum(1 for s in shapes if s.get("timed"))
        lines += [
            f"## Correctness Across All {len(shapes)} Shapes ({n_edge} Hidden Edge + {n_perf} Perf)",
            "",
            "| Shape Tag | Dimensions | Kind | Status | Max Abs Err | Max Rel Err |",
            "|---|---|---:|:---:|---:|---:|",
        ]
        for s in shapes:
            lines.append(
                f"| `{s['tag']}` | {shape_desc(s)} | {'perf' if s.get('timed') else 'edge'} | "
                f"{'PASS' if s.get('ok') else 'FAIL'} | {shape_max_abs(s):.5f} | {shape_max_rel(s):.5f} |"
            )
        lines.append("")

    if sc.get("per_shape"):
        lines += [
            "## Per-Shape Performance Breakdown",
            "",
            f"| Shape Tag | Dimensions | Cand (us) | Jitter | Cand ({unit}) | % Peak | Naive (us) | Ref (us) | vs Naive | % of Ref |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in sc["per_shape"]:
            lines.append(
                f"| `{p['tag']}` | {p['desc']} | **{p['us']:.2f}** | {p['jitter_pct']:.2f}% | "
                f"**{p['throughput']:.1f}** | {p['pct_hw_peak']:.1f}% | "
                f"{p['naive_us']:.2f} | {p['ref_us']:.2f} | "
                f"{p['speedup_vs_naive']:.2f}x | {p['pct_of_ref']:.1f}% |"
            )
        lines.append("")

    if run_meta.get("attempts"):
        lines += ["## Attempt Log", ""]
        for att in run_meta["attempts"]:
            lines.append(
                f"- **Attempt {att['attempt']}**: LLM `{att['llm_seconds']}s` (`{att['usage'].get('output', 0)}` out tok), "
                f"compile=`{att['compile_ok']}`, correct=`{att['all_correct']}`"
                + (f", error=`{att['error_short']}`" if att.get("error_short") else "")
            )
        lines.append("")

    return "\n".join(lines)


def format_track_b_report(campaign: dict, anchors: dict, spec: dict, dev_profile: dict) -> str:
    unit = spec.get("metric_unit", "GB/s")
    naive_us, tuned_us, _, tuned_tp = get_anchor_gmeans(anchors)
    xs_us, xs_tp = get_live_xpu_serve_gmean(anchors)
    best = campaign.get("best") or {}
    best_sc = best.get("scoring") or {}

    port_flag = "YES — **PORT CANDIDATE FOR `xpu-serve`**" if campaign.get("is_port_candidate") else "No"
    lines = [
        f"# Track B (Kernel Lab) Optimization Report: `{campaign['kernel']}`",
        "",
        f"- **Model**: `{campaign['model']}` | **Campaign ID**: `{campaign['run_id']}` | **Date**: {campaign['timestamp']}",
        f"- **Seed**: `{campaign['seed_from']}` | **XMX Header**: `{campaign['xmx_header']}` | **Rounds**: {campaign['rounds_completed']}/{campaign['max_rounds']}",
        f"- **Target `xpu-serve` Counterpart**: `{spec.get('xpu_serve_ref', 'n/a')}`",
        f"- **Port Candidate**: {port_flag}",
        f"- **Promoted to `results/champions/{campaign['kernel']}/`**: `{campaign.get('promoted_champion', False)}`",
        f"- **Total LLM Time**: {campaign['total_llm_seconds']:.1f}s | **Cost**: ${campaign['total_usage']['cost']:.4f}",
        "",
    ]

    if best_sc and best_sc.get("gmean_us", 0) > 0:
        lines += [
            f"## Best Valid Result (Round {best['round']})",
            "",
            f"- **Latency**: **`{best_sc['gmean_us']:.2f} us`** | **Throughput**: **`{best_sc['gmean_throughput']:.1f} {unit}`** ({best_sc['pct_hw_peak']:.1f}% HW peak)",
            f"- **vs `ref_tuned`** (`{tuned_us:.2f} us`, `{tuned_tp:.1f} {unit}`): **`{100.0 * best_sc['ratio_vs_ref']:.1f}%`** (Anchor Score `{best_sc['anchor_score']:.2f}`)",
        ]
        if xs_us > 0:
            lines.append(
                f"- **vs Live `xpu-serve`** (`{xs_us:.2f} us`, `{xs_tp:.1f} {unit}`): **`{100.0 * best_sc['ratio_vs_xpu_serve']:.1f}%`**"
            )
        lines.append("")
    else:
        lines += ["## Best Valid Result: None (no round passed compile + correctness)", ""]

    lines += [
        "## Optimization Trajectory",
        "",
        f"| Round | Compile | Correct | gmean (us) | Throughput ({unit}) | % of Ref | Anchor Score | LLM (s) | Tokens (in/out/total) | Notes |",
        "|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in campaign.get("rounds", []):
        sc = r.get("scoring") or {}
        u = r.get("usage") or {}
        tok_s = f"{u.get('input', 0)}/{u.get('output', 0)}/{u.get('totalTokens', 0)}"
        us_s = f"{sc['gmean_us']:.2f}" if r["all_correct"] else "—"
        tp_s = f"{sc['gmean_throughput']:.1f}" if r["all_correct"] else "—"
        ref_s = f"{100.0 * sc['ratio_vs_ref']:.1f}%" if r["all_correct"] else "—"
        anc_s = f"{sc['anchor_score']:.2f}" if r["all_correct"] else "0.00"
        note = "NEW BEST" if r.get("is_new_best") else (r.get("error_short") or "")
        lines.append(
            f"| {r['round']} | {'PASS' if r['compile_ok'] else 'FAIL'} | {'PASS' if r['all_correct'] else 'FAIL'} | "
            f"{us_s} | {tp_s} | {ref_s} | {anc_s} | {r['llm_seconds']:.1f} | {tok_s} | {note[:90]} |"
        )
    lines.append("")

    if best_sc.get("per_shape"):
        lines += [
            "## Best Candidate Per-Shape Breakdown",
            "",
            f"| Shape Tag | Dimensions | Best (us) | Jitter | Best ({unit}) | % Peak | Ref (us) | % of Ref |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for p in best_sc["per_shape"]:
            lines.append(
                f"| `{p['tag']}` | {p['desc']} | **{p['us']:.2f}** | {p['jitter_pct']:.2f}% | "
                f"**{p['throughput']:.1f}** | {p['pct_hw_peak']:.1f}% | {p['ref_us']:.2f} | {p['pct_of_ref']:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def build_leaderboard(device: str = DEFAULT_DEVICE, write_scorecards: bool = False) -> dict:
    """Deterministically recompute every Track A run from compact runs_summary.json + local runs/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dev = load_device_profile(device)
    specs_by_id = {s["id"]: s for s in discover_kernels()}
    anchors_by_id = {}
    for kid in specs_by_id:
        ap = KERNELS_DIR / kid / "anchors.json"
        if ap.exists():
            anchors_by_id[kid] = json.loads(ap.read_text())

    records = load_all_track_a_records()
    save_track_a_summary(records)
    ceilings = scan_sota_ceilings()

    all_runs = []
    for rid, data in sorted(records.items()):
        kid = data.get("kernel")
        if kid not in specs_by_id or kid not in anchors_by_id:
            continue
        spec = specs_by_id[kid]
        anchors = anchors_by_id[kid]
        sota_us = ceilings[kid]["best_us"]
        re_sc = compute_score(data.get("eval", {}), anchors, spec, dev, sota_us=sota_us)

        run_entry = {
            "run_id": rid,
            "timestamp": data.get("timestamp", ""),
            "kernel": kid,
            "level": spec["level"],
            "model": data.get("model", "unknown"),
            "attempts_used": data.get("attempts_used", 1),
            "max_attempts": data.get("max_attempts", 2),
            "compile_ok": bool(data.get("eval", {}).get("compile_ok", False)),
            "all_correct": bool(data.get("eval", {}).get("all_correct", False)),
            "gmean_us": re_sc["gmean_us"],
            "gmean_throughput": re_sc["gmean_throughput"],
            "metric_unit": spec["metric_unit"],
            "speedup_vs_naive": re_sc["speedup_vs_naive"],
            "ratio_vs_ref": re_sc["ratio_vs_ref"],
            "ratio_vs_xpu_serve": re_sc["ratio_vs_xpu_serve"],
            "anchor_score": re_sc["anchor_score"],
            "sota_score": re_sc["sota_score"],
            "beats_ref": re_sc["beats_ref"],
            "beats_xpu_serve": re_sc["beats_xpu_serve"],
            "cost": float(data.get("cost", 0.0) or 0.0),
        }
        all_runs.append(run_entry)

        if write_scorecards:
            local_rjson = RUNS_DIR / rid / "result.json"
            if local_rjson.exists():
                full_data = json.loads(local_rjson.read_text())
                full_data["scoring"] = re_sc
                local_rjson.write_text(json.dumps(full_data, indent=2) + "\n")
                md = format_scorecard_md(full_data, anchors, spec, dev, sota_info=ceilings[kid])
                (local_rjson.parent / "scorecard.md").write_text(md)

    latest_by_mk: dict[tuple[str, str], dict] = {}
    for r in sorted(all_runs, key=lambda x: (x["timestamp"], x["run_id"])):
        latest_by_mk[(r["model"], r["kernel"])] = r

    models = sorted({r["model"] for r in latest_by_mk.values()})
    calibrated_kids = sorted(anchors_by_id.keys())

    model_rows = []
    for m in models:
        m_runs = [latest_by_mk[(m, k)] for k in calibrated_kids if (m, k) in latest_by_mk]
        n = len(m_runs)
        if n == 0:
            continue
        n_comp = sum(1 for r in m_runs if r["compile_ok"])
        n_corr = sum(1 for r in m_runs if r["all_correct"])
        f1_naive = sum(1 for r in m_runs if r["all_correct"] and r["speedup_vs_naive"] >= 1.0)
        f08_ref = sum(1 for r in m_runs if r["all_correct"] and r["ratio_vs_ref"] >= 0.8)
        f1_ref = sum(1 for r in m_runs if r["all_correct"] and r["beats_ref"])
        mean_sota = round(sum(r["sota_score"] for r in m_runs) / n, 2)
        mean_anchor = round(sum(r["anchor_score"] for r in m_runs) / n, 2)
        model_rows.append({
            "model": m,
            "kernels_tested": n,
            "compile_pct": round(100.0 * n_comp / n, 1),
            "correct_pct": round(100.0 * n_corr / n, 1),
            "fast_1_0_naive_pct": round(100.0 * f1_naive / n, 1),
            "fast_0_8_ref_pct": round(100.0 * f08_ref / n, 1),
            "fast_1_0_ref_pct": round(100.0 * f1_ref / n, 1),
            "mean_sota_score": mean_sota,
            "mean_anchor_score": mean_anchor,
            "per_kernel": {r["kernel"]: r for r in m_runs},
        })
    model_rows.sort(key=lambda x: (-x["mean_sota_score"], -x["correct_pct"], x["model"]))

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "device_profile": device,
        "scoring_formula": "0=fail; >naive: 10+10*(naive/cand); <=naive: 20+80*ln(naive/cand)/ln(naive/best)",
        "ceilings": ceilings,
        "models": model_rows,
        "all_runs": all_runs,
    }
    (RESULTS_DIR / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n")

    md_lines = [
        "# Kernel Lab — Track A (`sycl-bench`) Leaderboard",
        "",
        f"- **Generated**: {payload['generated_at']} | **Target**: `{dev['name']}` (`{device}`)",
        "- **Deterministic SOTA-Normalized Scoring**: Recomputed from immutable raw `gmean_us` in `runs_summary.json` against each kernel's current 100-pt ceiling `T_best = min(ref_tuned, fastest valid Track A run)`.",
        "  - Fail compile/correctness: `0.00`",
        "  - Pass correctness, slower than `ref_naive`: `10 + 10 * (T_naive / T_cand)` → `(10, 20)`",
        "  - Pass correctness, faster than `ref_naive`: `20 + 80 * ln(T_naive / T_cand) / ln(T_naive / T_best)` → `[20, 100]`",
        "- **Git Hygiene**: Only `runs_summary.json`, `leaderboard.*`, and winning `champions/<kid>/best_candidate.cpp` are tracked in git; full raw transcripts stay in gitignored `results/runs/` and `results/track_b/`.",
        "",
        "## Kernel Ceilings & Live `xpu-serve` Anchors",
        "",
        "| Kernel | Lvl | Metric | Naive (20 pts) | Tuned Ref | Live `xpu-serve` | Track A 100-pt Ceiling | Champion (Track A/B) |",
        "|---|:---:|:---:|---:|---:|---:|---:|---|",
    ]
    for kid in calibrated_kids:
        s = specs_by_id[kid]
        anc = anchors_by_id[kid]
        c = ceilings[kid]
        n_us, t_us, n_tp, t_tp = get_anchor_gmeans(anc)
        xs_us, xs_tp = get_live_xpu_serve_gmean(anc)
        u = s["metric_unit"]
        xs_col = f"{xs_us:.2f} us ({xs_tp:.1f})" if xs_us > 0 else "—"
        champ = load_champion(kid)
        if champ:
            champ_col = f"[`{champ['model']}` (T{champ.get('track', 'A')}, {champ['gmean_us']:.2f} us)](champions/{kid}/best_candidate.cpp)"
        else:
            champ_col = "—"
        md_lines.append(
            f"| `{kid}` | L{s['level']} | {u} | {n_us:.2f} us ({n_tp:.1f}) | "
            f"{t_us:.2f} us ({t_tp:.1f}) | {xs_col} | **{c['best_us']:.2f} us** ({c['best_throughput']:.1f}) | {champ_col} |"
        )

    md_lines += [
        "",
        "## Model Summary (Track A — Latest Run per Kernel)",
        "",
        "| Model | Kernels | Compile | Correct | fast@1.0 (naive) | fast@0.8 (ref) | fast@1.0 (ref) | Mean SOTA Score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mr in model_rows:
        md_lines.append(
            f"| `{mr['model']}` | {mr['kernels_tested']} | {mr['compile_pct']:.0f}% | {mr['correct_pct']:.0f}% | "
            f"{mr['fast_1_0_naive_pct']:.0f}% | {mr['fast_0_8_ref_pct']:.0f}% | {mr['fast_1_0_ref_pct']:.0f}% | "
            f"**{mr['mean_sota_score']:.2f}** |"
        )

    md_lines += ["", "## Per-Kernel Leaderboards (Click to Expand)", ""]
    for kid in calibrated_kids:
        s = specs_by_id[kid]
        c = ceilings[kid]
        u = s["metric_unit"]
        k_latest = [latest_by_mk[(m, kid)] for m in models if (m, kid) in latest_by_mk]
        k_latest.sort(key=lambda x: (-x["sota_score"], x["gmean_us"] if x["gmean_us"] > 0 else 1e18))
        top_summary = (
            f"Leader: <code>{k_latest[0]['model']}</code> (<b>{k_latest[0]['sota_score']:.2f}</b>)"
            if k_latest
            else "No models tested yet"
        )
        md_lines += [
            "<details>",
            (
                f"<summary><strong><code>{kid}</code></strong> (L{s['level']} — {s['name']}) · "
                f"{len(k_latest)} model(s) · Ceiling: <code>{c['best_us']:.2f} us</code> "
                f"(<code>{c['best_throughput']:.1f} {u}</code>) · {top_summary}</summary>"
            ),
            "",
        ]
        if not k_latest:
            md_lines += ["*No model runs recorded for this kernel yet.*", ""]
        else:
            md_lines += [
                f"| Rank | Model | Attempts | Status | gmean (us) | Throughput ({u}) | vs Naive | vs Ref | Anchor Score | SOTA Score |",
                "|---:|---|:---:|:---:|---:|---:|---:|---:|---:|---:|",
            ]
            for rank, r in enumerate(k_latest, 1):
                status = "PASS" if r["all_correct"] else ("COMP_FAIL" if not r["compile_ok"] else "WRONG")
                tp_s = f"{r['gmean_throughput']:.1f}" if r["all_correct"] else "—"
                us_s = f"{r['gmean_us']:.2f}" if r["all_correct"] else "—"
                md_lines.append(
                    f"| {rank} | `{r['model']}` | {r['attempts_used']}/{r['max_attempts']} | {status} | "
                    f"{us_s} | {tp_s} | {r['speedup_vs_naive']:.2f}x | {100.0 * r['ratio_vs_ref']:.1f}% | "
                    f"{r['anchor_score']:.2f} | **{r['sota_score']:.2f}** |"
                )
            md_lines.append("")
        md_lines += ["</details>", ""]

    if TRACK_B_SUMMARY_FILE.exists():
        try:
            tb_campaigns = json.loads(TRACK_B_SUMMARY_FILE.read_text())
        except Exception:
            tb_campaigns = []
        if tb_campaigns:
            md_lines += [
                "## Track B (`kernel-lab`) Optimization Campaigns (Round 1–N)",
                "",
                "| Kernel | Slot | Model | Seed | Rounds | Round 1–N Progression | Best (us) | Throughput | Port? |",
                "|---|:---:|---|:---:|:---:|---|---:|---:|:---:|",
            ]
            for c in tb_campaigns:
                kid_c = c.get("kernel", "")
                u_c = specs_by_id.get(kid_c, {}).get("metric_unit", "")
                traj = c.get("round_trajectory") or []
                if traj:
                    parts = []
                    for r in traj:
                        if r.get("all_correct"):
                            parts.append(f"R{r['round']}:{r['gmean_us']:.1f}us")
                        else:
                            parts.append(f"R{r['round']}:FAIL")
                    prog = " → ".join(parts)
                else:
                    prog = f"best@R{c.get('best_round', '—')}"
                b_us = float(c.get("best_gmean_us", 0.0) or 0.0)
                b_tp = float(c.get("best_throughput", 0.0) or 0.0)
                us_s = f"**{b_us:.2f}**" if b_us > 0 else "FAIL"
                tp_s = f"{b_tp:.1f} {u_c}".strip() if b_us > 0 else "—"
                port_s = "**YES!**" if c.get("is_port_candidate") else "no"
                slot_s = c.get("slot") or "—"
                md_lines.append(
                    f"| `{kid_c}` | {slot_s} | `{c.get('model', '')}` | `{c.get('seed_from', '')}` | "
                    f"{c.get('rounds', '')} | {prog} | {us_s} | {tp_s} | {port_s} |"
                )
            md_lines.append("")

    md_text = "\n".join(md_lines) + "\n"
    (RESULTS_DIR / "leaderboard.md").write_text(md_text)
    print(f"Wrote {RESULTS_DIR / 'leaderboard.md'} and {RESULTS_DIR / 'leaderboard.json'} ({len(all_runs)} runs, {len(model_rows)} models)")
    return payload


def print_champions_table():
    specs = discover_kernels()
    print(f"{'Kernel':30s} {'Trk':>3s} {'Champ us':>9s} {'Ref us':>9s} {'Live XS':>9s} {'vs Ref':>8s} {'Port?':>6s}  {'Model'}")
    print("-" * 110)
    for s in specs:
        kid = s["id"]
        ap = KERNELS_DIR / kid / "anchors.json"
        if not ap.exists():
            continue
        anc = json.loads(ap.read_text())
        _, tuned_us, _, _ = get_anchor_gmeans(anc)
        xs_us, _ = get_live_xpu_serve_gmean(anc)
        ch = load_champion(kid)
        if not ch:
            print(f"{kid:30s} {'—':>3s} {'—':>9s} {tuned_us:9.2f} {(f'{xs_us:.2f}' if xs_us > 0 else '—'):>9s} {'—':>8s} {'no':>6s}  —")
            continue
        c_us = float(ch["gmean_us"])
        pct_ref = 100.0 * tuned_us / c_us if c_us > 0 else 0.0
        target_us = xs_us if xs_us > 0 else tuned_us
        port = "YES!" if c_us < target_us else "no"
        xs_s = f"{xs_us:.2f}" if xs_us > 0 else "—"
        print(
            f"{kid:30s} {ch.get('track', 'A'):>3s} {c_us:9.2f} {tuned_us:9.2f} {xs_s:>9s} "
            f"{pct_ref:7.1f}% {port:>6s}  {ch['model']}"
        )

"""Calibration, Track A (sycl-bench closed-book), and Track B (kernel-lab iterative optimizer)."""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

from .config import (
    CHAMPIONS_DIR,
    COMMON_DIR,
    KERNELS_DIR,
    REPO_ROOT,
    RUNS_DIR,
    TRACK_B_DIR,
    TRACK_B_SUMMARY_FILE,
    discover_kernels,
    load_device_profile,
    load_kernel_spec,
    resolve_gpu,
    resolve_kernel_id,
)
from .llm import call_pi, extract_code_block
from .executor import build_harness, eval_cpp_local, eval_live_xpu_serve_ref
from .reporting import build_leaderboard, format_scorecard_md, format_track_b_report
from .scoring import (
    compute_score,
    extract_timed_gmean,
    get_anchor_gmeans,
    get_live_xpu_serve_gmean,
    load_all_track_a_records,
    load_champion,
    maybe_promote_champion,
    save_track_a_summary,
    scan_sota_ceilings,
    shape_max_abs,
    shape_max_rel,
    shape_throughput,
)


def _format_failure_feedback(ev: dict) -> tuple[str, str]:
    if not ev.get("compile_ok"):
        return f"Compile/Check Error ({ev.get('stage')})", ev.get("error", "")[:3000]
    bad = [s for s in ev.get("shapes", []) if not s.get("ok")]
    if bad:
        lines = []
        for b in bad[:4]:
            kind = "hidden edge/unaligned shape" if not b.get("timed") else f"performance shape `{b['tag']}` ({b.get('desc', '')})"
            lines.append(
                f"- Failed on {kind}: bad_count={b.get('bad_count')}, "
                f"max_abs={shape_max_abs(b):.5f}, max_rel={shape_max_rel(b):.5f}, "
                f"detail={b.get('fail_msg')}"
            )
        return "Runtime/Correctness Failure", "\n".join(lines)
    return "Runtime Failure", ev.get("error", "runtime failure")[:2000]


def _short_error(ev: dict) -> str:
    if not ev.get("compile_ok"):
        return (ev.get("error") or "compile/extract error").splitlines()[0][:180]
    if not ev.get("all_correct"):
        bad = [s for s in ev.get("shapes", []) if not s.get("ok")]
        if bad:
            return f"{len(bad)} shape(s) failed: {bad[0]['tag']} ({bad[0].get('fail_msg', '')[:120]})"
        return (ev.get("error") or "runtime error")[:180]
    return ""


# ---------------------------------------------------------------------------
# Calibration (standalone ref_naive + ref_tuned + optional live xpu-serve HEAD)
# ---------------------------------------------------------------------------

def calibrate_one(
    kid: str,
    device: str,
    gpu_id: int | None = None,
    with_xpu_serve: bool = False,
    xpu_serve_only: bool = False,
):
    kid = resolve_kernel_id(kid)
    kdir = KERNELS_DIR / kid
    spec = load_kernel_spec(kid)
    dev = load_device_profile(device)
    selector, lock_file = resolve_gpu(dev, gpu_id)
    unit = spec["metric_unit"]
    ap = kdir / "anchors.json"

    print(f"[{kid}] Building harness locally ({device}, {selector})...")
    hstate = build_harness(selector, kdir, spec)
    print(f"  Harness: {hstate}")

    if xpu_serve_only:
        if not ap.exists():
            sys.exit(f"[{kid}] --xpu-serve-only requires an existing anchors.json (run calibrate without it first).")
        if not spec.get("has_xpu_serve_adapter"):
            print(f"[{kid}] Skipping live xpu-serve ref (no ref_xpu_serve.cpp adapter).")
            return
        anchors = json.loads(ap.read_text())
        print(f"[{kid}] Building & benchmarking LIVE xpu-serve ref (xs_klab_ref_{kid}) ({selector})...")
        xs_ev = eval_live_xpu_serve_ref(selector, lock_file, kid, spec)
        if not xs_ev.get("all_correct"):
            sys.exit(f"Live xpu-serve ref FAILED for {kid}:\n{json.dumps(xs_ev, indent=2)}")
        xs_us, xs_tp, xs_jit = extract_timed_gmean(xs_ev)
        anchors["xpu_serve_gmean_us"] = round(xs_us, 3)
        anchors["xpu_serve_gmean_throughput"] = round(xs_tp, 2)
        anchors["xpu_serve_max_jitter_pct"] = round(xs_jit, 2)
        anchors["xpu_serve"] = xs_ev
        ap.write_text(json.dumps(anchors, indent=2) + "\n")
        print(f"  Live xpu-serve: gmean {xs_us:.2f} us | {xs_tp:.1f} {unit} (max jitter {xs_jit:.2f}%)")
        for s in [x for x in xs_ev["shapes"] if x.get("timed")]:
            print(f"    {s['tag']:26s}: {s['us']:8.2f}us ({shape_throughput(s):6.1f} {unit}, jit={s.get('jitter_pct', 0.0):.2f}%)")
        return

    print(f"[{kid}] Evaluating ref_naive.cpp ({selector})...")
    naive = eval_cpp_local(selector, lock_file, kdir, spec, kdir / "ref_naive.cpp", f"cal_{kid}_naive_{int(time.time())}")
    if not naive.get("all_correct"):
        sys.exit(f"ref_naive.cpp FAILED:\n{json.dumps(naive, indent=2)}")

    print(f"[{kid}] Evaluating ref_tuned.cpp ({selector})...")
    tuned = eval_cpp_local(selector, lock_file, kdir, spec, kdir / "ref_tuned.cpp", f"cal_{kid}_tuned_{int(time.time())}")
    if not tuned.get("all_correct"):
        sys.exit(f"ref_tuned.cpp FAILED:\n{json.dumps(tuned, indent=2)}")

    n_gm_us, n_gm_tp, n_jit = extract_timed_gmean(naive)
    t_gm_us, t_gm_tp, t_jit = extract_timed_gmean(tuned)

    anchors = {
        "kernel": kid,
        "level": spec["level"],
        "metric_kind": spec["metric_kind"],
        "metric_unit": unit,
        "device_profile": device,
        "calibrated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "device": tuned.get("device"),
        "naive_gmean_us": round(n_gm_us, 3),
        "tuned_gmean_us": round(t_gm_us, 3),
        "naive_gmean_throughput": round(n_gm_tp, 2),
        "tuned_gmean_throughput": round(t_gm_tp, 2),
        "naive_gmean_gbs": round(n_gm_tp, 2) if spec["metric_kind"] == "gbs" else 0.0,
        "tuned_gmean_gbs": round(t_gm_tp, 2) if spec["metric_kind"] == "gbs" else 0.0,
        "naive_max_jitter_pct": round(n_jit, 2),
        "tuned_max_jitter_pct": round(t_jit, 2),
        "tuned_speedup_vs_naive": round(n_gm_us / t_gm_us, 2) if t_gm_us > 0 else 0.0,
        "naive": naive,
        "tuned": tuned,
    }

    if with_xpu_serve:
        if not spec.get("has_xpu_serve_adapter"):
            print(f"[{kid}] Skipping live xpu-serve ref (no ref_xpu_serve.cpp adapter).")
        else:
            print(f"[{kid}] Building & benchmarking LIVE xpu-serve ref (xs_klab_ref_{kid}) ({selector})...")
            xs_ev = eval_live_xpu_serve_ref(selector, lock_file, kid, spec)
            if not xs_ev.get("all_correct"):
                sys.exit(f"Live xpu-serve ref FAILED for {kid}:\n{json.dumps(xs_ev, indent=2)}")
            xs_us, xs_tp, xs_jit = extract_timed_gmean(xs_ev)
            anchors["xpu_serve_gmean_us"] = round(xs_us, 3)
            anchors["xpu_serve_gmean_throughput"] = round(xs_tp, 2)
            anchors["xpu_serve_max_jitter_pct"] = round(xs_jit, 2)
            anchors["xpu_serve"] = xs_ev
            print(f"  Live xpu-serve: gmean {xs_us:.2f} us | {xs_tp:.1f} {unit} (max jitter {xs_jit:.2f}%)")

    ap = kdir / "anchors.json"
    ap.write_text(json.dumps(anchors, indent=2) + "\n")
    print(f"\nCalibration saved to {ap}")
    print(f"  Device: {anchors['device']}")
    print(f"  Naive (20 pts): gmean {n_gm_us:.2f} us | {n_gm_tp:.1f} {unit} (jitter {n_jit:.2f}%)")
    print(f"  Tuned (100 pts): gmean {t_gm_us:.2f} us | {t_gm_tp:.1f} {unit} ({n_gm_us / t_gm_us:.2f}x vs naive, jitter {t_jit:.2f}%)")
    for ns, ts in zip([s for s in naive["shapes"] if s.get("timed")], [s for s in tuned["shapes"] if s.get("timed")]):
        print(
            f"    {ns['tag']:22s}: naive={ns['us']:8.2f}us ({shape_throughput(ns):6.1f} {unit})  |  "
            f"tuned={ts['us']:7.2f}us ({shape_throughput(ts):6.1f} {unit}, jit={ts.get('jitter_pct', 0.0):.2f}%)  "
            f"[{ns['us'] / ts['us']:.2f}x]"
        )


# ---------------------------------------------------------------------------
# Track A — Closed-Book 1-Shot Benchmark (`sycl-bench`)
# ---------------------------------------------------------------------------

def run_track_a_kernel(
    model: str,
    kid: str,
    retries: int,
    timeout: int,
    device: str,
    label: str | None = None,
    gpu_id: int | None = None,
) -> dict:
    kid = resolve_kernel_id(kid)
    kdir = KERNELS_DIR / kid
    spec = load_kernel_spec(kid)
    dev = load_device_profile(device)
    selector, lock_file = resolve_gpu(dev, gpu_id)

    ap = kdir / "anchors.json"
    if not ap.exists():
        sys.exit(f"Missing {ap}; run `python3 kernel_lab.py calibrate {kid}` first.")
    anchors = json.loads(ap.read_text())
    prompt_text = (kdir / "prompt.md").read_text()

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")
    run_id = label or f"{kid}_{model_slug}_{ts}"
    rdir = RUNS_DIR / run_id
    rdir.mkdir(parents=True, exist_ok=True)

    print(f"[{kid}] Preparing harness ({device}, {selector})...")
    build_harness(selector, kdir, spec)

    sys_prompt = (
        "You are a senior GPU kernel engineer specializing in Intel Xe2 and SYCL 2020 (oneAPI DPC++). "
        "Write clean, bug-free, high-performance SYCL kernels. "
        "Always place your complete C++ implementation inside a single <code>...</code> block."
    )

    max_attempts = 1 + retries
    attempts_log = []
    total_usage = {"input": 0, "output": 0, "cacheRead": 0, "reasoning": 0, "totalTokens": 0, "cost": 0.0}
    total_llm_sec = 0.0
    final_eval = None
    final_code = None
    model_resolved = None
    retry_triggered = False
    retry_reason = ""
    cur_prompt = prompt_text

    for attempt in range(1, max_attempts + 1):
        print(f"\n=== [Track A | {kid}] Attempt {attempt}/{max_attempts}: querying {model} ===", flush=True)
        resp = call_pi(model, sys_prompt, cur_prompt, timeout=timeout)
        total_llm_sec += resp.get("seconds", 0.0)
        if resp.get("model_resolved"):
            model_resolved = resp["model_resolved"]
        for k in total_usage:
            total_usage[k] += (resp.get("usage") or {}).get(k, 0) or 0

        (rdir / f"attempt_{attempt}_response.md").write_text(resp.get("text", ""))
        if resp.get("thinking"):
            (rdir / f"attempt_{attempt}_thinking.md").write_text(resp["thinking"])

        if resp.get("error") and not resp.get("text", "").strip():
            ev = {"stage": "llm", "compile_ok": False, "all_correct": False, "error": resp["error"]}
            code = None
        else:
            code, ex_err = extract_code_block(resp.get("text", ""))
            if not code:
                ev = {"stage": "extract", "compile_ok": False, "all_correct": False, "error": ex_err}
            else:
                cpp_file = rdir / f"attempt_{attempt}_candidate.cpp"
                cpp_file.write_text(code)
                print(f"  Extracted {len(code.splitlines())} lines -> compiling & executing ({selector})...", flush=True)
                ev = eval_cpp_local(selector, lock_file, kdir, spec, cpp_file, f"{run_id}_a{attempt}")

        err_short = _short_error(ev)
        attempts_log.append({
            "attempt": attempt,
            "llm_seconds": resp.get("seconds", 0.0),
            "usage": resp.get("usage", {}),
            "stage": ev.get("stage"),
            "compile_ok": ev.get("compile_ok", False),
            "all_correct": ev.get("all_correct", False),
            "error_short": err_short,
        })
        final_eval = ev
        final_code = code

        u_rnd = resp.get("usage") or {}
        tok_str = (
            f"tokens: in={u_rnd.get('input', 0)} out={u_rnd.get('output', 0)} "
            f"reasoning={u_rnd.get('reasoning', 0)} cache_read={u_rnd.get('cacheRead', 0)} "
            f"total={u_rnd.get('totalTokens', 0)} (${float(u_rnd.get('cost', 0.0) or 0.0):.4f})"
        )
        if ev.get("compile_ok") and ev.get("all_correct"):
            print(f"  Attempt {attempt}: compile=PASS, all_correct=True | {tok_str}", flush=True)
            break

        print(f"  Attempt {attempt}: FAILED at stage={ev.get('stage')}: {err_short} | {tok_str}", flush=True)
        if attempt < max_attempts:
            retry_triggered = True
            retry_reason = f"Attempt {attempt} failed at {ev.get('stage')}: {err_short}"
            prev_snippet = code if code else "(no valid <code> block was produced)"
            fail_kind, err_detail = _format_failure_feedback(ev)
            cur_prompt = (
                f"{prompt_text}\n\n---\n\n"
                f"## Previous Attempt Failed — {fail_kind}\n\n"
                f"Your previous submission:\n<code>\n{prev_snippet}\n</code>\n\n"
                f"Feedback:\n```\n{err_detail}\n```\n\n"
                f"Fix the issue cleanly for all general dynamic shapes and return the complete corrected C++ file inside a single `<code>...</code>` block."
            )

    final_cpp = rdir / "final_candidate.cpp"
    if final_code:
        final_cpp.write_text(final_code)

    ceilings = scan_sota_ceilings()
    cand_us, _, _ = extract_timed_gmean(final_eval)
    cur_sota = ceilings.get(kid, {}).get("best_us")
    if cand_us > 0 and (cur_sota is None or cand_us < cur_sota):
        eff_sota = cand_us
        sota_info = {"best_us": cand_us, "best_source": f"{model} ({run_id})"}
    else:
        eff_sota = cur_sota
        sota_info = ceilings.get(kid)

    scoring = compute_score(final_eval, anchors, spec, dev, sota_us=eff_sota)
    naive_us, tuned_us, naive_tp, tuned_tp = get_anchor_gmeans(anchors)
    now_iso = dt.datetime.now().isoformat(timespec="seconds")
    run_meta = {
        "schema_version": 2,
        "track": "A",
        "run_id": run_id,
        "timestamp": now_iso,
        "device_profile": device,
        "kernel": kid,
        "level": spec["level"],
        "model": model,
        "model_resolved": model_resolved,
        "attempts_used": len(attempts_log),
        "max_attempts": max_attempts,
        "retry_triggered": retry_triggered,
        "retry_reason": retry_reason,
        "total_llm_seconds": round(total_llm_sec, 1),
        "total_usage": total_usage,
        "attempts": attempts_log,
        "anchors_snapshot": {
            "calibrated_at": anchors.get("calibrated_at"),
            "naive_gmean_us": naive_us,
            "tuned_gmean_us": tuned_us,
            "naive_gmean_throughput": naive_tp,
            "tuned_gmean_throughput": tuned_tp,
            "metric_unit": spec["metric_unit"],
        },
        "eval": final_eval,
        "scoring": scoring,
    }
    (rdir / "result.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    md = format_scorecard_md(run_meta, anchors, spec, dev, sota_info=sota_info)
    (rdir / "scorecard.md").write_text(md)

    # Update committed compact summary & auto-promote if strictly faster than current champion
    records = load_all_track_a_records()
    save_track_a_summary(records)
    promoted, _ = maybe_promote_champion(
        kid, "A", run_id, model, now_iso, final_eval, final_cpp, md, anchors=anchors, spec=spec
    )
    if promoted:
        print(f"\n[CHAMPION PROMOTED] New fastest valid kernel saved to results/champions/{kid}/best_candidate.cpp")
    if scoring.get("beats_xpu_serve") or scoring.get("beats_ref"):
        print(f"[PORT CANDIDATE FOR xpu-serve] Counterpart: {spec.get('xpu_serve_ref', 'n/a')}")

    print("\n" + md)
    print(f"Saved full run (gitignored) to {rdir}")
    return run_meta


def run_track_a_suite(args):
    kids = [s.strip() for s in args.kernels.split(",") if s.strip()] if args.kernels else None
    specs = discover_kernels(level=args.level, kernel_ids=kids)
    if not specs:
        sys.exit("No matching kernels found.")

    runs = []
    for s in specs:
        ap = KERNELS_DIR / s["id"] / "anchors.json"
        if not ap.exists():
            print(f"[SKIP] {s['id']} is not calibrated (missing anchors.json).")
            continue
        rm = run_track_a_kernel(
            model=args.model,
            kid=s["id"],
            retries=args.retries,
            timeout=args.timeout,
            device=args.device,
            gpu_id=args.gpu,
        )
        runs.append(rm)

    if not runs:
        sys.exit("No kernels were executed.")

    n = len(runs)
    n_comp = sum(1 for r in runs if r["eval"].get("compile_ok"))
    n_corr = sum(1 for r in runs if r["eval"].get("all_correct"))
    f1_naive = sum(1 for r in runs if r["eval"].get("all_correct") and r["scoring"]["speedup_vs_naive"] >= 1.0)
    f08_ref = sum(1 for r in runs if r["eval"].get("all_correct") and r["scoring"]["ratio_vs_ref"] >= 0.8)
    f1_ref = sum(1 for r in runs if r["eval"].get("all_correct") and r["scoring"].get("beats_ref"))
    avg_sota = sum(r["scoring"]["sota_score"] for r in runs) / n

    print("\n" + "=" * 72)
    print(f"TRACK A SUITE SUMMARY — Model: {args.model} ({n} kernels)")
    print("=" * 72)
    print(f"  compile@k      : {n_comp}/{n} ({100.0 * n_comp / n:.1f}%)")
    print(f"  correct@k      : {n_corr}/{n} ({100.0 * n_corr / n:.1f}%)")
    print(f"  fast_1.0_naive : {f1_naive}/{n} ({100.0 * f1_naive / n:.1f}%)")
    print(f"  fast_0.8_ref   : {f08_ref}/{n} ({100.0 * f08_ref / n:.1f}%)")
    print(f"  fast_1.0_ref   : {f1_ref}/{n} ({100.0 * f1_ref / n:.1f}%)")
    print(f"  Mean SOTA Score: {avg_sota:.2f} / 100")
    print("=" * 72)

    build_leaderboard(device=args.device, write_scorecards=False)


# ---------------------------------------------------------------------------
# Track B — Iterative Agentic Kernel Optimization Engine (`kernel-lab`)
# ---------------------------------------------------------------------------

def _load_seed_code(kid: str, seed_from: str, spec: dict) -> tuple[str, str]:
    kdir = KERNELS_DIR / kid
    if seed_from == "scratch":
        return "", ""
    if seed_from == "ref":
        p = kdir / "ref_tuned.cpp"
        return (p.read_text(), "ref_tuned.cpp") if p.exists() else ("", "")
    if seed_from == "champion":
        p = CHAMPIONS_DIR / kid / "best_candidate.cpp"
        if p.exists():
            return p.read_text(), f"champions/{kid}/best_candidate.cpp"
        p = kdir / "ref_tuned.cpp"
        return (p.read_text(), "ref_tuned.cpp (fallback: no champion yet)") if p.exists() else ("", "")
    if seed_from == "xpu-serve":
        rel_files: list[str] = []
        for f in spec.get("xpu_serve_seed_files") or []:
            f_clean = str(f).strip()
            if f_clean and f_clean not in rel_files:
                rel_files.append(f_clean)
        if not rel_files:
            ref_str = (spec.get("xpu_serve_ref") or "").split()[0].strip()
            if ref_str:
                rel_files.append(ref_str)

        chunks: list[str] = []
        loaded_names: list[str] = []
        for rel in rel_files:
            p = REPO_ROOT / rel
            if p.exists():
                chunks.append(f"// ==================== {rel} ====================\n{p.read_text().rstrip()}")
                loaded_names.append(rel)

        adapter = kdir / "ref_xpu_serve.cpp"
        if adapter.exists():
            rel_adapter = f"tools/kernel_lab/kernels/{kid}/ref_xpu_serve.cpp"
            chunks.append(f"// ==================== {rel_adapter} (entry-point adapter) ====================\n{adapter.read_text().rstrip()}")
            loaded_names.append("ref_xpu_serve.cpp")

        if chunks:
            combined = "\n\n".join(chunks)
            return combined[:80000], ", ".join(loaded_names)
        p = kdir / "ref_tuned.cpp"
        return (p.read_text(), "ref_tuned.cpp (fallback)") if p.exists() else ("", "")
    return "", ""


def _build_live_xpu_serve_profile(anchors: dict, unit: str) -> str:
    xs = anchors.get("xpu_serve") or {}
    shapes = [s for s in xs.get("shapes", []) if s.get("timed")]
    if not shapes:
        return ""
    lines = [
        f"| Shape | Dimensions | Live `xpu-serve` (us) | Throughput ({unit}) |",
        "|---|---|---:|---:|",
    ]
    for s in shapes:
        lines.append(
            f"| `{s['tag']}` | {s['desc']} | {s['us']:.2f} | {s['throughput']:.1f} |"
        )
    return "\n".join(lines)


def _build_per_shape_feedback(sc: dict, unit: str, anchors: dict | None = None) -> str:
    xs_map: dict[str, float] = {}
    if anchors and anchors.get("xpu_serve"):
        for s in anchors["xpu_serve"].get("shapes", []):
            if s.get("timed") and s.get("us", 0) > 0:
                xs_map[s["tag"]] = float(s["us"])

    has_xs = bool(xs_map)
    if has_xs:
        lines = [
            f"| Shape | Dimensions | Time (us) | Throughput ({unit}) | % HW Peak | Ref (us) | Live XS (us) | vs Live XS |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            f"| Shape | Dimensions | Time (us) | Throughput ({unit}) | % HW Peak | Ref (us) | % of Ref |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    for p in sc.get("per_shape", []):
        if has_xs:
            xs_u = xs_map.get(p["tag"], 0.0)
            vs_xs = f"{100.0 * xs_u / p['us']:.1f}%" if (xs_u > 0 and p["us"] > 0) else "—"
            xs_s = f"{xs_u:.2f}" if xs_u > 0 else "—"
            lines.append(
                f"| `{p['tag']}` | {p['desc']} | {p['us']:.2f} | {p['throughput']:.1f} | "
                f"{p['pct_hw_peak']:.1f}% | {p['ref_us']:.2f} | {xs_s} | {vs_xs} |"
            )
        else:
            lines.append(
                f"| `{p['tag']}` | {p['desc']} | {p['us']:.2f} | {p['throughput']:.1f} | "
                f"{p['pct_hw_peak']:.1f}% | {p['ref_us']:.2f} | {p['pct_of_ref']:.1f}% |"
            )
    if sc.get("per_shape"):
        if has_xs:
            weakest = min(
                sc["per_shape"],
                key=lambda x: (xs_map.get(x["tag"], 0.0) / x["us"]) if (x["us"] > 0 and xs_map.get(x["tag"], 0.0) > 0) else 9999.0,
            )
            xs_u = xs_map.get(weakest["tag"], 0.0)
            vs_xs = (100.0 * xs_u / weakest["us"]) if (xs_u > 0 and weakest["us"] > 0) else 0.0
            lines.append(
                f"\nSlowest relative bottleneck vs live `xpu-serve`: `{weakest['tag']}` ({weakest['desc']}) at "
                f"{weakest['us']:.2f} us vs live `{xs_u:.2f} us` ({vs_xs:.1f}% of live, {weakest['pct_hw_peak']:.1f}% HW peak)."
            )
        else:
            weakest = min(sc["per_shape"], key=lambda x: x["pct_of_ref"] if x["pct_of_ref"] > 0 else 9999.0)
            lines.append(
                f"\nSlowest relative bottleneck: `{weakest['tag']}` ({weakest['desc']}) at "
                f"{weakest['us']:.2f} us ({weakest['pct_of_ref']:.1f}% of ref, {weakest['pct_hw_peak']:.1f}% HW peak)."
            )
    return "\n".join(lines)


def run_track_b_optimize(
    model: str,
    kid: str,
    rounds: int,
    seed_from: str,
    xmx_header: bool,
    promote: bool,
    timeout: int,
    device: str,
    label: str | None = None,
    gpu_id: int | None = None,
    cooldown: int = 30,
    slot_label: str | None = None,
) -> dict:
    kid = resolve_kernel_id(kid)
    kdir = KERNELS_DIR / kid
    spec = load_kernel_spec(kid)
    dev = load_device_profile(device)
    selector, lock_file = resolve_gpu(dev, gpu_id)
    unit = spec["metric_unit"]

    ap = kdir / "anchors.json"
    if not ap.exists():
        sys.exit(f"Missing {ap}; run `python3 kernel_lab.py calibrate {kid}` first.")
    anchors = json.loads(ap.read_text())
    prompt_text = (kdir / "prompt.md").read_text()

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")
    slot_part = f"{slot_label}_" if slot_label else ""
    run_id = label or f"tb_{kid}_{slot_part}{model_slug}_{ts}"
    rdir = TRACK_B_DIR / run_id
    rdir.mkdir(parents=True, exist_ok=True)

    slot_tag = f" | {slot_label}" if slot_label else ""
    print(f"[Track B | {kid}{slot_tag}] Preparing harness ({device}, {selector})...", flush=True)
    build_harness(selector, kdir, spec)

    sys_prompt = (
        "You are an expert Intel Xe2 (Battlemage / Arc Pro B60) GPU kernel performance engineer "
        "working in `xpu-serve` Kernel Lab (Track B — iterative profiling-guided optimization). "
        "Your goal is to write a 100% correct, general dynamic-shape SYCL 2020 kernel that beats the "
        "current production baseline on real hardware across all shapes. "
        "Always output your complete, self-contained C++ file inside a single <code>...</code> block."
    )

    xmx_block = ""
    if xmx_header:
        xmx_txt = (COMMON_DIR / "xmx_intrinsics.hpp").read_text()
        xmx_device_part = xmx_txt.split("#else")[0].rstrip()
        xmx_block = (
            "\n\n## Optional Xe2 XMX & 2D Block-Load Intrinsics Header Available\n"
            "You may `#include \"xmx_intrinsics.hpp\"` directly in your solution (requires `[[sycl::reqd_sub_group_size(16)]]`).\n"
            "```cpp\n" + xmx_device_part + "\n```\n"
        )

    naive_us, tuned_us, _, tuned_tp = get_anchor_gmeans(anchors)
    xs_us, xs_tp = get_live_xpu_serve_gmean(anchors)
    seed_code, seed_label = _load_seed_code(kid, seed_from, spec)

    # Round 1 initial prompt
    target_line = (
        f"- Current `ref_tuned`: `{tuned_us:.2f} us` ({tuned_tp:.1f} {unit})\n"
        + (f"- Current live `xpu-serve`: `{xs_us:.2f} us` ({xs_tp:.1f} {unit})\n" if xs_us > 0 else "")
    )
    seed_block = ""
    if seed_code:
        if seed_from == "xpu-serve":
            live_prof = _build_live_xpu_serve_profile(anchors, unit)
            live_prof_block = (
                f"\nMeasured per-shape profile of this live `xpu-serve` implementation on `{dev['name']}`:\n{live_prof}\n"
                if live_prof
                else ""
            )
            xmx_note = (
                " Use `#include \"xmx_intrinsics.hpp\"` (types live in `klab_xmx::`) instead of `backend/sycl/core/sycl_xmx.h`."
                if xmx_header
                else ""
            )
            seed_block = (
                f"\n\n## Current Live `xpu-serve` Production Implementation (`{seed_label}`)\n"
                f"Below is our **actual live production `xpu-serve` implementation** as-is (`{xs_us:.2f} us` / `{xs_tp:.1f} {unit}` gmean).{live_prof_block}\n"
                f"Your task: **start from this optimized production implementation, adapt it into a single self-contained `.cpp` file "
                f"implementing `{spec['entry_symbol']}` (matching `kernel_api.hpp`), and modify/optimize it to be strictly faster than `{xs_us:.2f} us`** "
                f"while preserving 100% correctness across all dynamic and hidden odd/unaligned shapes.\n"
                f"**Standalone compilation rules (CRITICAL):**\n"
                f"- Do NOT `#include \"backend/sycl/...\"` or reference `xs::sycl_be` — internal `xpu-serve` headers are forbidden and will fail static check.\n"
                f"- Include only `#include \"kernel_api.hpp\"`, standard C++/SYCL headers (`<sycl/sycl.hpp>`),{xmx_note}\n"
                f"- Inline only the parts needed for `{spec['entry_symbol']}` (note: `syclex = sycl::ext::oneapi::experimental`, `intelex = sycl::ext::intel::experimental`, "
                f"`launch_wide` in `sycl_quant_gemm.cpp` is `launch_tiles<1, 256, ...>`, and `ceil_div(a, b) = (a + b - 1) / b`).\n"
                f"```cpp\n{seed_code}\n```\n"
            )
        else:
            seed_block = (
                f"\n\n## Starting Seed Implementation (`{seed_label}`)\n"
                f"Study this working implementation and engineer a strictly faster version for Intel Arc Pro B60 (Xe2) "
                f"while preserving 100% correctness across all dynamic and hidden odd/unaligned shapes:\n"
                f"```cpp\n{seed_code}\n```\n"
            )

    cur_prompt = (
        f"{prompt_text}\n\n---\n\n"
        f"## Track B Optimization Brief (Round 1 / {rounds})\n"
        f"Hardware: `{dev['name']}` ({dev['arch']}, Peak BW `{dev['peak_gbs']} GB/s`, Peak FP16 `{dev['peak_fp16_tflops']} TFLOPS`).\n"
        f"Baselines to beat:\n{target_line}"
        f"{xmx_block}{seed_block}\n"
        f"Return your complete C++ implementation inside a single `<code>...</code>` block."
    )

    rounds_log = []
    total_usage = {"input": 0, "output": 0, "cacheRead": 0, "reasoning": 0, "totalTokens": 0, "cost": 0.0}
    total_llm_sec = 0.0
    best_round = None  # dict(round, gmean_us, code, eval, scoring)
    model_resolved = None

    for rnd in range(1, rounds + 1):
        print(f"\n=== [Track B | {kid}] Round {rnd}/{rounds}: querying {model} ===", flush=True)
        resp = call_pi(model, sys_prompt, cur_prompt, timeout=timeout)
        total_llm_sec += resp.get("seconds", 0.0)
        if resp.get("model_resolved"):
            model_resolved = resp["model_resolved"]
        for k in total_usage:
            total_usage[k] += (resp.get("usage") or {}).get(k, 0) or 0

        (rdir / f"round_{rnd}_response.md").write_text(resp.get("text", ""))
        if resp.get("thinking"):
            (rdir / f"round_{rnd}_thinking.md").write_text(resp["thinking"])

        if resp.get("error") and not resp.get("text", "").strip():
            ev = {"stage": "llm", "compile_ok": False, "all_correct": False, "error": resp["error"]}
            code = None
        else:
            code, ex_err = extract_code_block(resp.get("text", ""))
            if not code:
                ev = {"stage": "extract", "compile_ok": False, "all_correct": False, "error": ex_err}
            else:
                cpp_file = rdir / f"round_{rnd}_candidate.cpp"
                cpp_file.write_text(code)
                print(f"  Extracted {len(code.splitlines())} lines -> compiling & benchmarking ({selector})...", flush=True)
                ev = eval_cpp_local(
                    selector, lock_file, kdir, spec, cpp_file,
                    f"{run_id}_r{rnd}", allow_xmx_header=xmx_header,
                )

        sc = compute_score(ev, anchors, spec, dev, sota_us=tuned_us)
        err_short = _short_error(ev)
        is_new_best = False
        u_rnd = resp.get("usage") or {}
        tok_str = (
            f"tokens: in={u_rnd.get('input', 0)} out={u_rnd.get('output', 0)} "
            f"reasoning={u_rnd.get('reasoning', 0)} cache_read={u_rnd.get('cacheRead', 0)} "
            f"total={u_rnd.get('totalTokens', 0)} (${float(u_rnd.get('cost', 0.0) or 0.0):.4f})"
        )
        if ev.get("compile_ok") and ev.get("all_correct") and sc["gmean_us"] > 0:
            if best_round is None or sc["gmean_us"] < best_round["gmean_us"]:
                is_new_best = True
                best_round = {
                    "round": rnd,
                    "gmean_us": sc["gmean_us"],
                    "code": code,
                    "eval": ev,
                    "scoring": sc,
                }
            print(
                f"  Round {rnd}: PASS | {sc['gmean_us']:.2f} us | {sc['gmean_throughput']:.1f} {unit} "
                f"({100.0 * sc['ratio_vs_ref']:.1f}% of ref){'  <-- NEW BEST' if is_new_best else ''}\n"
                f"    {tok_str}",
                flush=True,
            )
        else:
            print(f"  Round {rnd}: FAIL ({ev.get('stage')}): {err_short}\n    {tok_str}", flush=True)

        rounds_log.append({
            "round": rnd,
            "llm_seconds": resp.get("seconds", 0.0),
            "usage": resp.get("usage", {}),
            "stage": ev.get("stage"),
            "compile_ok": ev.get("compile_ok", False),
            "all_correct": ev.get("all_correct", False),
            "error_short": err_short,
            "is_new_best": is_new_best,
            "scoring": sc,
        })

        if rnd < rounds:
            if cooldown > 0:
                print(f"  [Cooldown] Waiting {cooldown}s before Round {rnd + 1}/{rounds}...", flush=True)
                time.sleep(cooldown)
            # Build trajectory summary + profiling feedback for next round
            traj_lines = ["| Round | Status | gmean (us) | Throughput | % of Ref | Note |", "|---:|:---:|---:|---:|---:|---|"]
            for rl in rounds_log:
                st = "PASS" if rl["all_correct"] else f"FAIL({rl['stage']})"
                us_s = f"{rl['scoring']['gmean_us']:.2f}" if rl["all_correct"] else "—"
                tp_s = f"{rl['scoring']['gmean_throughput']:.1f} {unit}" if rl["all_correct"] else "—"
                rf_s = f"{100.0 * rl['scoring']['ratio_vs_ref']:.1f}%" if rl["all_correct"] else "—"
                nt = "BEST" if rl["is_new_best"] else rl["error_short"][:60]
                traj_lines.append(f"| {rl['round']} | {st} | {us_s} | {tp_s} | {rf_s} | {nt} |")

            if ev.get("compile_ok") and ev.get("all_correct"):
                vs_xs_note = (
                    f", `{100.0 * xs_us / sc['gmean_us']:.1f}%` of live `xpu-serve`"
                    if (xs_us > 0 and sc["gmean_us"] > 0)
                    else ""
                )
                last_fb = (
                    f"Round {rnd} **PASSED** all shapes: `{sc['gmean_us']:.2f} us` (`{sc['gmean_throughput']:.1f} {unit}`, "
                    f"`{100.0 * sc['ratio_vs_ref']:.1f}%` of `ref_tuned`{vs_xs_note}).\n\n"
                    f"Per-shape profile:\n{_build_per_shape_feedback(sc, unit, anchors=anchors)}\n"
                )
            else:
                fk, ed = _format_failure_feedback(ev)
                last_fb = f"Round {rnd} **FAILED** ({fk}):\n```\n{ed}\n```\n"

            anchor_code = best_round["code"] if best_round else (code or seed_code)
            anchor_label = (
                f"Best valid kernel so far (Round {best_round['round']}, {best_round['gmean_us']:.2f} us)"
                if best_round
                else (f"Round {rnd} attempt" if code else seed_label)
            )
            cur_prompt = (
                f"{prompt_text}\n\n---\n\n"
                f"## Track B Profiling Feedback (Preparing Round {rnd + 1} / {rounds})\n\n"
                f"Baselines:\n{target_line}\n"
                f"### Trajectory So Far\n" + "\n".join(traj_lines) + "\n\n"
                f"### Round {rnd} Result\n{last_fb}\n"
                f"### Current Reference Code to Improve (`{anchor_label}`)\n"
                f"<code>\n{anchor_code}\n</code>\n"
                f"{xmx_block}\n"
                f"Analyze the slowest shapes and architectural bottlenecks on Intel Xe2 (coalescing, vector width, "
                f"sub-group size 16 vs 32, SLM bank conflicts, register pressure/occupancy, loop unrolling, prefetching, "
                f"kernel fusion, or DPAS/XMX if applicable). Make a concrete, high-impact optimization and return the "
                f"complete C++ file inside a single `<code>...</code>` block."
            )

    now_iso = dt.datetime.now().isoformat(timespec="seconds")
    best_cpp = rdir / "best_candidate.cpp"
    is_port = False
    promoted = False
    if best_round:
        best_cpp.write_text(best_round["code"])
        target_us = xs_us if xs_us > 0 else tuned_us
        is_port = best_round["gmean_us"] < target_us

    campaign = {
        "schema_version": 2,
        "track": "B",
        "run_id": run_id,
        "timestamp": now_iso,
        "device_profile": device,
        "kernel": kid,
        "level": spec["level"],
        "model": model,
        "model_resolved": model_resolved,
        "seed_from": seed_from,
        "xmx_header": xmx_header,
        "max_rounds": rounds,
        "rounds_completed": len(rounds_log),
        "total_llm_seconds": round(total_llm_sec, 1),
        "total_usage": total_usage,
        "is_port_candidate": is_port,
        "promoted_champion": False,
        "best": (
            {
                "round": best_round["round"],
                "gmean_us": best_round["gmean_us"],
                "scoring": best_round["scoring"],
            }
            if best_round
            else None
        ),
        "rounds": rounds_log,
    }
    round_trajectory = [
        {
            "round": r["round"],
            "compile_ok": bool(r["compile_ok"]),
            "all_correct": bool(r["all_correct"]),
            "gmean_us": round(float((r.get("scoring") or {}).get("gmean_us", 0.0)), 3) if r["all_correct"] else 0.0,
            "throughput": round(float((r.get("scoring") or {}).get("gmean_throughput", 0.0)), 2) if r["all_correct"] else 0.0,
            "tokens": {
                "input": int((r.get("usage") or {}).get("input", 0) or 0),
                "output": int((r.get("usage") or {}).get("output", 0) or 0),
                "reasoning": int((r.get("usage") or {}).get("reasoning", 0) or 0),
                "cacheRead": int((r.get("usage") or {}).get("cacheRead", 0) or 0),
                "total": int((r.get("usage") or {}).get("totalTokens", 0) or 0),
                "cost": round(float((r.get("usage") or {}).get("cost", 0.0) or 0.0), 4),
            },
            "error_short": r.get("error_short", ""),
        }
        for r in rounds_log
    ]

    if best_round and promote:
        campaign["promoted_champion"] = True
        cand_report_md = format_track_b_report(campaign, anchors, spec, dev)
        promoted, _ = maybe_promote_champion(
            kid, "B", run_id, model, now_iso, best_round["eval"], best_cpp, cand_report_md,
            trajectory=round_trajectory, anchors=anchors, spec=spec,
        )
        campaign["promoted_champion"] = promoted
    report_md = format_track_b_report(campaign, anchors, spec, dev)

    (rdir / "campaign.json").write_text(json.dumps(campaign, indent=2) + "\n")
    (rdir / "report.md").write_text(report_md)

    # Append compact summary (including per-round trajectory) to committed track_b_summary.json
    tb_list = []
    if TRACK_B_SUMMARY_FILE.exists():
        try:
            tb_list = json.loads(TRACK_B_SUMMARY_FILE.read_text())
        except Exception:
            tb_list = []
    tb_list.append({
        "run_id": run_id,
        "slot": slot_label or "",
        "timestamp": now_iso,
        "kernel": kid,
        "model": model,
        "seed_from": seed_from,
        "xmx_header": xmx_header,
        "rounds": rounds,
        "best_round": best_round["round"] if best_round else None,
        "best_gmean_us": best_round["gmean_us"] if best_round else 0.0,
        "best_throughput": best_round["scoring"]["gmean_throughput"] if best_round else 0.0,
        "ratio_vs_ref": best_round["scoring"]["ratio_vs_ref"] if best_round else 0.0,
        "ratio_vs_xpu_serve": best_round["scoring"]["ratio_vs_xpu_serve"] if best_round else 0.0,
        "is_port_candidate": is_port,
        "promoted_champion": promoted,
        "cost": round(total_usage["cost"], 4),
        "round_trajectory": round_trajectory,
    })
    TRACK_B_SUMMARY_FILE.write_text(json.dumps(tb_list, indent=2) + "\n")
    build_leaderboard(device=device, write_scorecards=False)

    print("\n" + report_md)
    if promoted:
        print(f"[CHAMPION PROMOTED] Updated results/champions/{kid}/best_candidate.cpp")
    if is_port:
        print(f"[PORT CANDIDATE FOR xpu-serve] Target: {spec.get('xpu_serve_ref', 'n/a')}")
    print(f"Saved Track B campaign (gitignored) to {rdir}")
    return campaign


def run_track_b_multi(
    models: list[str],
    kid: str,
    rounds: int,
    seed_from: str,
    xmx_header: bool,
    promote: bool,
    timeout: int,
    device: str,
    label: str | None = None,
    gpu_id: int | None = None,
    cooldown: int = 30,
) -> list[dict]:
    """Run Track B sequentially across M models (duplicates allowed), with a cooldown between each model."""
    campaigns: list[dict] = []
    total = len(models)
    for idx, model in enumerate(models, 1):
        slot = f"m{idx}"
        run_label = f"{label}_{slot}" if label else None
        print(f"\n{'=' * 78}", flush=True)
        print(f"[Track B Multi | {slot}/{total}] Kernel={kid} | Model={model} | Rounds={rounds} | Seed={seed_from}", flush=True)
        print(f"{'=' * 78}", flush=True)
        camp = run_track_b_optimize(
            model=model,
            kid=kid,
            rounds=rounds,
            seed_from=seed_from,
            xmx_header=xmx_header,
            promote=promote,
            timeout=timeout,
            device=device,
            label=run_label,
            gpu_id=gpu_id,
            cooldown=cooldown,
            slot_label=slot,
        )
        campaigns.append(camp)
        if idx < total and cooldown > 0:
            print(f"\n[Cooldown] Waiting {cooldown}s before next model (m{idx + 1}/{total}: {models[idx]})...", flush=True)
            time.sleep(cooldown)

    print(f"\n{'=' * 78}")
    print(f"TRACK B MULTI-MODEL SUMMARY — Kernel: {kid} ({total} runs, {rounds} rounds each)")
    print(f"{'=' * 78}")
    print(f"{'Slot':4s} {'Model':38s} {'Best us':>9s} {'Best Rnd':>8s} {'Port?':>6s} {'Cost':>8s}  Round Trajectory")
    print("-" * 110)
    for idx, camp in enumerate(campaigns, 1):
        best = camp.get("best") or {}
        b_us = f"{best['gmean_us']:.2f}" if best else "FAIL"
        b_rnd = str(best.get("round", "—")) if best else "—"
        port = "YES!" if camp.get("is_port_candidate") else "no"
        cost = f"${camp.get('total_usage', {}).get('cost', 0.0):.3f}"
        r_parts = []
        for r in camp.get("rounds", []):
            if r["all_correct"]:
                r_parts.append(f"R{r['round']}:{r['scoring']['gmean_us']:.1f}us")
            else:
                r_parts.append(f"R{r['round']}:FAIL({r['stage']})")
        print(f"m{idx:<3d} {camp['model']:38s} {b_us:>9s} {b_rnd:>8s} {port:>6s} {cost:>8s}  {' -> '.join(r_parts)}")
    print(f"{'=' * 78}")
    return campaigns

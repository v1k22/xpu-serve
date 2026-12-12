"""Native local execution on Intel GPUs using oneAPI DPC++ (`icpx`) and per-GPU flock."""
from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from .config import COMMON_DIR, REPO_ROOT
from .llm import static_check_code

CACHE_ROOT = Path(os.environ.get("KERNEL_LAB_CACHE_DIR", "/tmp/xpu_serve_kernel_lab"))


def _sycl_shell_cmd(cmd_args: list[str]) -> list[str]:
    """Wrap a SYCL compiler/runner command with the local oneAPI environment if needed."""
    if shutil.which("icpx"):
        return cmd_args
    if shutil.which("xs-env"):
        return ["xs-env", *cmd_args]
    setvars = Path("/opt/intel/oneapi/setvars.sh")
    if setvars.exists():
        joined = " ".join(shlex.quote(a) for a in cmd_args)
        return ["bash", "-lc", f"source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && {joined}"]
    raise RuntimeError(
        "Could not find `icpx` in PATH, `xs-env`, or `/opt/intel/oneapi/setvars.sh`. "
        "Please install Intel oneAPI DPC++ or source setvars.sh before running kernel_lab.py."
    )


def _run_cmd(
    cmd_args: list[str],
    selector: str,
    cwd: Path | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess:
    env = {**os.environ, "ONEAPI_DEVICE_SELECTOR": selector}
    wrapped = _sycl_shell_cmd(cmd_args)
    return subprocess.run(
        wrapped,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class _FileLock:
    def __init__(self, path: Path):
        self.path = path
        self._fp = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "w")
        fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fp is not None:
            try:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            finally:
                self._fp.close()
                self._fp = None


def _harness_obj_path(kid: str) -> Path:
    return CACHE_ROOT / "kernels" / kid / "harness.o"


def build_harness(selector: str, kdir: Path, spec: dict) -> str:
    """Compile and cache harness.o for a kernel locally."""
    if os.environ.get("KERNEL_LAB_EVAL_CMD"):
        return "HARNESS_EXTERNAL"
    kid = kdir.name
    common_h = COMMON_DIR / "bench_common.hpp"
    api_h = kdir / "kernel_api.hpp"
    harness_cpp = kdir / "harness.cpp"
    compile_flags = list(spec.get("compile_flags") or [])

    h = hashlib.sha256()
    h.update(common_h.read_bytes())
    h.update(api_h.read_bytes())
    h.update(harness_cpp.read_bytes())
    h.update(" ".join(compile_flags).encode("utf-8"))
    combined_sha = h.hexdigest()[:16]

    out_dir = CACHE_ROOT / "kernels" / kid
    out_dir.mkdir(parents=True, exist_ok=True)
    obj_path = out_dir / "harness.o"
    sha_path = out_dir / "harness.sha"
    lock_path = CACHE_ROOT / "locks" / f"harness_{kid}.lock"

    with _FileLock(lock_path):
        if obj_path.exists() and sha_path.exists() and sha_path.read_text().strip() == combined_sha:
            return "HARNESS_CACHED"

        cmd = [
            "icpx", "-fsycl", "-O2", "-std=c++20",
            *compile_flags,
            f"-I{COMMON_DIR}",
            f"-I{kdir}",
            "-c", str(harness_cpp),
            "-o", str(obj_path),
        ]
        proc = _run_cmd(cmd, selector=selector, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to build harness for {kid} (exit={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        sha_path.write_text(combined_sha + "\n")
        return "HARNESS_BUILT"


def _extract_compile_errors(log_text: str) -> str:
    lines = log_text.splitlines()
    matched: list[str] = []
    for i, ln in enumerate(lines):
        if "error:" in ln or "fatal error:" in ln:
            matched.extend(lines[i : min(i + 3, len(lines))])
    if matched:
        return "\n".join(matched)[:3000]
    return log_text[:3000]


def eval_cpp_local(
    selector: str,
    lock_file: str,
    kdir: Path,
    spec: dict,
    cpp_path: Path,
    tag: str,
    allow_xmx_header: bool = False,
) -> dict:
    """Compile and execute an isolated candidate locally (NEVER links xpu-serve libraries)."""
    kid = kdir.name
    code = cpp_path.read_text()
    ok_static, err_static = static_check_code(code, spec, allow_xmx_header=allow_xmx_header)
    if not ok_static:
        return {
            "stage": "static_check",
            "compile_ok": False,
            "all_correct": False,
            "error": err_static,
        }

    eval_hook = os.environ.get("KERNEL_LAB_EVAL_CMD")
    if eval_hook:
        hook_cmd = [
            *shlex.split(eval_hook),
            kid,
            str(cpp_path),
            selector,
            "1" if allow_xmx_header else "0",
        ]
        try:
            proc = subprocess.run(hook_cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return {
                "stage": "runtime",
                "compile_ok": False,
                "all_correct": False,
                "error": "External evaluator timed out after 300s.",
            }
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m_eval = re.search(r"KERNEL_LAB_EVAL_JSON:(\{.*\})", out)
        if m_eval:
            return json.loads(m_eval.group(1))
        m_bench = re.search(r"SYCL_BENCH_JSON:(\{.*\})", out)
        if m_bench:
            payload = json.loads(m_bench.group(1))
            payload["stage"] = "done"
            payload["compile_ok"] = True
            return payload
        return {
            "stage": "runtime",
            "compile_ok": False,
            "all_correct": False,
            "error": f"External evaluator produced no JSON (exit={proc.returncode}):\n{out[-3000:]}",
        }

    harness_o = _harness_obj_path(kid)
    if not harness_o.exists():
        build_harness(selector, kdir, spec)

    compile_flags = list(spec.get("compile_flags") or [])
    work_dir = CACHE_ROOT / "work" / f"{tag}_{os.getpid()}"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        cand_cpp = work_dir / "candidate.cpp"
        shutil.copy2(cpp_path, cand_cpp)
        runner = work_dir / "runner"

        inc_flags = [f"-I{kdir}"]
        if allow_xmx_header:
            inc_flags.append(f"-I{COMMON_DIR}")

        comp_cmd = [
            "icpx", "-fsycl", "-O2", "-std=c++20",
            *compile_flags,
            "-Wno-deprecated-declarations",
            *inc_flags,
            str(cand_cpp),
            str(harness_o),
            "-o", str(runner),
        ]
        try:
            comp = _run_cmd(comp_cmd, selector=selector, cwd=work_dir, timeout=90)
        except subprocess.TimeoutExpired:
            return {
                "stage": "compile",
                "compile_ok": False,
                "all_correct": False,
                "error": "Compilation timed out after 90s.",
            }

        if comp.returncode != 0:
            combined = (comp.stdout or "") + "\n" + (comp.stderr or "")
            return {
                "stage": "compile",
                "compile_ok": False,
                "all_correct": False,
                "error": _extract_compile_errors(combined),
            }

        # Run exclusively on the assigned GPU under per-card flock
        with _FileLock(Path(lock_file)):
            try:
                run = _run_cmd([str(runner)], selector=selector, cwd=work_dir, timeout=120)
            except subprocess.TimeoutExpired:
                return {
                    "stage": "runtime",
                    "compile_ok": True,
                    "all_correct": False,
                    "error": "Execution timed out after 120s (exit=124).",
                }

        out = (run.stdout or "") + "\n" + (run.stderr or "")
        m = re.search(r"SYCL_BENCH_JSON:(\{.*\})", out)
        if not m:
            return {
                "stage": "runtime",
                "compile_ok": True,
                "all_correct": False,
                "error": f"No SYCL_BENCH_JSON output (exit={run.returncode}):\n{out[-3000:]}",
            }

        payload = json.loads(m.group(1))
        payload["stage"] = "done"
        payload["compile_ok"] = True
        return payload
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def eval_live_xpu_serve_ref(
    selector: str,
    lock_file: str,
    kid: str,
    spec: dict,
) -> dict:
    """Trusted-only: compile & run ref_xpu_serve.cpp directly against live xpu-serve HEAD sources.

    Compiles `spec["xpu_serve_sources"]` directly from `REPO_ROOT` in parallel with SHA-keyed
    object caching under `<CACHE_ROOT>/xpu_serve_live_cache/<tree_sha>/`, links with
    `ref_xpu_serve.cpp` + `harness.o`, and executes under the per-card GPU flock.
    Never used for untrusted LLM candidates.
    """
    xs_srcs = spec.get("xpu_serve_sources") or []
    if not xs_srcs:
        return {
            "stage": "live_xpu_serve",
            "compile_ok": False,
            "all_correct": False,
            "error": f"spec.json for {kid} must list `xpu_serve_sources` for live xpu-serve calibration.",
        }

    kdir = REPO_ROOT / "tools" / "kernel_lab" / "kernels" / kid
    ref_cpp = kdir / "ref_xpu_serve.cpp"
    if not ref_cpp.exists():
        return {
            "stage": "live_xpu_serve",
            "compile_ok": False,
            "all_correct": False,
            "error": f"Missing {ref_cpp}",
        }

    harness_o = _harness_obj_path(kid)
    if not harness_o.exists():
        build_harness(selector, kdir, spec)

    compile_flags = list(spec.get("compile_flags") or [])

    # Deterministic content hash over `src/` + compile_flags for safe .o reuse across kernels
    h = hashlib.sha256()
    h.update(" ".join(compile_flags).encode("utf-8"))
    for p in sorted((REPO_ROOT / "src").rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(REPO_ROOT)).encode("utf-8"))
            h.update(p.read_bytes())
    tree_sha = h.hexdigest()[:16]

    obj_cache = CACHE_ROOT / "xpu_serve_live_cache" / tree_sha
    obj_cache.mkdir(parents=True, exist_ok=True)
    src_inc = [
        f"-I{REPO_ROOT / 'src'}",
        f"-I{REPO_ROOT / 'third_party'}",
    ]

    def _compile_tu(rel_src: str) -> tuple[Path, str | None]:
        src_path = REPO_ROOT / rel_src
        obj_name = rel_src.replace("/", "_") + ".o"
        obj_path = obj_cache / obj_name
        lock_path = CACHE_ROOT / "locks" / f"obj_{tree_sha}_{obj_name}.lock"
        with _FileLock(lock_path):
            if obj_path.exists():
                return obj_path, None
            tmp_obj = obj_cache / f".{obj_name}.{os.getpid()}.tmp.o"
            cmd = [
                "icpx", "-fsycl", "-O2", "-std=c++20",
                *compile_flags,
                "-Wno-deprecated-declarations", "-Wno-psabi",
                *src_inc,
                "-c", str(src_path),
                "-o", str(tmp_obj),
            ]
            try:
                proc = _run_cmd(cmd, selector=selector, timeout=180)
            except subprocess.TimeoutExpired:
                tmp_obj.unlink(missing_ok=True)
                return obj_path, f"Compilation of {rel_src} timed out after 180s."
            if proc.returncode != 0:
                tmp_obj.unlink(missing_ok=True)
                return obj_path, f"Compile failed for {rel_src}:\n{proc.stdout}\n{proc.stderr}"
            os.replace(tmp_obj, obj_path)
            return obj_path, None

    obj_paths: list[Path] = []
    max_workers = min(len(xs_srcs), max(1, (os.cpu_count() or 4) // 2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_compile_tu, s) for s in xs_srcs]
        for fut in futs:
            obj_p, err = fut.result()
            if err:
                return {
                    "stage": "live_xpu_serve",
                    "compile_ok": False,
                    "all_correct": False,
                    "error": err[-3000:],
                }
            obj_paths.append(obj_p)

    with tempfile.TemporaryDirectory(prefix=f"xs_live_{kid}_") as td:
        runner = Path(td) / f"runner_{kid}"
        link_cmd = [
            "icpx", "-fsycl", "-O2", "-std=c++20",
            *compile_flags,
            "-Wno-deprecated-declarations", "-Wno-psabi",
            *src_inc,
            f"-I{kdir}",
            str(ref_cpp),
            *[str(o) for o in obj_paths],
            str(harness_o),
            "-o", str(runner),
        ]
        try:
            comp = _run_cmd(link_cmd, selector=selector, timeout=180)
        except subprocess.TimeoutExpired:
            return {
                "stage": "live_xpu_serve",
                "compile_ok": False,
                "all_correct": False,
                "error": "Live xpu-serve link timed out after 180s.",
            }
        if comp.returncode != 0:
            combined = (comp.stdout or "") + "\n" + (comp.stderr or "")
            return {
                "stage": "live_xpu_serve",
                "compile_ok": False,
                "all_correct": False,
                "error": combined[-3000:],
            }

        with _FileLock(Path(lock_file)):
            try:
                run = _run_cmd([str(runner)], selector=selector, timeout=120)
            except subprocess.TimeoutExpired:
                return {
                    "stage": "live_xpu_serve",
                    "compile_ok": True,
                    "all_correct": False,
                    "error": "Live xpu-serve execution timed out after 120s (exit=124).",
                }

    out = (run.stdout or "") + "\n" + (run.stderr or "")
    m = re.search(r"SYCL_BENCH_JSON:(\{.*\})", out)
    if not m:
        return {
            "stage": "live_xpu_serve",
            "compile_ok": True,
            "all_correct": False,
            "error": f"Live xpu-serve runner produced no SYCL_BENCH_JSON (exit={run.returncode}):\n{out[-3000:]}",
        }
    payload = json.loads(m.group(1))
    payload["stage"] = "done"
    payload["compile_ok"] = True
    return payload

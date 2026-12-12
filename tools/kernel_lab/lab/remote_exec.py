"""Remote execution on Intel GPU hosts via `/usr/local/bin/remote` and isolated `sycl-bench` container."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .config import COMMON_DIR, REPO_ROOT
from .llm import static_check_code


def sh(cmd: list[str], timeout: int = 180, check: bool = False):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def remote_exec_script(host: str, script_text: str, timeout: int = 180) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as tf:
        tf.write(script_text)
        tf_path = tf.name
    try:
        proc = sh(["remote", "exec", host, "bash", "--file", tf_path, str(timeout)], timeout=timeout + 30)
        raw = proc.stdout
        idx = raw.find("[")
        if idx == -1:
            return {"ok": False, "exit_code": proc.returncode, "stdout": raw, "stderr": proc.stderr}
        arr = json.loads(raw[idx:])
        entry = arr[0]
        return {
            "ok": entry.get("status") == "ok" and entry.get("exit_code") == 0,
            "exit_code": entry.get("exit_code", -1),
            "stdout": entry.get("stdout", ""),
            "stderr": entry.get("stderr", ""),
            "elapsed_sec": entry.get("elapsed_sec", 0.0),
        }
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def remote_copy(host: str, local_path: str, remote_path: str, timeout: int = 60):
    proc = sh(["remote", "copy", host, f"{local_path}:{remote_path}", str(timeout)], timeout=timeout + 15)
    raw = proc.stdout
    idx = raw.find("[")
    if idx == -1:
        raise RuntimeError(f"remote copy failed: {raw}\n{proc.stderr}")
    arr = json.loads(raw[idx:])
    if arr[0].get("status") != "ok":
        raise RuntimeError(f"remote copy failed: {arr[0]}")


def sync_and_build_harness(host: str, container: str, selector: str, kdir: Path, spec: dict) -> str:
    kid = kdir.name
    common_h = COMMON_DIR / "bench_common.hpp"
    xmx_h = COMMON_DIR / "xmx_intrinsics.hpp"
    api_h = kdir / "kernel_api.hpp"
    harness_cpp = kdir / "harness.cpp"
    flags_str = " ".join(spec.get("compile_flags") or [])

    h = hashlib.sha256()
    h.update(common_h.read_bytes())
    h.update(api_h.read_bytes())
    h.update(harness_cpp.read_bytes())
    h.update(flags_str.encode("utf-8"))
    combined_sha = h.hexdigest()[:16]

    uid = f"{os.getpid()}_{int(time.time() * 1000) % 1000000}"
    remote_copy(host, str(common_h), f"/tmp/sb_{kid}_{uid}_bench_common.hpp")
    remote_copy(host, str(xmx_h), f"/tmp/sb_{kid}_{uid}_xmx_intrinsics.hpp")
    remote_copy(host, str(api_h), f"/tmp/sb_{kid}_{uid}_kernel_api.hpp")
    remote_copy(host, str(harness_cpp), f"/tmp/sb_{kid}_{uid}_harness.cpp")

    script = f"""#!/usr/bin/env bash
set -euo pipefail
flock -w 180 /tmp/sycl_bench_harness_{kid}.lock bash -c '
set -euo pipefail
docker exec {container} mkdir -p /bench/common /bench/kernels/{kid}
docker cp /tmp/sb_{kid}_{uid}_bench_common.hpp {container}:/bench/common/bench_common.hpp
docker cp /tmp/sb_{kid}_{uid}_xmx_intrinsics.hpp {container}:/bench/common/xmx_intrinsics.hpp
docker cp /tmp/sb_{kid}_{uid}_kernel_api.hpp {container}:/bench/kernels/{kid}/kernel_api.hpp
docker cp /tmp/sb_{kid}_{uid}_harness.cpp {container}:/bench/kernels/{kid}/harness.cpp
rm -f /tmp/sb_{kid}_{uid}_bench_common.hpp /tmp/sb_{kid}_{uid}_xmx_intrinsics.hpp /tmp/sb_{kid}_{uid}_kernel_api.hpp /tmp/sb_{kid}_{uid}_harness.cpp
docker exec {container} bash -lc "
set -euo pipefail
cd /bench/kernels/{kid}
if [ -f harness.o ] && [ -f harness.sha ] && [ \\"\\$(cat harness.sha)\\" = \\"{combined_sha}\\" ]; then
  echo HARNESS_CACHED
else
  echo HARNESS_BUILDING
  env ONEAPI_DEVICE_SELECTOR={selector} xs-env \\
    icpx -fsycl -O2 -std=c++20 {flags_str} -I/bench/common -I/bench/kernels/{kid} -c harness.cpp -o harness.o
  echo \\"{combined_sha}\\" > harness.sha
  echo HARNESS_BUILT
fi
"
'
"""
    res = remote_exec_script(host, script, timeout=180)
    if not res["ok"]:
        raise RuntimeError(f"Failed to build harness on {host}:\n{res['stdout']}\n{res['stderr']}")
    return res["stdout"].strip().splitlines()[-1]


def eval_cpp_on_remote(
    host: str,
    container: str,
    selector: str,
    lock_file: str,
    kdir: Path,
    spec: dict,
    cpp_path: Path,
    tag: str,
    allow_xmx_header: bool = False,
) -> dict:
    """Compile and execute an isolated candidate (NEVER links libxs_backend_sycl.a)."""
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

    flags_str = " ".join(spec.get("compile_flags") or [])
    extra_inc = "-I/bench/common" if allow_xmx_header else ""
    remote_tmp = f"/tmp/sb_cand_{tag}.cpp"
    remote_copy(host, str(cpp_path), remote_tmp)

    script = f"""#!/usr/bin/env bash
set -euo pipefail
WORK=/bench/work/{tag}
docker exec {container} bash -lc "rm -rf $WORK && mkdir -p $WORK"
docker cp {remote_tmp} {container}:$WORK/candidate.cpp
rm -f {remote_tmp}

# Compile (isolated from xpu-serve libs, without holding GPU lock)
set +e
docker exec {container} bash -lc "
  cd $WORK
  timeout -k 5 90 env ONEAPI_DEVICE_SELECTOR={selector} xs-env \\
    icpx -fsycl -O2 -std=c++20 {flags_str} -Wno-deprecated-declarations {extra_inc} -I/bench/kernels/{kid} \\
    candidate.cpp /bench/kernels/{kid}/harness.o -o runner > compile.log 2>&1
"
COMP_RC=$?
set -e

if [ "$COMP_RC" -ne 0 ]; then
  echo "===COMPILE_FAIL_BEGIN==="
  docker exec {container} bash -lc "
    grep -n -A 2 -E 'error:|fatal error:' $WORK/compile.log | head -c 2100 || head -c 2100 $WORK/compile.log
  "
  echo ""
  echo "===COMPILE_FAIL_END==="
  docker exec {container} rm -rf "$WORK"
  exit 10
fi

# Run exclusively on assigned GPU under per-card flock
set +e
RUN_OUT=$(flock -w 180 {lock_file} docker exec {container} bash -lc "
  cd $WORK
  timeout -k 5 120 env ONEAPI_DEVICE_SELECTOR={selector} xs-env ./runner 2>&1
")
RUN_RC=$?
set -e

echo "===RUN_OUTPUT==="
echo "$RUN_OUT"
docker exec {container} rm -rf "$WORK"
exit $RUN_RC
"""
    res = remote_exec_script(host, script, timeout=300)
    out = res["stdout"]

    if "===COMPILE_FAIL_BEGIN===" in out or "===COMPILE_FAIL_END===" in out or res["exit_code"] == 10:
        if "===COMPILE_FAIL_BEGIN===" in out:
            comp_err = out.split("===COMPILE_FAIL_BEGIN===", 1)[1].split("===COMPILE_FAIL_END===", 1)[0].strip()
        else:
            comp_err = out.strip()
        return {
            "stage": "compile",
            "compile_ok": False,
            "all_correct": False,
            "error": comp_err[-3000:],
        }

    m = re.search(r"SYCL_BENCH_JSON:(\{.*\})", out)
    if not m:
        return {
            "stage": "runtime",
            "compile_ok": True,
            "all_correct": False,
            "error": f"No SYCL_BENCH_JSON output (exit={res['exit_code']}):\n{out[-3000:]}\n{res['stderr'][-1000:]}",
        }

    payload = json.loads(m.group(1))
    payload["stage"] = "done"
    payload["compile_ok"] = True
    return payload


def eval_live_xpu_serve_ref(
    host: str,
    container: str,
    selector: str,
    lock_file: str,
    kid: str,
    spec: dict,
) -> dict:
    """Trusted-only: compile & run ref_xpu_serve.cpp directly against live xpu-serve HEAD sources.

    Syncs `src/` + `tools/kernel_lab/kernels/<kid>/ref_xpu_serve.cpp` into `/bench/xpu_serve_live`
    inside the container, compiles `ref_xpu_serve.cpp` + `spec["xpu_serve_sources"]` against the
    cached `harness.o` (~3s, zero OpenSSL/full-tree build dependency), and executes under the
    per-card GPU flock. Never used for untrusted LLM candidates.
    """
    xs_srcs = spec.get("xpu_serve_sources") or []
    if not xs_srcs:
        return {
            "stage": "live_xpu_serve",
            "compile_ok": False,
            "all_correct": False,
            "error": f"spec.json for {kid} must list `xpu_serve_sources` for live xpu-serve calibration.",
        }

    tar_path = Path(tempfile.gettempdir()) / f"xs_klab_live_{os.getpid()}.tar.gz"
    sh([
        "tar", "-czf", str(tar_path),
        "-C", str(REPO_ROOT),
        "--exclude=build*", "--exclude=.git", "--exclude=out",
        "src",
        "third_party/ggml",
        f"tools/kernel_lab/kernels/{kid}/ref_xpu_serve.cpp",
    ], timeout=120, check=True)

    # Compute a deterministic content hash over `src/` + compile_flags so object files
    # in `/bench/xpu_serve_live_cache/<tree_sha>/` can be safely reused across kernels
    # without recompiling shared SYCL translation units on every calibration.
    h = hashlib.sha256()
    flags_str = " ".join(spec.get("compile_flags") or [])
    h.update(flags_str.encode("utf-8"))
    for p in sorted((REPO_ROOT / "src").rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(REPO_ROOT)).encode("utf-8"))
            h.update(p.read_bytes())
    tree_sha = h.hexdigest()[:16]

    remote_tar = f"/tmp/xs_klab_live_{os.getpid()}.tar.gz"
    try:
        remote_copy(host, str(tar_path), remote_tar, timeout=120)
    finally:
        try:
            tar_path.unlink()
        except OSError:
            pass

    srcs_str = " ".join(xs_srcs)
    script = f"""#!/usr/bin/env bash
set -euo pipefail
docker cp {remote_tar} {container}:/bench/xs_live.tar.gz
rm -f {remote_tar}

docker exec -i {container} bash -s <<'INNER_EOF'
set -euo pipefail
rm -rf /bench/xpu_serve_live && mkdir -p /bench/xpu_serve_live
tar -xzf /bench/xs_live.tar.gz -C /bench/xpu_serve_live
rm -f /bench/xs_live.tar.gz
cd /bench/xpu_serve_live

OBJ_DIR="/bench/xpu_serve_live_cache/{tree_sha}"
mkdir -p "$OBJ_DIR"
for old in /bench/xpu_serve_live_cache/*; do
  if [ -d "$old" ] && [ "$old" != "$OBJ_DIR" ]; then rm -rf "$old"; fi
done

OBJS=""
PIDS=()
for s in {srcs_str}; do
  o="$OBJ_DIR/$(echo "$s" | tr "/." "__").o"
  OBJS="$OBJS $o"
  if [ ! -f "$o" ]; then
    (
      timeout -k 5 180 env ONEAPI_DEVICE_SELECTOR={selector} xs-env \
        icpx -fsycl -O2 -std=c++20 {flags_str} -Wno-deprecated-declarations -Wno-psabi \
        -I/bench/xpu_serve_live/src -I/bench/xpu_serve_live/third_party -c "$s" -o "$o.tmp.$$"
      mv -f "$o.tmp.$$" "$o"
    ) &
    PIDS+=($!)
  fi
done

if [ "${{#PIDS[@]}}" -gt 0 ]; then
  for pid in "${{PIDS[@]}}"; do
    wait "$pid"
  done
fi

timeout -k 5 180 env ONEAPI_DEVICE_SELECTOR={selector} xs-env \
  icpx -fsycl -O2 -std=c++20 {flags_str} -Wno-deprecated-declarations -Wno-psabi \
  -I/bench/xpu_serve_live/src -I/bench/xpu_serve_live/third_party -I/bench/kernels/{kid} \
  tools/kernel_lab/kernels/{kid}/ref_xpu_serve.cpp $OBJS \
  /bench/kernels/{kid}/harness.o -o /bench/xpu_serve_live/runner_{kid}
INNER_EOF

set +e
RUN_OUT=$(flock -w 180 {lock_file} docker exec {container} bash -lc "
  timeout -k 5 120 env ONEAPI_DEVICE_SELECTOR={selector} xs-env /bench/xpu_serve_live/runner_{kid} 2>&1
")
RUN_RC=$?
set -e
echo "===LIVE_XS_OUTPUT==="
echo "$RUN_OUT"
exit $RUN_RC
"""
    res = remote_exec_script(host, script, timeout=420)
    out = res["stdout"]
    m = re.search(r"SYCL_BENCH_JSON:(\{.*\})", out)
    if not m:
        return {
            "stage": "live_xpu_serve",
            "compile_ok": False,
            "all_correct": False,
            "error": f"Live xpu-serve ref failed (exit={res['exit_code']}):\n{out[-3000:]}\n{res['stderr'][-1000:]}",
        }
    payload = json.loads(m.group(1))
    payload["stage"] = "done"
    payload["compile_ok"] = True
    return payload

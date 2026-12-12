"""LLM invocation via `pi`, <code> extraction, and static anti-cheat checks."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time

PI_FLAGS = [
    "-p", "--mode", "json", "--no-session", "--no-tools", "--no-skills",
    "--no-extensions", "--no-context-files", "--no-prompt-templates",
]

FORBIDDEN_PATTERNS = [
    (r"#\s*include\s*[<\"](?:oneapi/mkl|mkl|dnnl|oneapi/dnnl)", "external BLAS/DNN library header"),
    (r"\boneapi::mkl\b|\bdnnl::", "external BLAS/DNN library call"),
    (r"#\s*include\s*[<\"](?:backend/sycl/)", "direct xpu-serve internal backend header"),
    (r"\bxs::sycl_be\b", "direct xpu-serve internal namespace call"),
    (r"\b(?:system|popen)\s*\(", "shell execution call"),
    (r"#\s*include\s*<fstream>", "file I/O header"),
    (r"\bint\s+main\s*\(", "forbidden main() definition"),
]


def static_check_code(code: str, spec: dict, allow_xmx_header: bool = False) -> tuple[bool, str]:
    for pat, reason in FORBIDDEN_PATTERNS:
        if re.search(pat, code):
            return False, f"Static check rejected candidate: {reason} (matched `{pat}`)"
    if not allow_xmx_header and re.search(r'#\s*include\s*[<"]xmx_intrinsics\.hpp[>"]', code):
        return False, "Static check rejected candidate: `xmx_intrinsics.hpp` is only permitted in Track B (`--xmx-header`)"
    entry = spec.get("entry_symbol")
    if entry and not re.search(rf"\b{re.escape(entry)}\b", code):
        return False, f"Static check rejected candidate: missing required function `{entry}`"
    return True, ""


def extract_code_block(text: str) -> tuple[str | None, str]:
    matches = re.findall(r"<code>\s*(.*?)\s*</code>", text, flags=re.S | re.I)
    if not matches:
        return None, "No <code>...</code> block found in model response."
    code = matches[-1].strip()
    code = re.sub(r"^```[a-zA-Z0-9_+-]*\s*\n", "", code)
    code = re.sub(r"\n```\s*$", "", code)
    code = code.strip() + "\n"
    if not code.strip():
        return None, "Empty <code>...</code> block."
    return code, ""


def call_pi(model: str, system_prompt: str, prompt: str, timeout: int = 900) -> dict:
    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fsp, \
         tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fp:
        fsp.write(system_prompt)
        fp.write(prompt)
        sp_path, p_path = fsp.name, fp.name

    try:
        flags_str = " ".join(PI_FLAGS)
        cmd_str = (
            f'pi {flags_str} --model "{model}" '
            f'--system-prompt "$(cat {sp_path})" "$(cat {p_path})"'
        )
        proc = subprocess.run(
            ["bash", "-ic", cmd_str],
            capture_output=True, text=True, timeout=timeout,
            env={**os.environ, "PI_MINIE": ""},
        )
        out, err = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return {
            "text": "", "thinking": "", "usage": {},
            "error": f"timeout after {timeout}s", "seconds": round(time.time() - t0, 1),
        }
    finally:
        for p in (sp_path, p_path):
            try:
                os.unlink(p)
            except OSError:
                pass

    res = {"text": "", "thinking": "", "usage": {}, "stop_reason": None, "error": None, "model_resolved": None}
    usage = {"input": 0, "output": 0, "cacheRead": 0, "reasoning": 0, "totalTokens": 0, "cost": 0.0}
    for line in out.splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "message_end":
            continue
        m = e.get("message", {})
        if m.get("role") != "assistant":
            continue
        res["model_resolved"] = f"{m.get('provider')}/{m.get('model')}"
        res["stop_reason"] = m.get("stopReason")
        if m.get("errorMessage"):
            res["error"] = m["errorMessage"]
        u = m.get("usage") or {}
        for k in ("input", "output", "cacheRead", "reasoning", "totalTokens"):
            usage[k] += u.get(k, 0) or 0
        usage["cost"] += (u.get("cost") or {}).get("total", 0) or 0
        for b in m.get("content") or []:
            if b.get("type") == "text":
                res["text"] += b.get("text", "")
            elif b.get("type") == "thinking":
                res["thinking"] += b.get("thinking", "") or ""
    res["usage"] = usage
    res["seconds"] = round(time.time() - t0, 1)
    if not res["text"].strip() and not res["error"]:
        res["error"] = (err or "empty model response").strip()[-2000:]
    return res

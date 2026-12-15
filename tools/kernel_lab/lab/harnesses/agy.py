"""Antigravity CLI (`agy`) headless print-mode harness backend."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time

from .base import BaseHarness, empty_usage, make_response

VALID_AGY_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
# Keep a safe margin below Linux MAX_ARG_STRLEN (128 KiB) before switching to stream-json stdin.
_MAX_ARGV_PROMPT_BYTES = 110_000


def _split_model_and_effort(model_spec: str) -> tuple[str, str | None]:
    """Parse optional `:effort` suffix (e.g. `gemini-4-neon:xhigh` -> (`gemini-4-neon`, `xhigh`)).

    Full model names from `agy models` (e.g. `gemini-4-neon-xhigh`, `claude-opus-5-5-high`)
    without a `:effort` suffix are passed straight through to `--model`.
    """
    if ":" in model_spec:
        base, maybe_eff = model_spec.rsplit(":", 1)
        eff = maybe_eff.strip().lower()
        if base.strip() and eff in VALID_AGY_EFFORTS:
            return base.strip(), eff
    return model_spec.strip(), None


def _compose_single_turn_prompt(system_prompt: str, prompt: str) -> str:
    return (
        "## System Instructions\n"
        f"{system_prompt.strip()}\n\n"
        "IMPORTANT EXECUTION CONSTRAINT: Do NOT call any tools, do NOT read or write files, "
        "and do NOT run terminal commands. Respond directly in a single turn with your complete "
        "C++ implementation inside a single `<code>...</code>` block.\n\n"
        "## Task\n"
        f"{prompt.strip()}\n"
    )


def _extract_json_payload(stdout: str) -> dict | None:
    """Parse the final JSON object emitted by `agy --output-format json`."""
    stripped = stdout.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        ln = line.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class AgyHarness(BaseHarness):
    name = "agy"
    description = (
        "Antigravity CLI (`agy`) headless JSON mode "
        "(e.g. agy/gemini-4-neon-xhigh, agy/gemini-4-hydrogen-xhigh, agy/claude-opus-5-5-high)"
    )

    def invoke(self, model: str, system_prompt: str, prompt: str, timeout: int = 900) -> dict:
        t0 = time.time()
        agy_bin = shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")
        if not os.path.exists(agy_bin):
            return make_response(
                harness=self.name,
                error="Could not find `agy` binary in PATH or ~/.local/bin/agy",
                seconds=time.time() - t0,
            )

        model_name, effort = _split_model_and_effort(model)
        full_prompt = _compose_single_turn_prompt(system_prompt, prompt)
        use_stream_stdin = len(full_prompt.encode("utf-8")) > _MAX_ARGV_PROMPT_BYTES

        cmd = [
            agy_bin,
            "--disable-slash-commands",
            "--model", model_name,
            "--print-timeout", f"{int(timeout)}s",
        ]
        if effort:
            cmd.extend(["--effort", effort])

        stdin_payload: str | None = None
        if use_stream_stdin:
            cmd.extend(["--input-format", "stream-json", "--output-format", "stream-json", "-p", ""])
            stdin_payload = json.dumps({"type": "user", "message": {"role": "user", "content": full_prompt}}) + "\n"
        else:
            cmd.extend(["--output-format", "json", "-p", full_prompt])

        # Run in an isolated empty temp directory so the agent has no workspace files to inspect.
        with tempfile.TemporaryDirectory(prefix="klab_agy_") as empty_cwd:
            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_payload,
                    cwd=empty_cwd,
                    capture_output=True,
                    text=True,
                    timeout=timeout + 30,
                    env=os.environ.copy(),
                )
                out, err = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired:
                return make_response(
                    harness=self.name,
                    error=f"timeout after {timeout}s",
                    model_resolved=f"agy/{model_name}" + (f":{effort}" if effort else ""),
                    seconds=time.time() - t0,
                )

        payload = _extract_json_payload(out)
        model_resolved = f"agy/{model_name}" + (f":{effort}" if effort else "")

        if not payload:
            err_msg = (err or out or f"agy returned no JSON (exit={proc.returncode})").strip()[-2000:]
            return make_response(
                harness=self.name,
                error=err_msg,
                model_resolved=model_resolved,
                seconds=time.time() - t0,
            )

        text = str(payload.get("response") or payload.get("result") or "")
        thinking = str(payload.get("thinking") or "")
        status = payload.get("status")
        u_raw = payload.get("usage") or {}
        usage = empty_usage()
        usage["input"] = int(u_raw.get("input_tokens", u_raw.get("input", 0)) or 0)
        usage["output"] = int(u_raw.get("output_tokens", u_raw.get("output", 0)) or 0)
        usage["reasoning"] = int(u_raw.get("thinking_tokens", u_raw.get("reasoning", 0)) or 0)
        usage["cacheRead"] = int(u_raw.get("cache_read_tokens", u_raw.get("cacheRead", 0)) or 0)
        usage["totalTokens"] = int(
            u_raw.get("total_tokens", u_raw.get("totalTokens", usage["input"] + usage["output"])) or 0
        )
        usage["cost"] = float(u_raw.get("cost", 0.0) or 0.0)

        error = None
        if status and str(status).upper() not in ("SUCCESS", "OK"):
            error = str(payload.get("error") or payload.get("message") or f"agy status={status}")
        elif proc.returncode != 0 and not text.strip():
            error = (err or out or f"agy exited with {proc.returncode}").strip()[-2000:]
        elif not text.strip():
            error = (err or "empty model response from agy").strip()[-2000:]

        return make_response(
            harness=self.name,
            text=text,
            thinking=thinking,
            usage=usage,
            stop_reason=str(status) if status is not None else None,
            error=error,
            model_resolved=model_resolved,
            seconds=payload.get("duration_seconds") or (time.time() - t0),
        )

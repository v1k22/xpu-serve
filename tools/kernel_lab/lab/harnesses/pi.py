"""`pi` CLI harness backend (non-interactive JSON mode, no tools/session)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time

from .base import BaseHarness, empty_usage, make_response

PI_FLAGS = [
    "-p", "--mode", "json", "--no-session", "--no-tools", "--no-skills",
    "--no-extensions", "--no-context-files", "--no-prompt-templates",
]


class PiHarness(BaseHarness):
    name = "pi"
    description = "pi CLI headless JSON mode (e.g. openai/gpt-6.3-astra:high, github-copilot/claude-sonnet-5.5:high)"

    def invoke(self, model: str, system_prompt: str, prompt: str, timeout: int = 900) -> dict:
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
            return make_response(
                harness=self.name,
                error=f"timeout after {timeout}s",
                seconds=time.time() - t0,
            )
        finally:
            for p in (sp_path, p_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

        text = ""
        thinking = ""
        stop_reason = None
        error = None
        model_resolved = None
        usage = empty_usage()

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
            model_resolved = f"{m.get('provider')}/{m.get('model')}"
            stop_reason = m.get("stopReason")
            if m.get("errorMessage"):
                error = m["errorMessage"]
            u = m.get("usage") or {}
            for k in ("input", "output", "cacheRead", "reasoning", "totalTokens"):
                usage[k] += int(u.get(k, 0) or 0)
            usage["cost"] += float((u.get("cost") or {}).get("total", 0) or 0.0)
            for b in m.get("content") or []:
                if b.get("type") == "text":
                    text += b.get("text", "")
                elif b.get("type") == "thinking":
                    thinking += b.get("thinking", "") or ""

        if not text.strip() and not error:
            if usage["reasoning"] > 0 and usage["output"] > 0:
                error = f"empty text response (exhausted {usage['output']} output tokens on reasoning)"
            else:
                error = (err or "empty model response").strip()[-2000:]

        return make_response(
            harness=self.name,
            text=text,
            thinking=thinking,
            usage=usage,
            stop_reason=stop_reason,
            error=error,
            model_resolved=model_resolved,
            seconds=time.time() - t0,
        )

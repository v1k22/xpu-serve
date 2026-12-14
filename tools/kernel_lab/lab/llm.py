"""LLM invocation facade (delegating to pluggable `lab.harnesses`), <code> extraction, and static anti-cheat checks."""
from __future__ import annotations

import re

from .harnesses import DEFAULT_HARNESS, invoke_llm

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


def call_llm(
    model: str,
    system_prompt: str,
    prompt: str,
    timeout: int = 900,
    harness: str = DEFAULT_HARNESS,
) -> dict:
    """Invoke an LLM through the pluggable harness registry (`pi`, `agy`, or per-model prefix)."""
    return invoke_llm(model=model, system_prompt=system_prompt, prompt=prompt, timeout=timeout, harness=harness)


def call_pi(model: str, system_prompt: str, prompt: str, timeout: int = 900) -> dict:
    """Backward-compatible alias for invoking the default `pi` harness."""
    return call_llm(model=model, system_prompt=system_prompt, prompt=prompt, timeout=timeout, harness="pi")

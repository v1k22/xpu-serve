"""Pluggable LLM harness registry for Kernel Lab.

To add a new CLI harness (e.g. Claude Code, Codex, OpenCode, Gemini CLI):
1. Create `lab/harnesses/<name>.py` implementing `BaseHarness`.
2. Register an instance via `register_harness(<Class>())` below.
Models can then target it via `--harness <name>` or per-model prefix `<name>/<model>`.
"""
from __future__ import annotations

from .agy import AgyHarness
from .base import BaseHarness
from .pi import PiHarness

DEFAULT_HARNESS = "pi"

_REGISTRY: dict[str, BaseHarness] = {}


def register_harness(harness: BaseHarness) -> None:
    key = harness.name.strip().lower()
    if not key:
        raise ValueError("Harness must define a non-empty `name`")
    _REGISTRY[key] = harness


def list_harnesses() -> list[str]:
    return sorted(_REGISTRY.keys())


def describe_harnesses() -> list[tuple[str, str]]:
    return [(k, _REGISTRY[k].description) for k in sorted(_REGISTRY.keys())]


def get_harness(name: str) -> BaseHarness:
    key = (name or DEFAULT_HARNESS).strip().lower()
    if key not in _REGISTRY:
        avail = ", ".join(list_harnesses())
        raise ValueError(f"Unknown LLM harness `{name}`. Available: {avail}")
    return _REGISTRY[key]


def resolve_harness_and_model(model_spec: str, default_harness: str = DEFAULT_HARNESS) -> tuple[BaseHarness, str]:
    """Resolve `(harness, inner_model)` from a model string and optional default harness.

    Per-model prefixes (`agy/<model>`, `agy:<model>`, `pi/<model>`, `pi:<model>`) always
    take precedence over `default_harness`, enabling mixed-harness `--models` lists and trees.
    Unprefixed provider/model specs (e.g. `openai/gpt-6.3-astra:high`) route to `default_harness`.
    """
    spec = model_spec.strip()
    for sep in ("/", ":"):
        if sep in spec:
            prefix, rest = spec.split(sep, 1)
            key = prefix.strip().lower()
            if key in _REGISTRY and rest.strip():
                return _REGISTRY[key], rest.strip()
    return get_harness(default_harness), spec


def invoke_llm(
    model: str,
    system_prompt: str,
    prompt: str,
    timeout: int = 900,
    harness: str = DEFAULT_HARNESS,
) -> dict:
    """Dispatch a single LLM call through the resolved harness."""
    h, inner_model = resolve_harness_and_model(model, default_harness=harness)
    return h.invoke(inner_model, system_prompt, prompt, timeout=timeout)


# Built-in harnesses
register_harness(PiHarness())
register_harness(AgyHarness())

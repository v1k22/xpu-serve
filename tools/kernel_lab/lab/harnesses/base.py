"""Base interface and normalized response helpers for pluggable LLM CLI harnesses."""
from __future__ import annotations

from abc import ABC, abstractmethod


def empty_usage() -> dict:
    return {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "reasoning": 0,
        "totalTokens": 0,
        "cost": 0.0,
    }


def make_response(
    harness: str,
    text: str = "",
    thinking: str = "",
    usage: dict | None = None,
    stop_reason: str | None = None,
    error: str | None = None,
    model_resolved: str | None = None,
    seconds: float = 0.0,
) -> dict:
    u = empty_usage()
    if usage:
        for k in ("input", "output", "cacheRead", "reasoning", "totalTokens"):
            u[k] = int(usage.get(k, 0) or 0)
        u["cost"] = float(usage.get("cost", 0.0) or 0.0)
    return {
        "harness": harness,
        "text": text,
        "thinking": thinking,
        "usage": u,
        "stop_reason": stop_reason,
        "error": error,
        "model_resolved": model_resolved,
        "seconds": round(float(seconds), 1),
    }


class BaseHarness(ABC):
    """Abstract base class for an LLM execution harness (e.g. `pi`, `agy`, future CLIs)."""

    name: str = ""
    description: str = ""

    @abstractmethod
    def invoke(self, model: str, system_prompt: str, prompt: str, timeout: int = 900) -> dict:
        """Run a single non-interactive LLM completion and return a normalized response dict."""

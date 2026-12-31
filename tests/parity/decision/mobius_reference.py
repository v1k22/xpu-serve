"""Reference answers for a MOBIUS decision model (layout mobius-qwen/1) on the CPU in float32.

Runs the publisher's own plain-PyTorch ``jev`` engine that ships in the checkpoint (``jev/engine``), whose CPU path is
its float32 reference: token-by-token gated delta rule, no fused kernels, no transformers. The engine's encoder gives
the state tokens and each question's block; the model's readout gives 255 code logits per question; each question's
probabilities are a float64 softmax over the first codes of its options, divided by decision_config.json's temperature.

This module is only test code; it reads the checkpoint's own files and changes nothing in them.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import torch


def _engine(model_dir: str):
    engine_dir = os.path.join(model_dir, "jev", "engine")
    if not os.path.isdir(engine_dir):
        raise RuntimeError(f"{model_dir} has no jev/engine folder")
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    from mobius_qwen.decider import Decider, Unreadable
    from mobius_qwen.layout import options
    from mobius_qwen.request import entries, temperature

    return Decider, Unreadable, options, entries, temperature


def cases(model_dir: str, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    Decider, Unreadable, options, entries, temperature = _engine(model_dir)
    decider = Decider(model_dir, device="cpu", dtype="float32")
    rules = decider.temperature
    out = []
    for request in requests:
        try:
            asked = entries(request["questions"])
            state, blocks = decider.encode(request["state"], [q for _, q in asked])
        except Unreadable as exc:
            out.append({"request": request, "refused": str(exc)})
            continue
        logits = decider.model.read(state, blocks).cpu().numpy()
        probabilities = {}
        for (name, question), row in zip(asked, logits):
            count = 2 if question["type"] == "noul" else len(question["criteria"])
            warmth = temperature(rules, question["type"], count)
            x = row[:count].astype(np.float64) / warmth
            x = np.exp(x - x.max())
            p = (x / x.sum()).tolist()
            if question["type"] == "noul":
                probabilities[name] = {"true": p[1], "false": p[0]}
            else:
                keys, _ = options(dict(question))
                probabilities[name] = dict(zip(keys, p))
        # The state is one sequence and each question is one stretch behind it (state.lead + question block).
        sequences = [state, *blocks]
        out.append({"request": request, "input_ids": sequences, "probabilities": probabilities})
    return out

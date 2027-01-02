"""Simulated backends with a KNOWN error structure, to validate the control logic of the engine.
Results using them quantify policy behaviour (calls saved, vote/verify gains), never model capability."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List


class SimSolver:
    """Solves 'compute A op B' style prompts; with probability p_err(difficulty) returns a wrong answer drawn from
    a small set of plausible mistakes (so errors are partly correlated, as with real models)."""

    def __init__(self, p_err_easy: float = 0.05, p_err_hard: float = 0.45, seed: int = 0, name: str = "sim"):
        self.pe, self.ph, self.rng, self.name = p_err_easy, p_err_hard, random.Random(seed), name

    def generate(self, messages: List[Dict[str, str]], max_tokens: int = 512, temperature: float = 0.7) -> Dict[str, Any]:
        last = messages[-1]["content"]
        m = re.search(r"(\d+)\s*\*\s*(\d+)\s*\+\s*(\d+)", last)
        if not m:
            return {"text": "Final answer: 0", "prompt_tokens": len(last) // 4, "completion_tokens": 8}
        a, b, c = map(int, m.groups())
        truth = a * b + c
        hard = a > 40 or b > 40
        p = (self.ph if hard else self.pe) * (0.3 if temperature == 0 and not hard else 1.0)
        if self.rng.random() < p:
            truth += self.rng.choice([-10, -1, 1, 10, 100])
        return {"text": f"Computing step by step. Final answer: {truth}", "prompt_tokens": len(last) // 4, "completion_tokens": 40}

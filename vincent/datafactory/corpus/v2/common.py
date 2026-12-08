"""Shared helpers for v2 generators (formatting only; no solver logic)."""
from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any, Dict, List

from ...generators.base import NAMES

BOX = " Put the final answer in \\boxed{}."
FINAL_JSON = " End your reply with one line 'Final answer: ' followed by the answer as JSON."


def fr(x: Fraction) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def boxed(steps: List[str], ans: str) -> str:
    return "\n".join(steps) + f"\nTherefore the answer is \\boxed{{{ans}}}."


def final(steps: List[str], ans: Any) -> str:
    return "\n".join(steps) + "\nFinal answer: " + json.dumps(ans)


def math_view(template: str, structure: str, prompt: str, steps: List[str], gold: Fraction, cost: float,
              measure: str, oracle: Dict[str, Any]) -> Dict[str, Any]:
    g = fr(gold)
    return {"template": template, "structure": structure, "prompt": prompt + BOX, "reference": boxed(steps, g),
            "verifier": {"kind": "math_exact", "answer": g, "answer_kind": "number"},
            "cost": cost, "cost_measure": measure, "oracle": oracle}


def pick(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]


def person(rng: random.Random) -> str:
    return pick(rng, NAMES)


def distract(rng: random.Random, prompt: str) -> str:
    """Insert an irrelevant numeric sentence before the final question (the answer is unchanged)."""
    extra = pick(rng, [f"(Unrelated: {person(rng)} owns {rng.randint(2, 99)} books.)",
                       f"(Note: the room temperature is {rng.randint(15, 30)} degrees, which does not matter here.)",
                       f"(A previous, different version of this problem used the number {rng.randint(2, 999)}.)"])
    cut = max(prompt.rfind(". "), prompt.rfind(".\n"))
    return prompt + " " + extra if cut < 0 else prompt[:cut + 1] + " " + extra + prompt[cut + 1:]

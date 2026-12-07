"""Verifiable toy tasks for CPU learning experiments: arithmetic in 3 'domains' (add / sub / mul) with exact checkers.
These are for validating that algorithms really change weights and improve a measurable, verifiable objective."""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Tuple

OPS: Dict[str, Callable[[int, int], int]] = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}


def make(op: str, n: int, seed: int, hi: int = 30) -> List[Tuple[str, str]]:
    rng = random.Random(f"{op}-{seed}")
    out = []
    for _ in range(n):
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        out.append((f"{a}{op}{b}=", str(OPS[op](a, b))))
    return out


def correct(prompt: str, completion: str) -> bool:
    a, op, b = prompt[:-1].replace("-", "-", 1), None, None
    for o in "+*-":
        i = prompt.find(o, 1)
        if i > 0:
            return completion.strip() == str(OPS[o](int(prompt[:i]), int(prompt[i + 1:-1])))
    return False


def reward(prompt: str, completion: str) -> float:
    """Verifiable reward: 1 exact, else a tiny shaping term for being numeric (keeps GRPO groups informative)."""
    if correct(prompt, completion):
        return 1.0
    return 0.05 if completion.strip().lstrip("-").isdigit() else 0.0

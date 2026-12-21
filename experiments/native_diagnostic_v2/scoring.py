"""Rotation-balanced scoring for 4-option diagnostics, with bootstrap intervals and a pre-registered decision rule.

A model that always answers the same letter scores exactly 0.25 per task here, because the correct answer visits
each letter once over the 4 cyclic rotations. Position bias therefore cannot masquerade as skill (or as failure).
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Sequence

from .tasks import LETTERS, render_prompt, rotated

CHANCE = 0.25
LOWER_BOUND_REQUIRED = 0.25      # the 95% lower bound must exceed chance for "evidence above chance"
MIN_EFFECT = 0.05                # and the mean must beat chance by at least this much


def bootstrap_ci(values: Sequence[float], reps: int = 2000, seed: int = 7, alpha: float = 0.05):
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return (means[int(reps * alpha / 2)], means[int(reps * (1 - alpha / 2)) - 1])


def categorize_token(text: str) -> str:
    """Content-free category of a generated first token."""
    t = text.strip()
    if text == "":
        return "empty"
    if len(t) == 1 and t in LETTERS:
        return "letter_option"
    if len(t) == 1 and t.isalpha():
        return "letter_other"
    if t.isdigit():
        return "digit"
    if t == "":
        return "whitespace"
    if all(not c.isalnum() for c in t):
        return "punct"
    return "word"


def evaluate(tasks: List[Dict], letter_scores: Callable[[str], Sequence[float]], rotations: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """letter_scores(prompt) -> four scores (logits) for options A, B, C, D. Returns the aggregate report."""
    per_task, picks = [], [0, 0, 0, 0]
    content_consistent = 0
    for t in tasks:
        correct, chosen_content = 0, set()
        for r in rotations:
            opts, ans = rotated(t, r)
            s = list(letter_scores(render_prompt(t, opts)))
            if len(s) != 4:
                raise ValueError("letter_scores must return 4 values")
            k = max(range(4), key=lambda i: s[i])
            picks[k] += 1
            correct += int(k == ans)
            chosen_content.add(opts[k])
        per_task.append(correct / len(rotations))
        content_consistent += int(len(chosen_content) == 1)
    mean = sum(per_task) / len(per_task)
    lo, hi = bootstrap_ci(per_task)
    robust = sum(1 for x in per_task if x == 1.0)
    return {
        "tasks": len(tasks), "rotations": len(rotations), "forced_choice_mean": round(mean, 4),
        "ci95": [round(lo, 4), round(hi, 4)], "chance": CHANCE,
        "robust_all_rotations_correct": robust, "content_consistent_tasks": content_consistent,
        "letter_pick_counts": dict(zip(LETTERS, picks)),
        "evidence_above_chance": bool(lo > LOWER_BOUND_REQUIRED and mean - CHANCE >= MIN_EFFECT),
        "per_family": _per_family(tasks, per_task),
    }


def _per_family(tasks, per_task):
    acc: Dict[str, List[float]] = {}
    for t, x in zip(tasks, per_task):
        acc.setdefault(t["family"], []).append(x)
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(acc.items())}

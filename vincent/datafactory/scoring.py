"""Difficulty classification and automatic quality scoring.

Difficulty: (a) empirical, from teacher pass-rate over n samples: d = 1 - (k+0.5)/(n+1) (Jeffreys-smoothed),
binned into 1..5; (b) a-priori heuristics (length, symbol density, numeric magnitude, multi-step cues) used
before any solving, learnable by `DifficultyModel` (ridge regression on features against empirical d).
Quality in [0,1]: verified (hard gate, weight .5) + structure (has reasoning and a final answer) + length
sanity + non-repetition (distinct-trigram ratio) + language consistency (ASCII-ratio drift).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

import numpy as np


def empirical_difficulty(k_pass: int, n: int) -> float:
    return 1.0 - (k_pass + 0.5) / (n + 1)


def difficulty_bin(d: float) -> int:
    return min(5, 1 + int(d * 5))


_CUES = re.compile(r"\b(prove|derive|optimi[sz]e|all|every|exactly|at least|at most|given|assume|then|and then|if|unless|"
                   r"concurrent|async|thread|recursive|dynamic|matrix|probability|integral|modulo|complexity)\b", re.I)


def prompt_features(text: str) -> np.ndarray:
    w = text.split()
    nums = re.findall(r"\d+", text)
    mag = max((len(n) for n in nums), default=0)
    return np.array([math.log1p(len(w)), math.log1p(len(nums)), mag / 10, len(_CUES.findall(text)) / 5,
                     sum(c in "+-*/^=<>{}[]()\\" for c in text) / max(1, len(text)) * 10,
                     text.count("\n") / 10, float("```" in text), 1.0])


class DifficultyModel:
    """Ridge regression: features -> empirical difficulty in [0,1]. Trained on solved samples."""

    def __init__(self, lam: float = 1e-2):
        self.w: Optional[np.ndarray] = None
        self.lam = lam

    def fit(self, prompts: Sequence[str], d: Sequence[float]) -> "DifficultyModel":
        X = np.stack([prompt_features(p) for p in prompts])
        A = X.T @ X + self.lam * np.eye(X.shape[1])
        self.w = np.linalg.solve(A, X.T @ np.asarray(d))
        return self

    def predict(self, prompt: str) -> float:
        if self.w is None:
            f = prompt_features(prompt)
            return float(min(1.0, max(0.0, 0.15 * f[0] + 0.2 * f[2] + 0.5 * f[3] + 0.1 * f[6])))
        return float(min(1.0, max(0.0, prompt_features(prompt) @ self.w)))


def distinct_ratio(text: str, n: int = 3) -> float:
    w = text.lower().split()
    if len(w) < n + 1:
        return 1.0
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(set(g)) / len(g)


_FINAL = re.compile(r"(\\boxed|final answer|answer\s*(?:is|:)|####|therefore|thus)", re.I)


def quality_score(prompt: str, response: str, verified: bool, weights: Optional[Dict[str, float]] = None) -> float:
    w = {"verified": .5, "structure": .15, "length": .1, "repeat": .15, "lang": .1} | (weights or {})
    if not verified:
        return 0.0                      # unverified data never scores: verified quality over volume
    n = len(response.split())
    s_len = 1.0 if 3 <= n <= 1500 else 0.3
    s_struct = 0.5 * bool(_FINAL.search(response)) + 0.5 * (n >= 6 or "```" in response)
    s_rep = min(1.0, distinct_ratio(response) / 0.9)
    pa = sum(ord(c) < 128 for c in prompt) / max(1, len(prompt))
    ra = sum(ord(c) < 128 for c in response) / max(1, len(response))
    s_lang = 1.0 - min(1.0, abs(pa - ra) * 2) if n > 8 else 1.0
    return round(w["verified"] + w["structure"] * s_struct + w["length"] * s_len + w["repeat"] * s_rep + w["lang"] * s_lang, 4)

"""Adaptive test-time compute, self-consistency, calibration and tools.

Self-consistency (Wang et al.): sample answers, pick the plurality. ADAPTIVE stopping (Aggarwal et al.):
with n samples and top-answer count k, Beta(k+1, n-k+1) is the posterior of its frequency; stop when
P(freq > 0.5) >= tau (default .95) or the budget is exhausted -> easy problems use 2-3 samples, hard ones up to max.
Confidence of the final answer = posterior mean (k+1)/(n+2), then Platt/temperature-calibrated on held-out data.
"""
from __future__ import annotations

import ast
import math
import operator
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..verifiers import extract_final_answer, math_equal

EFFORT = {  # reasoning_effort -> budget
    "none": {"max_samples": 1, "verify": False, "decompose": False, "correct_rounds": 0, "tool": False},
    "low": {"max_samples": 3, "verify": False, "decompose": False, "correct_rounds": 0, "tool": True},
    "medium": {"max_samples": 5, "verify": True, "decompose": False, "correct_rounds": 1, "tool": True},
    "high": {"max_samples": 9, "verify": True, "decompose": True, "correct_rounds": 2, "tool": True},
    # Default (docs/research/efficiency.md): no prompt-based difficulty routing; Beta-posterior early stopping
    # up to 9 samples. The prompt router never beat this on held-out tasks (it only traded accuracy for tokens).
    "early_stop": {"max_samples": 9, "verify": False, "decompose": False, "correct_rounds": 0, "tool": True},
}


def beta_gt_half(k: int, n: int, grid: int = 2000) -> float:
    """P(Beta(k+1, n-k+1) > .5) by numeric integration (no scipy)."""
    xs = np.linspace(1e-6, 1 - 1e-6, grid)
    lp = k * np.log(xs) + (n - k) * np.log1p(-xs)
    p = np.exp(lp - lp.max())
    return float(p[xs > .5].sum() / p.sum())


def canon(ans: Optional[str]) -> str:
    if ans is None:
        return ""
    return " ".join(str(ans).lower().replace(",", "").strip(" .$").split())


def vote(answers: Sequence[str]) -> Tuple[str, int, int]:
    """Plurality over canonicalised answers, merging numerically-equal ones. Returns (answer, count, n)."""
    groups: List[List[str]] = []
    for a in answers:
        for g in groups:
            if canon(a) == canon(g[0]) or (a and g[0] and math_equal(a, g[0]).ok):
                g.append(a)
                break
        else:
            groups.append([a])
    best = max(groups, key=len) if groups else [""]
    return best[0], len(best), len(answers)


def adaptive_consistency(sample: Callable[[], str], max_samples: int, tau: Optional[float] = None, min_samples: int = 2,
                         extract: Callable[[str], Optional[str]] = extract_final_answer) -> Dict[str, object]:
    tau = tau if tau is not None else (0.85 if max_samples <= 3 else 0.95)   # small budgets: 2 unanimous samples suffice
    texts, answers = [], []
    for n in range(1, max_samples + 1):
        t = sample()
        texts.append(t)
        answers.append(extract(t) or "")
        if n >= min_samples:
            ans, k, _ = vote(answers)
            if beta_gt_half(k, n) >= tau:
                break
    ans, k, n = vote(answers)
    text = next((t for t, a in zip(texts, answers) if canon(a) == canon(ans) or (a and ans and math_equal(a, ans).ok)), texts[0])
    return {"answer": ans, "text": text, "samples": n, "agree": k, "confidence": (k + 1) / (n + 2), "answers": answers}


class Calibrator:
    """Platt scaling on logit(confidence): p' = sigmoid(a*logit(c)+b), fitted by full-batch gradient descent on the
    (convex) NLL. GD is stable for lr < 2/L, L <= 0.25*lambda_max(mean [[x^2, x], [x, 1]]), x = logit(c) (|x| <= 9.2 after
    clipping): the default lr=.1 is safe unless most confidences lie outside ~[0.012, 0.988]; 500 iters may under-fit
    when x has a narrow range (slow direction)."""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    @staticmethod
    def _logit(c):
        c = np.clip(np.asarray(c, float), 1e-4, 1 - 1e-4)
        return np.log(c / (1 - c))

    def fit(self, conf: Sequence[float], correct: Sequence[bool], iters: int = 500, lr: float = .1) -> "Calibrator":
        x, y = self._logit(conf), np.asarray(correct, float)
        a, b = 1.0, 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(a * x + b)))
            a -= lr * np.mean((p - y) * x)
            b -= lr * np.mean(p - y)
        self.a, self.b = float(a), float(b)
        return self

    def __call__(self, c: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * self._logit([c])[0] + self.b))))


# ------------------------------------------------------------------ tools
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calc(expr: str) -> float:
    """Arithmetic-only AST evaluator (no names, calls or attributes); exponent capped to avoid DoS."""
    if len(expr) > 1024:
        raise ValueError("expression too long")

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            if isinstance(n.value, int) and n.value.bit_length() > 1024:
                raise ValueError("integer too large")
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 64:
                raise ValueError("exponent too large")
            value = _OPS[type(n.op)](a, b)
            if isinstance(value, int) and value.bit_length() > 1024:
                raise ValueError("integer too large")
            return value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr.strip(), mode="eval").body)


TOOLS: Dict[str, Callable[[str], str]] = {
    "calculator": lambda s: str(safe_calc(s)),
}


def run_tool_calls(text: str) -> Optional[str]:
    """Execute at most four arithmetic-only calculator calls."""
    import re
    outs = []
    for name, arg in re.findall(r"<tool:(\w+)>(.*?)</tool>", text[:16000], re.S):
        if len(outs) >= 4:
            break
        if name in TOOLS:
            try:
                outs.append(f"[{name}] {TOOLS[name](arg)}")
            except Exception as e:  # noqa: BLE001
                outs.append(f"[{name}] ERROR {type(e).__name__}")
    return "\n".join(outs) or None

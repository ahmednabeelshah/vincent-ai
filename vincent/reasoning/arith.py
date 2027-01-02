"""Multi-step expression evaluation with a noisy step-by-step solver (second testbed: answers are numbers, so
self-consistency voting applies; the final answer is NOT verifiable at test time, only individual steps are).

Problem: fully parenthesised expression, e.g. "((7*8)-(12+5))". A step "a op b=c" rewrites the leftmost innermost
"(a op b)" into c. Terminal when a single integer remains. Automated decomposition: `subgoals` lists the AST's binary
nodes in post-order (each a sub-goal whose operands are earlier sub-goals) -- `decompose_solve` solves sub-goals one
at a time with a per-sub-goal vote and substitutes results.

NoisyArithPolicy: for each (a op b) the model has a fixed belief (hash-seeded): with prob q(difficulty) a *systematic*
misconception (most mass on one wrong value), else most mass on the correct value; remaining mass on plausible slips.
Voting fixes random slips but not systematic errors; a step verifier (calculator) fixes both.
"""
from __future__ import annotations

import math
import random
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, List, Optional, Tuple

from .core import Ctx, Proposal, SearchResult, Steps

_RED = re.compile(r"\((-?\d+)([+\-*])(-?\d+)\)")
_INT = re.compile(r"-?\d+")


@dataclass(frozen=True)
class ArithProblem:
    expr: str
    truth: int

    def __str__(self) -> str:
        return self.expr


def _ev(a: int, op: str, b: int) -> int:
    return a + b if op == "+" else a - b if op == "-" else a * b


def make_problem(n_ops: int, rng: random.Random, lo: int = 2, hi: int = 12) -> ArithProblem:
    while True:
        items = [(str(v), v) for v in (rng.randint(lo, hi) for _ in range(n_ops + 1))]
        while len(items) > 1:
            i = rng.randrange(len(items) - 1)
            op = rng.choice("+-*")
            (sa, va), (sb, vb) = items[i], items[i + 1]
            items[i:i + 2] = [(f"({sa}{op}{sb})", _ev(va, op, vb))]
        s, v = items[0]
        if abs(v) < 1000:
            return ArithProblem(s, v)


def apply(expr: str, step: str) -> Optional[str]:
    m = re.fullmatch(r"(-?\d+)([+\-*])(-?\d+)=(-?\d+)", step)
    if not m:
        return None
    a, op, b, c = m.groups()
    pat = f"({a}{op}{b})"
    return expr.replace(pat, c, 1) if pat in expr else None


class ArithDomain:
    def state(self, p: ArithProblem, steps: Steps) -> Optional[str]:
        e: Optional[str] = p.expr
        for s in steps:
            e = apply(e, s) if e is not None else None
        return e

    def is_terminal(self, p: ArithProblem, steps: Steps) -> bool:
        e = self.state(p, steps)
        return e is None or _INT.fullmatch(e) is not None

    def answer(self, p: ArithProblem, steps: Steps) -> Optional[str]:
        e = self.state(p, steps)
        return e if e is not None and _INT.fullmatch(e) else None

    def correct(self, p: ArithProblem, steps: Steps) -> bool:
        return self.answer(p, steps) == str(p.truth)

    def render(self, p: ArithProblem, steps: Steps) -> str:
        prev = self.state(p, steps[:-1]) if steps else p.expr
        return f"{prev}|{steps[-1] if steps else ''}|{self.state(p, steps) or '!'}"

    def key(self, p: ArithProblem, steps: Steps) -> Hashable:
        return self.state(p, steps)

    def oracle_step_label(self, p: ArithProblem, steps: Steps) -> bool:
        return all(ArithVerifier().check_step(p, steps[:i + 1]) for i in range(len(steps)))


class ArithVerifier:
    """Independent calculator check of the last step; no final-answer oracle at test time."""

    def check_step(self, p: ArithProblem, steps: Steps) -> Optional[bool]:
        m = re.fullmatch(r"(-?\d+)([+\-*])(-?\d+)=(-?\d+)", steps[-1])
        return bool(m) and _ev(int(m[1]), m[2], int(m[3])) == int(m[4])

    def check_final(self, p: ArithProblem, steps: Steps) -> Optional[bool]:
        return None


class NoisyArithPolicy:
    def __init__(self, q_easy: float = 0.03, q_hard: float = 0.25, p_main: float = 0.8, seed: int = 0):
        self.qe, self.qh, self.pm, self.seed = q_easy, q_hard, p_main, seed
        self.d = ArithDomain()

    def belief(self, a: int, op: str, b: int) -> Tuple[List[int], List[float]]:
        true = _ev(a, op, b)
        hard = op == "*" and max(abs(a), abs(b)) > 9 or abs(true) > 100
        h = random.Random(zlib.crc32(f"{self.seed}|{a}{op}{b}".encode()))
        slips = sorted({true + d for d in (-10, -1, 1, 10, 2)} - {true})
        mode = h.choice(slips) if h.random() < (self.qh if hard else self.qe) else true
        vals = [mode] + [v for v in [true] + slips if v != mode][:4]
        rest = (1 - self.pm) / (len(vals) - 1)
        return vals, [self.pm] + [rest] * (len(vals) - 1)

    def propose(self, p: ArithProblem, steps: Steps, k: int, rng: random.Random) -> List[Proposal]:
        e = self.d.state(p, steps)
        if e is None:
            return []
        reds = _RED.findall(e)
        if not reds:
            return []
        a, op, b = reds[0]
        vals, ps = self.belief(int(a), op, int(b))
        out = []
        for _ in range(k):
            i = rng.choices(range(len(vals)), weights=ps)[0]
            out.append(Proposal(f"{a}{op}{b}={vals[i]}", math.log(ps[i])))
        return out


def decompose_solve(ctx: Ctx, problem: ArithProblem, per_goal: int = 3) -> SearchResult:
    """Automated decomposition: each innermost reduction is a sub-goal solved by a `per_goal`-sample vote
    (verifier-filtered when the hook is on); its result is substituted and the next sub-goal is solved."""
    s: Steps = ()
    n_goals = 0
    while not ctx.domain.is_terminal(problem, s):
        props = ctx.propose(problem, s, per_goal)
        if not props:
            break
        cnt = Counter(p.text for p in props)
        ok = [t for t, _ in cnt.most_common() if ctx.step_ok(problem, s + (t,))]
        s = s + ((ok or [cnt.most_common(1)[0][0]])[0],)
        n_goals += 1
    if ctx.domain.is_terminal(problem, s):
        ctx.register(problem, s)
    return ctx.result(problem, "value", {"method": "decompose", "subgoals": n_goals})

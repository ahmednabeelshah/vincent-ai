"""Countdown / Game-of-24 testbed: exact verification, real multi-step planning structure (dead ends).

Problem: a multiset of integers and a target. A step "a op b=c" (a >= b, op in + - * /, integer division only)
consumes a and b and adds c. Terminal when one number is left; correct iff every step is legal and arithmetically
right and the last number equals the target. The verifier is exact (a calculator + goal test), and *is* available at
test time in this domain, so `check_final` acts as a goal test. Step generators:
  * SimCountdownPolicy   -- noisy simulator: softmax over legal moves with a (partially informed) preference for moves
                            that keep the state solvable, plus Gaussian noise and arithmetic slips.
  * TinyLMCountdownPolicy -- a real TinyLM trained on solver trajectories: the LM scores every legal "a op b=" prefix
                            (constrained decoding, renormalised) and greedily writes the result digits itself, so its
                            arithmetic can be wrong.
"""
from __future__ import annotations

import itertools
import math
import random
import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

from .core import Proposal, Steps

Nums = Tuple[int, ...]
OPS = "+-*/"


@dataclass(frozen=True)
class CDProblem:
    nums: Nums
    target: int = 24

    def __str__(self) -> str:
        return f"{' '.join(map(str, sorted(self.nums)))}>{self.target}"


def fmt(nums: Sequence[int]) -> str:
    return " ".join(map(str, sorted(nums)))


def legal_moves(nums: Nums) -> List[Tuple[int, str, int, int]]:
    """All (a, op, b, a op b) with a >= b over distinct value pairs; '/' only when exact, '-' non-negative."""
    out, seen = [], set()
    for i, j in itertools.combinations(range(len(nums)), 2):
        a, b = max(nums[i], nums[j]), min(nums[i], nums[j])
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out += [(a, "+", b, a + b), (a, "-", b, a - b), (a, "*", b, a * b)]
        if b and a % b == 0:
            out.append((a, "/", b, a // b))
    return out


def parse_step(step: str) -> Optional[Tuple[int, str, int, int]]:
    try:
        lhs, c = step.split("=")
        for op in OPS:
            i = lhs.find(op, 1)
            if i > 0:
                return int(lhs[:i]), op, int(lhs[i + 1:]), int(c)
    except ValueError:
        return None
    return None


def _eval(a: int, op: str, b: int) -> Optional[int]:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a // b if b and a % b == 0 else None


def replay(nums: Nums, steps: Steps) -> Tuple[Optional[Nums], bool]:
    """Apply steps; returns (state or None if a step is illegal/unparseable, all-arithmetic-correct flag)."""
    cur = list(nums)
    ok = True
    for st in steps:
        p = parse_step(st)
        if p is None:
            return None, False
        a, op, b, c = p
        if a in cur:
            cur.remove(a)
        else:
            return None, False
        if b in cur:
            cur.remove(b)
        else:
            return None, False
        ok = ok and _eval(a, op, b) == c
        cur.append(c)
    return tuple(sorted(cur)), ok


@lru_cache(maxsize=200_000)
def solvable(nums: Nums, target: int) -> bool:
    """Exact: can `nums` (sorted tuple) reach `target` with legal integer moves?"""
    if len(nums) == 1:
        return nums[0] == target
    for a, op, b, c in legal_moves(nums):
        rest = list(nums)
        rest.remove(a)
        rest.remove(b)
        if solvable(tuple(sorted(rest + [c])), target):
            return True
    return False


def apply_move(nums: Nums, a: int, b: int, c: int) -> Nums:
    rest = list(nums)
    rest.remove(a)
    rest.remove(b)
    return tuple(sorted(rest + [c]))


def random_solution(p: CDProblem, rng: random.Random) -> Steps:
    """A uniformly-random-per-step solution path (each step keeps the state solvable)."""
    cur, out = tuple(sorted(p.nums)), []
    while len(cur) > 1:
        good = [m for m in legal_moves(cur) if solvable(apply_move(cur, m[0], m[2], m[3]), p.target)]
        a, op, b, c = rng.choice(good)
        out.append(f"{a}{op}{b}={c}")
        cur = apply_move(cur, a, b, c)
    return tuple(out)


def game24_pool(lo: int = 1, hi: int = 13) -> List[CDProblem]:
    """All integer-solvable Game-of-24 multisets (sorted, deterministic order)."""
    return [CDProblem(n) for n in itertools.combinations_with_replacement(range(lo, hi + 1), 4) if solvable(n, 24)]


def split_pool(seed: int = 0, n_test: int = 300) -> Tuple[List[CDProblem], List[CDProblem]]:
    pool = game24_pool()
    random.Random(seed).shuffle(pool)
    return pool[n_test:], pool[:n_test]


class CountdownDomain:
    def state(self, p: CDProblem, steps: Steps) -> Tuple[Optional[Nums], bool]:
        return replay(tuple(sorted(p.nums)), steps)

    def is_terminal(self, p: CDProblem, steps: Steps) -> bool:
        cur, _ = self.state(p, steps)
        return cur is None or len(cur) == 1

    def answer(self, p: CDProblem, steps: Steps) -> Optional[str]:
        cur, _ = self.state(p, steps)
        return str(cur[0]) if cur is not None and len(cur) == 1 else None

    def correct(self, p: CDProblem, steps: Steps) -> bool:
        cur, ok = self.state(p, steps)
        return bool(cur is not None and ok and len(cur) == 1 and cur[0] == p.target)

    def render(self, p: CDProblem, steps: Steps) -> str:
        cur, _ = self.state(p, steps)
        return f"{p}:{';'.join(steps)}|{fmt(cur) if cur is not None else '!'}>{p.target}"

    def key(self, p: CDProblem, steps: Steps) -> Hashable:
        return self.state(p, steps)

    def oracle_step_label(self, p: CDProblem, steps: Steps) -> bool:
        """Exact step correctness: all steps valid and the remaining numbers can still reach the target."""
        cur, ok = self.state(p, steps)
        return bool(cur is not None and ok and solvable(cur, p.target))


class CountdownVerifier:
    def __init__(self, domain: CountdownDomain):
        self.d = domain

    def check_step(self, p: CDProblem, steps: Steps) -> Optional[bool]:
        prev, _ = self.d.state(p, steps[:-1])
        q = parse_step(steps[-1])
        if prev is None or q is None:
            return False
        a, op, b, c = q
        if a not in prev or b not in prev or (a == b and prev.count(a) < 2):
            return False
        return _eval(a, op, b) == c

    def check_final(self, p: CDProblem, steps: Steps) -> Optional[bool]:
        return self.d.correct(p, steps)


def _softmax_sample(logits: List[float], rng: random.Random) -> Tuple[int, float]:
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    z = sum(ex)
    i = rng.choices(range(len(ex)), weights=ex)[0]
    return i, math.log(ex[i] / z)


class SimCountdownPolicy:
    """Noisy step generator. logit(move) = skill * 1[next state solvable] + sigma * eps(state, move), with eps a
    fixed (hash-seeded) N(0,1) per state/move (so errors are *systematic*, like a model's misconceptions), then
    temperature softmax; the written result is wrong with probability `slip`."""

    def __init__(self, skill: float = 1.5, sigma: float = 1.0, temperature: float = 1.0, slip: float = 0.1, seed: int = 0):
        self.skill, self.sigma, self.t, self.slip, self.seed = skill, sigma, temperature, slip, seed
        self.d = CountdownDomain()

    def propose(self, p: CDProblem, steps: Steps, k: int, rng: random.Random) -> List[Proposal]:
        cur, _ = self.d.state(p, steps)
        if cur is None or len(cur) < 2:
            return []
        moves = legal_moves(cur)
        logits = []
        for a, op, b, c in moves:
            h = random.Random(zlib.crc32(f"{self.seed}|{cur}|{a}{op}{b}".encode())).gauss(0, 1)
            logits.append((self.skill * solvable(apply_move(cur, a, b, c), p.target) + self.sigma * h) / self.t)
        out = []
        for _ in range(k):
            i, lp = _softmax_sample(logits, rng)
            a, op, b, c = moves[i]
            if rng.random() < self.slip:
                c, lp = c + rng.choice([-2, -1, 1, 2, 10]), lp + math.log(self.slip)
            else:
                lp += math.log(1 - self.slip)
            out.append(Proposal(f"{a}{op}{b}={c}", lp))
        return out


# ------------------------------------------------------------------ TinyLM policy
def lm_prompt(nums: Sequence[int], target: int) -> str:
    return f"{fmt(nums)}>{target}:"


def lm_training_pairs(problems: Sequence[CDProblem], paths_per_problem: int, seed: int,
                      random_moves: int = 1) -> List[Tuple[str, str]]:
    """(state prompt, next step) pairs from random solver solution paths (one step at a time, scratchpad), plus
    `random_moves` uniformly random legal moves per visited state (teaches arithmetic beyond solution moves, at
    the price of a flatter move preference)."""
    rng = random.Random(seed)
    out = []
    for p in problems:
        for _ in range(paths_per_problem):
            cur = tuple(sorted(p.nums))
            for st in random_solution(p, rng):
                out.append((lm_prompt(cur, p.target), st))
                for _ in range(random_moves):
                    a, op, b, c = rng.choice(legal_moves(cur))
                    out.append((lm_prompt(cur, p.target), f"{a}{op}{b}={c}"))
                cur, _ = replay(cur, (st,))
    return out


class TinyLMCountdownPolicy:
    """TinyLM as the step generator. For a state, every legal move prefix "a op b=" is scored by teacher-forced
    log-prob (one batched forward), renormalised over the legal set with temperature; the LM then greedily writes
    the result itself. The per-state categorical is cached, so sampling k proposals costs O(1) after the first call."""

    def __init__(self, model, temperature: float = 1.0):
        self.model, self.t = model, temperature
        self.cache: Dict[Tuple[Nums, int], Tuple[List[str], List[float]]] = {}
        self.d = CountdownDomain()
        self.lm_calls = 0

    def distribution(self, nums: Nums, target: int) -> Tuple[List[str], List[float]]:
        key = (nums, target)
        if key in self.cache:
            return self.cache[key]
        import torch
        from ..training.tinylm import BOS, TOK, generate
        prompt = lm_prompt(nums, target)
        pre = [f"{a}{op}{b}=" for a, op, b, _ in legal_moves(nums)]
        rows = [[BOS] + TOK.encode(prompt + x) for x in pre]
        plen = 1 + len(TOK.encode(prompt))
        L = max(len(r) for r in rows)
        ids = torch.zeros(len(rows), L, dtype=torch.long)
        mask = torch.zeros(len(rows), L)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            mask[i, plen:len(r)] = 1
        self.model.eval()
        with torch.no_grad():
            lp = torch.log_softmax(self.model(ids)[:, :-1].float(), -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            scores = ((lp * mask[:, 1:]).sum(-1) / self.t).tolist()
        res = generate(self.model, [prompt + x for x in pre], max_new=5, temperature=0.0)
        self.lm_calls += 1
        texts = [x + r[0].strip() for x, r in zip(pre, res)]
        m = max(scores)
        z = math.log(sum(math.exp(s - m) for s in scores)) + m
        self.cache[key] = (texts, [s - z for s in scores])
        return self.cache[key]

    def propose(self, p: CDProblem, steps: Steps, k: int, rng: random.Random) -> List[Proposal]:
        cur, _ = self.d.state(p, steps)
        if cur is None or len(cur) < 2:
            return []
        texts, lps = self.distribution(cur, p.target)
        idx = rng.choices(range(len(texts)), weights=[math.exp(x) for x in lps], k=k)
        return [Proposal(texts[i], lps[i]) for i in idx]

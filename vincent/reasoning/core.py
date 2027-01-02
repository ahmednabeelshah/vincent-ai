"""Model-agnostic interfaces for step-level reasoning search.

A reasoning *trajectory* is a tuple of step strings. Search algorithms only talk to:
  * `Domain`        -- semantics: is a prefix terminal, what is its answer, how to render it as text, a state key;
  * `StepGenerator` -- proposes next steps for a prefix, each with a log-probability (an LLM, TinyLM, or simulator);
  * `ValueFn`       -- batch scorer of prefixes in [0, 1] (PRM, ORM, verifier, random);
  * `Verifier`      -- independent checker: validity of the last step and/or final correctness (None = unknown).
Compute is measured in *step generations* (one proposed step = one unit), tracked by `Budget`, so different
algorithms can be compared at matched compute. Value/verifier calls are counted separately.
"""
from __future__ import annotations

import math
import random
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, List, Optional, Protocol, Sequence, Tuple

Steps = Tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    text: str
    logprob: float


class Domain(Protocol):
    def is_terminal(self, problem: Any, steps: Steps) -> bool: ...
    def answer(self, problem: Any, steps: Steps) -> Optional[str]: ...
    def render(self, problem: Any, steps: Steps) -> str: ...
    def key(self, problem: Any, steps: Steps) -> Hashable: ...


class StepGenerator(Protocol):
    def propose(self, problem: Any, steps: Steps, k: int, rng: random.Random) -> List[Proposal]:
        """k i.i.d. samples of the next step (duplicates allowed) with their log-probabilities."""
        ...


class Verifier(Protocol):
    def check_step(self, problem: Any, steps: Steps) -> Optional[bool]: ...
    def check_final(self, problem: Any, steps: Steps) -> Optional[bool]: ...


ValueFn = Callable[[Any, Sequence[Steps]], List[float]]


@dataclass
class Budget:
    max_gens: int
    gens: int = 0
    value_calls: int = 0
    verifier_calls: int = 0

    def remaining(self) -> int:
        return max(0, self.max_gens - self.gens)


@dataclass
class SearchResult:
    steps: Steps
    answer: Optional[str]
    score: float
    verified: Optional[bool]
    gens: int
    value_calls: int
    info: Dict[str, Any] = field(default_factory=dict)


class Ctx:
    """Shared search context: wraps generator/value/verifier with budget accounting and a registry of completed
    trajectories, so every algorithm finalises the same way.

    step_check: prune steps the verifier rejects (independent verification hook).
    final_check: use the verifier's final verdict (goal test) when it is available at test time.
    """

    def __init__(self, domain: Domain, gen: StepGenerator, value: Optional[ValueFn] = None,
                 verifier: Optional[Verifier] = None, budget: int = 64, seed: int = 0,
                 step_check: bool = True, final_check: bool = True, final_value: Optional[ValueFn] = None):
        self.domain, self.gen, self.value, self.verifier = domain, gen, value, verifier
        self.final_value = final_value or value
        self.budget = Budget(budget)
        self.rng = random.Random(seed)
        self.step_check, self.final_check = step_check, final_check
        self.completed: Dict[Steps, float] = {}
        self.counts: Counter = Counter()          # how often each complete trajectory was produced (for voting)
        self.solution: Optional[Steps] = None

    # -------------------------------------------------- accounted primitives
    def propose(self, problem: Any, steps: Steps, k: int) -> List[Proposal]:
        k = min(k, self.budget.remaining())
        if k <= 0:
            return []
        out = self.gen.propose(problem, steps, k, self.rng)
        self.budget.gens += len(out)
        return out

    def values(self, problem: Any, cands: Sequence[Steps]) -> List[float]:
        if not cands:
            return []
        if self.value is None:
            return [0.5] * len(cands)
        self.budget.value_calls += len(cands)
        return [float(v) for v in self.value(problem, list(cands))]

    def step_ok(self, problem: Any, steps: Steps) -> bool:
        if self.verifier is None or not self.step_check or not steps:
            return True
        self.budget.verifier_calls += 1
        return self.verifier.check_step(problem, steps) is not False

    def register(self, problem: Any, steps: Steps) -> float:
        """Record a complete trajectory; returns its score (1/0 if the final verifier decides, else final_value)."""
        self.counts[steps] += 1
        if steps in self.completed:
            return self.completed[steps]
        ok = None
        if self.verifier is not None and self.final_check:
            self.budget.verifier_calls += 1
            ok = self.verifier.check_final(problem, steps)
        if ok is not None:
            v = 1.0 if ok else 0.0
            if ok and self.solution is None:
                self.solution = steps
        elif self.final_value is not None:
            self.budget.value_calls += 1
            v = float(self.final_value(problem, [steps])[0])
        else:
            v = 0.5
        self.completed[steps] = v
        return v

    @property
    def solved(self) -> bool:
        return self.solution is not None

    def done(self) -> bool:
        return self.solved or self.budget.remaining() <= 0

    def result(self, problem: Any, select: str = "value", info: Optional[Dict[str, Any]] = None) -> SearchResult:
        """Finalise: a verified solution if any, else best completed trajectory by `select` in
        {'value', 'vote', 'weighted_vote'} (vote = plurality over domain answers)."""
        info = dict(info or {})
        g, vc = self.budget.gens, self.budget.value_calls
        if self.solution is not None:
            s = self.solution
            return SearchResult(s, self.domain.answer(problem, s), 1.0, True, g, vc, info)
        if not self.completed:
            return SearchResult((), None, 0.0, None, g, vc, info)
        items = list(self.completed.items())
        if select in ("vote", "weighted_vote"):
            tally: Counter = Counter()
            for s, v in items:
                tally[self.domain.answer(problem, s)] += self.counts[s] * (v if select == "weighted_vote" else 1.0)
            best_ans, w = tally.most_common(1)[0]
            s = max((x for x in items if self.domain.answer(problem, x[0]) == best_ans), key=lambda x: x[1])[0]
            score = info["vote_share"] = w / max(1e-9, sum(tally.values()))
        else:
            s, score = max(items, key=lambda x: x[1])
        ver = None if self.verifier is None or not self.final_check else self.verifier.check_final(problem, s)
        return SearchResult(s, self.domain.answer(problem, s), score, ver, g, vc, info)


# ------------------------------------------------------------------ value adapters
def verifier_value(verifier: Verifier, domain: Domain) -> ValueFn:
    """Uninformed guidance: 0 if any step fails the step check, the final verdict on terminals, else 0.5."""
    def f(problem: Any, cands: Sequence[Steps]) -> List[float]:
        out = []
        for s in cands:
            if any(verifier.check_step(problem, s[:i + 1]) is False for i in range(len(s))):
                out.append(0.0)
            elif domain.is_terminal(problem, s):
                r = verifier.check_final(problem, s)
                out.append(0.5 if r is None else float(r))
            else:
                out.append(0.5)
        return out
    return f


def random_value(seed: int = 0) -> ValueFn:
    """Deterministic pseudo-random scores (hash of seed + prefix): the 'no guidance' control."""
    def f(problem: Any, cands: Sequence[Steps]) -> List[float]:
        return [zlib.crc32(f"{seed}|{problem}|{'|'.join(s)}".encode()) / 2 ** 32 for s in cands]
    return f


def entropy(props: Sequence[Proposal]) -> float:
    """Empirical entropy (nats) of a sample of proposals: a model-agnostic uncertainty signal."""
    c = Counter(p.text for p in props)
    n = sum(c.values())
    return -sum(v / n * math.log(v / n) for v in c.values()) if n else 0.0

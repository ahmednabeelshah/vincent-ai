"""Adaptive reasoning controller: verifier-in-the-loop hypothesis search with localized repair, calibrated
adaptive stopping and cross-problem compute allocation.

This module *composes* the existing step-level interfaces (`core.Ctx`, `Domain`, `StepGenerator`) and search
primitives (`search.rollout`). It adds what `search.py` does not have:

1. **Independent, imperfect verification** (:class:`NoisyVerifier`). A separate checker (in production: a
   different model, prompt or tool) whose verdict on a step / final answer is wrong with known rates
   ``P(accept | correct) = tpr`` and ``P(reject | wrong) = tnr``, estimated on held-out problems. Verdicts are
   deterministic per (problem, prefix, view) so re-asking the same view does not average noise away;
   different ``view`` indices are independent; a fraction ``sys_err`` of items is wrong in *every* view
   (correlated verifier errors). Each call costs ``verify_cost`` step-generation equivalents.
2. **Bayesian step posteriors.** For a prefix ending in step ``x_t``:
   ``logit P(x_t ok | verdicts) = logit(step_prior) + sum_v LLR(v)`` with ``LLR(accept) = log(tpr / (1 - tnr))``
   and ``LLR(reject) = log((1 - tpr) / tnr)``. A trajectory's correctness estimate is the product of its step
   posteriors (unverified steps contribute the prior).
3. **Stepwise hypothesis exploration with verification, repair and backtracking.** Each pass builds a
   trajectory one step at a time: next-step samples are pooled (plurality = the policy's leading hypothesis;
   samples accumulate across passes), candidates are verified in frequency order with a frequency-informed
   prior, a second view is bought only while the posterior is ambiguous, rejected candidates are replaced by
   unseen alternatives (repair), and when nothing is accepted the controller backtracks one step and bans the
   parent step. Verdicts are cached per prefix, so extra passes reuse earlier verification.
4. **Alternative-hypothesis passes.** While the (calibrated) confidence is below the target, further passes
   draw fresh samples, so competing answers can appear and be compared by posterior.
5. **Adaptive stopping + calibration.** Confidence features (:data:`FEATURES`: leader posterior, vote share,
   distinct answers, verification coverage, repairs, compute fraction, runner-up posterior, weakest-step
   sample share, backtracks) are mapped to P(correct)
   by an optional :class:`calibration.FeatureCalibrator` fitted on disjoint problems; the controller stops as
   soon as that calibrated confidence reaches ``target``.
6. **Dynamic compute budgets across problems** (:func:`allocate`): a pool budget is spent in chunks on the
   problem with the highest marginal value (lowest calibrated confidence / highest posterior-predictive
   success rate) instead of a fixed per-problem split; solved or confident problems release their budget.

Compute accounting: ``compute = step generations + verify_cost * verifier calls``. Every comparison in
``experiments/frontier_adaptive_reasoning.py`` is at matched mean compute. Everything here is model-agnostic
orchestration; with the simulated generators in this package it measures policy behaviour under a noise
model, not the reasoning ability of any language model.
"""
from __future__ import annotations

import math
import random
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .core import Ctx, Steps
from .search import rollout

Truth = Callable[[Any, Steps], bool]


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -60 else 0.0


# ------------------------------------------------------------------ independent imperfect verifier
class NoisyVerifier:
    """Simulated independent verifier with known operating point (see module docstring).

    ``step_truth(problem, prefix)`` / ``final_truth(problem, steps)`` are the exact labels the simulator
    corrupts; the controller never sees them, only the verdicts."""

    def __init__(self, step_truth: Truth, final_truth: Optional[Truth] = None, tpr: float = 0.9,
                 tnr: float = 0.8, sys_err: float = 0.0, seed: int = 0):
        if not (0.5 < tpr < 1 and 0.5 < tnr < 1):
            raise ValueError("verifier must be better than chance and imperfect: 0.5 < tpr, tnr < 1")
        self.step_truth, self.final_truth = step_truth, final_truth
        self.tpr, self.tnr, self.sys_err, self.seed = tpr, tnr, sys_err, seed
        self.calls = 0

    def _u(self, *parts: Any) -> float:
        return zlib.crc32("|".join(map(str, (self.seed,) + parts)).encode()) / 2 ** 32

    def _verdict(self, truth: bool, key: str, view: int) -> bool:
        self.calls += 1
        if self._u("sys", key) < self.sys_err:          # correlated error: wrong in every view
            return not truth
        u = self._u("v", key, view)
        return (u < self.tpr) if truth else not (u < self.tnr)

    def check_step(self, problem: Any, steps: Steps, view: int = 0) -> bool:
        return self._verdict(bool(self.step_truth(problem, steps)), f"s|{problem}|{'|'.join(steps)}", view)

    def check_final(self, problem: Any, steps: Steps, view: int = 0) -> Optional[bool]:
        if self.final_truth is None:
            return None
        return self._verdict(bool(self.final_truth(problem, steps)), f"f|{problem}|{'|'.join(steps)}", view)


# ------------------------------------------------------------------ controller
@dataclass
class AdaptiveConfig:
    max_compute: int = 48            # hard cap: gens + verify_cost * verifier calls
    verify_cost: int = 1
    target: float = 0.9              # stop once (calibrated) confidence >= target
    k_min: int = 2                   # samples per step per pass
    k_max: int = 4                   # widen to this many when the k_min samples disagree
    agree: float = 0.99
    views: int = 2                   # max independent verifier views per step
    ambiguous: Tuple[float, float] = (0.25, 0.75)
    accept: float = 0.5              # a step is accepted when its posterior >= accept
    alt_tries: int = 4               # extra samples drawn to find an alternative after all candidates fail
    max_backtracks: int = 4          # per pass
    step_prior: float = 0.85         # prior P(step correct), estimate on held-out problems
    prior_strength: float = 2.0      # pseudo-count mixing step_prior with the policy's sample frequency
    tpr: float = 0.9                 # verifier operating point *as believed by the controller*
    tnr: float = 0.8
    verify: bool = True
    repair: bool = True              # explore alternative steps when every sampled candidate is rejected
    backtrack: bool = False          # off by default: hurt accuracy on dev AND fresh seeds (independent-step
                                     # domains); untested on dead-end domains -- enable only with evidence
    explore: bool = True             # extra passes while not confident (False = a single pass)
    max_len: int = 64


FEATURES = ("leader_post", "vote_share", "n_answers", "n_passes", "verified_frac", "repairs", "compute_frac",
            "runner_up_post", "min_step_share", "backtracks")


@dataclass
class AdaptiveResult:
    steps: Steps
    answer: Optional[str]
    confidence: float
    raw_confidence: float
    features: List[float]
    compute: int
    gens: int
    verifier_calls: int
    repairs: int
    backtracks: int
    passes: int
    stopped: str
    seconds: float
    info: Dict[str, Any] = field(default_factory=dict)


class AdaptiveReasoner:
    """Resumable per-problem controller. ``advance(extra)`` raises the compute cap by ``extra`` (or to
    ``cfg.max_compute`` when None) and runs passes until confident, exhausted, or out of budget.

    One *pass* builds a trajectory step by step. At prefix ``s``: draw ``k_min`` next-step samples (widen to
    ``k_max`` on disagreement; samples accumulate across passes). Without a verifier the plurality step is taken
    (this reduces to ``search.uncertainty_stepwise``). With a verifier, candidates are checked in frequency order
    with prior ``(count + prior_strength * step_prior) / (n + prior_strength)``; a second view is requested only
    while the posterior is ambiguous; the first candidate with posterior >= ``accept`` is taken. If all are
    rejected, up to ``alt_tries`` further samples look for an unseen alternative (repair); if none is accepted
    the controller backtracks one step (banning the parent step) or, out of backtracks, keeps the best-posterior
    candidate. Verdicts are cached per prefix, so later passes reuse earlier verification."""

    def __init__(self, ctx: Ctx, problem: Any, cfg: AdaptiveConfig, verifier: Optional[NoisyVerifier] = None,
                 calibrator: Optional[Callable[[Sequence[float]], float]] = None):
        if cfg.verify and verifier is None:
            raise ValueError("cfg.verify requires a verifier")
        if not 1 <= cfg.k_min <= cfg.k_max:
            raise ValueError("need 1 <= k_min <= k_max")
        self.ctx, self.p, self.cfg, self.ver, self.cal = ctx, problem, cfg, verifier, calibrator
        self.trajs: Counter = Counter()
        self.samples: Dict[Steps, Counter] = defaultdict(Counter)
        self.verdicts: Dict[Steps, List[bool]] = defaultdict(list)
        self.banned: Dict[Steps, Set[str]] = defaultdict(set)
        self.vcalls = self.repairs = self.backtracks = self.passes = 0
        self.cap = 0
        self.stopped = "budget"
        self.done = False
        self.seconds = 0.0
        self.trace: Optional[List[Tuple[List[float], Optional[str], int]]] = None   # (features, leader, compute)
        self._converged = False
        a, r = cfg.tpr, cfg.tnr
        self.llr_acc, self.llr_rej = math.log(a / (1 - r)), math.log((1 - a) / r)

    # ---------------------------------------------------------- accounting
    @property
    def compute(self) -> int:
        return self.ctx.budget.gens + self.cfg.verify_cost * self.vcalls

    def _room(self) -> int:
        return min(self.cap, self.cfg.max_compute) - self.compute

    def _propose(self, prefix: Steps, k: int) -> List[str]:
        room = self._room()
        if room <= 0 or k <= 0:
            return []
        self.ctx.budget.max_gens = self.ctx.budget.gens + room
        return [q.text for q in self.ctx.propose(self.p, prefix, min(k, room))]

    def _rollout(self, prefix: Steps) -> Optional[Steps]:
        room = self._room()
        if room <= 0:
            return None
        self.ctx.budget.max_gens = self.ctx.budget.gens + room
        s = rollout(self.ctx, self.p, prefix, check=False, max_len=self.cfg.max_len)
        if not self.ctx.domain.is_terminal(self.p, s):
            return None
        self.trajs[s] += 1
        return s

    def _verify(self, prefix: Steps) -> bool:
        if self._room() < self.cfg.verify_cost:
            return False
        view = len(self.verdicts[prefix])
        self.verdicts[prefix].append(self.ver.check_step(self.p, prefix, view))
        self.vcalls += 1
        return True

    # ---------------------------------------------------------- beliefs
    def step_prior(self, prefix: Steps) -> float:
        if not prefix:
            return self.cfg.step_prior
        cnt = self.samples.get(prefix[:-1])
        n = sum(cnt.values()) if cnt else 0
        c = cnt[prefix[-1]] if cnt else 0
        a = self.cfg.prior_strength
        return (c + a * self.cfg.step_prior) / (n + a) if n + a > 0 else self.cfg.step_prior

    def step_post(self, prefix: Steps) -> float:
        lo = _logit(self.step_prior(prefix))
        for v in self.verdicts.get(prefix, ()):
            lo += self.llr_acc if v else self.llr_rej
        return _sigmoid(lo)

    def traj_post(self, s: Steps) -> float:
        out = 1.0
        for t in range(len(s)):
            out *= self.step_post(s[:t + 1])
        return out

    def _answers(self) -> Dict[Optional[str], Tuple[float, int, Steps]]:
        """answer -> (best trajectory posterior, total count, best trajectory)."""
        agg: Dict[Optional[str], Tuple[float, int, Steps]] = {}
        for s, c in self.trajs.items():
            a = self.ctx.domain.answer(self.p, s)
            tp = self.traj_post(s)
            if a not in agg:
                agg[a] = (tp, c, s)
            else:
                bp, bc, bs = agg[a]
                agg[a] = (tp, bc + c, s) if tp > bp else (bp, bc + c, bs)
        return agg

    def _ranked(self) -> List[Tuple[Optional[str], Tuple[float, int, Steps]]]:
        agg = self._answers()
        key = (lambda kv: (kv[0] is not None, kv[1][0], kv[1][1])) if self.cfg.verify else \
              (lambda kv: (kv[0] is not None, kv[1][1], kv[1][0]))
        return sorted(agg.items(), key=key, reverse=True)

    def features(self) -> List[float]:
        ranked = self._ranked()
        n = sum(self.trajs.values())
        cf = self.compute / self.cfg.max_compute
        if not ranked:
            return [0.0, 0.0, 0.0, 0.0, 0.0, float(self.repairs), cf, 0.0, 0.0, float(self.backtracks)]
        (_, (lp, lc, ls)) = ranked[0]
        ru = ranked[1][1][0] if len(ranked) > 1 else 0.0
        ver = sum(1 for t in range(len(ls)) if self.verdicts.get(ls[:t + 1])) / max(1, len(ls))
        shares = []
        for t in range(len(ls)):
            cnt = self.samples.get(ls[:t])
            tot = sum(cnt.values()) if cnt else 0
            shares.append(cnt[ls[t]] / tot if tot else 0.0)
        return [lp, lc / max(1, n), float(len(ranked)), float(n), ver, float(self.repairs), cf, ru,
                min(shares) if shares else 0.0, float(self.backtracks)]

    def raw_confidence(self) -> float:
        if not self.trajs:
            return 0.0
        f = self.features()
        return f[0] if self.cfg.verify else f[8]      # leader posterior / weakest step's sample share

    def confidence(self) -> float:
        return float(self.cal(self.features())) if self.cal is not None else self.raw_confidence()

    # ---------------------------------------------------------- one pass
    def _accept(self, pre: Steps) -> Optional[float]:
        """Verify ``pre`` (last step) adaptively; returns its posterior, or None when out of budget."""
        lo, hi = self.cfg.ambiguous
        if not self.verdicts.get(pre) and not self._verify(pre):
            return None
        post = self.step_post(pre)
        while lo < post < hi and len(self.verdicts[pre]) < self.cfg.views:
            if not self._verify(pre):
                return None
            post = self.step_post(pre)
        return post

    def _choose(self, s: Steps, verify: bool, fresh: bool) -> Tuple[Optional[str], bool]:
        """Returns (step, accepted). step None means out of budget / no proposals. ``fresh`` draws k_min new
        samples even at an already-visited prefix (exploration); otherwise only a first visit samples."""
        cfg = self.cfg
        cnt = self.samples[s]
        if fresh or sum(cnt.values()) < cfg.k_min:
            cnt.update(self._propose(s, cfg.k_min))
        if not cnt:
            return None, False
        n = sum(cnt.values())
        if cnt.most_common(1)[0][1] / n < cfg.agree and n < cfg.k_max:
            cnt.update(self._propose(s, cfg.k_max - n))
        cands = [t for t, _ in cnt.most_common() if t not in self.banned[s]]
        if not verify:
            return (cands[0] if cands else cnt.most_common(1)[0][0]), True
        posts: Dict[str, float] = {}
        for t in cands:
            post = self._accept(s + (t,))
            if post is None:
                break
            posts[t] = post
            if post >= cfg.accept:
                return t, True
        if cfg.repair and len(posts) == len(cands):
            for _ in range(cfg.alt_tries):
                alt = self._propose(s, 1)
                if not alt:
                    break
                cnt.update(alt)
                t = alt[0]
                if t in self.banned[s] or t in posts:
                    continue
                post = self._accept(s + (t,))
                if post is None:
                    break
                posts[t] = post
                if post >= cfg.accept:
                    self.repairs += 1
                    return t, True
        if posts:
            return max(posts, key=lambda t: (posts[t], cnt[t])), len(posts) == 0
        return (cands[0] if cands else cnt.most_common(1)[0][0]), False

    def _pass(self, verify: bool, fresh: bool) -> Optional[Steps]:
        s: Steps = ()
        backtracks = 0
        while not self.ctx.domain.is_terminal(self.p, s) and len(s) < self.cfg.max_len:
            t, ok = self._choose(s, verify, fresh)
            if t is None:
                return None
            if not ok and self.cfg.backtrack and s and backtracks < self.cfg.max_backtracks and self._room() > 0:
                self.banned[s[:-1]].add(s[-1])
                s = s[:-1]
                backtracks += 1
                self.backtracks += 1
                continue
            s = s + (t,)
        if not self.ctx.domain.is_terminal(self.p, s):
            return None
        self.trajs[s] += 1
        self.passes += 1
        return s

    # ---------------------------------------------------------- main loop
    def advance(self, extra: Optional[int] = None) -> None:
        """Anytime schedule: pass 0 is a cheap unverified stepwise pass (an answer exists early); later passes
        verify inline and repair/backtrack, reusing cached samples and verdicts. A pass that costs nothing
        (everything cached, same trajectory) switches the next pass to fresh sampling (exploration)."""
        if self.done:
            return
        t0 = time.perf_counter()
        self.cap = self.cfg.max_compute if extra is None else min(self.cfg.max_compute, self.cap + extra)
        while self._room() > 0:
            before = self.compute
            verify = self.cfg.verify and self.passes > 0
            fresh = (not self.cfg.verify and self.passes > 0) or self._converged
            if self._pass(verify, fresh) is None:
                break
            self._converged = self.compute == before
            if self.trace is not None:
                self.trace.append((self.features(), self._ranked()[0][0], self.compute))
            if self.confidence() >= self.cfg.target:
                self.stopped, self.done = "confident", True
                break
            if not self.cfg.explore and (self.passes >= 2 or not self.cfg.verify):
                self.stopped, self.done = "single_pass", True
                break
        if self.compute >= self.cfg.max_compute and not self.done:
            self.stopped, self.done = "budget", True
        self.seconds += time.perf_counter() - t0

    def result(self) -> AdaptiveResult:
        ranked = self._ranked()
        steps: Steps = ranked[0][1][2] if ranked else ()
        ans = ranked[0][0] if ranked else None
        return AdaptiveResult(steps, ans, self.confidence(), self.raw_confidence(), self.features(), self.compute,
                              self.ctx.budget.gens, self.vcalls, self.repairs, self.backtracks, self.passes,
                              self.stopped, self.seconds, {"n_answers": len(ranked)})


def adaptive_reason(ctx: Ctx, problem: Any, cfg: AdaptiveConfig, verifier: Optional[NoisyVerifier] = None,
                    calibrator: Optional[Callable[[Sequence[float]], float]] = None) -> AdaptiveResult:
    r = AdaptiveReasoner(ctx, problem, cfg, verifier, calibrator)
    r.advance()
    return r.result()


# ------------------------------------------------------------------ fixed-budget verifier baseline
def verifier_rerank(ctx: Ctx, problem: Any, n: int, verifier: NoisyVerifier, cfg: AdaptiveConfig) -> AdaptiveResult:
    """Common baseline: n independent rollouts, every distinct trajectory verified step by step with one view,
    select the answer whose best trajectory has the highest posterior (no repair, no adaptive stopping)."""
    r = AdaptiveReasoner(ctx, problem, AdaptiveConfig(**{**cfg.__dict__, "target": 2.0, "prior_strength": 0.0}),
                         verifier, None)
    r.cap = r.cfg.max_compute
    t0 = time.perf_counter()
    for _ in range(n):
        if r._rollout(()) is None:
            break
    for s in list(r.trajs):
        for t in range(len(s)):
            if not r.verdicts.get(s[:t + 1]) and not r._verify(s[:t + 1]):
                break
    r.seconds = time.perf_counter() - t0
    r.stopped = "fixed"
    return r.result()


# ------------------------------------------------------------------ cross-problem allocation
class GoalTestSolver:
    """Resumable best-of-N with an exact goal test (e.g. Countdown): rollouts until solved or budget."""

    def __init__(self, ctx: Ctx, problem: Any):
        self.ctx, self.p = ctx, problem
        self.attempts = self.failures = 0
        self.done = False

    @property
    def compute(self) -> int:
        return self.ctx.budget.gens

    @property
    def solved(self) -> bool:
        return self.ctx.solved

    def advance(self, extra: int) -> None:
        self.ctx.budget.max_gens = self.ctx.budget.gens + extra
        while not self.ctx.solved and self.ctx.budget.remaining() > 0:
            s = rollout(self.ctx, self.p, check=self.ctx.step_check)
            if not self.ctx.domain.is_terminal(self.p, s):
                break
            self.attempts += 1
            self.ctx.register(self.p, s)
            if not self.ctx.solved:
                self.failures += 1
        self.done = self.ctx.solved


def fit_beta_prior(successes: Sequence[int], trials: Sequence[int]) -> Tuple[float, float]:
    """Method-of-moments Beta(a, b) prior on per-attempt success rates (empirical Bayes); (1, 1) fallback."""
    rates = [s / t for s, t in zip(successes, trials) if t > 0]
    if len(rates) < 3:
        return 1.0, 1.0
    m = sum(rates) / len(rates)
    v = sum((r - m) ** 2 for r in rates) / (len(rates) - 1)
    if not (0 < m < 1) or v <= 0 or v >= m * (1 - m):
        return 1.0, 1.0
    k = m * (1 - m) / v - 1
    return max(1e-2, m * k), max(1e-2, (1 - m) * k)


def allocate(solvers: Sequence[Any], total: int, chunk: int, priority: Callable[[Any], float],
             probe: int = 0, floor: Optional[float] = None, per_cap: Optional[int] = None) -> Dict[str, Any]:
    """Spend ``total`` compute over ``solvers`` (objects with ``advance(extra)``, ``compute``, ``done``).

    Optional probe round of ``probe`` compute each, then repeatedly give ``chunk`` to the not-done solver with
    the highest ``priority`` (ties: least compute). Solvers whose priority is below ``floor`` or that reached
    ``per_cap`` are skipped (no floor by default). Returns spend statistics; unspent compute is reported, never silently used."""
    spent = 0
    for s in solvers:
        if probe and spent < total:
            before = s.compute
            s.advance(min(probe, total - spent))
            spent += s.compute - before
    rounds = 0
    while spent < total:
        live = [s for s in solvers if not s.done and (per_cap is None or s.compute < per_cap)]
        if floor is not None:
            live = [s for s in live if priority(s) >= floor]
        if not live:
            break
        best = max(live, key=lambda s: (priority(s), -s.compute))
        before = best.compute
        give = min(chunk, total - spent) if per_cap is None else min(chunk, total - spent, per_cap - best.compute)
        best.advance(give)
        used = best.compute - before
        spent += used
        rounds += 1
        if used == 0:
            best.done = True
    return {"spent": spent, "unspent": total - spent, "rounds": rounds}

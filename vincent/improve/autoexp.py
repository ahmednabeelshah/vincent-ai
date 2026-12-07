"""Autonomous experimentation system (Part B).

Pipeline:  Hypothesis -> trials (control/treatment x seeds) run by a BoundedExecutor -> metric collection ->
Welch t-test + bootstrap CI + Hedges' g per hypothesis -> Holm correction across the family -> decision ->
reproduction run of accepted hypotheses on NEW seeds -> reproducible / irreproducible.

Decision rule for a hypothesis H with direction d (greater|less), minimum effect m and family-wise level alpha:
  accepted       Holm-adjusted one-sided p < alpha  AND  observed effect in direction d >= m
  refuted        the opposite one-sided test is significant after the same correction (effect in the wrong direction)
  not_supported  otherwise (includes "significant but smaller than m": statistically real, practically irrelevant)
Reproduction: an accepted H is re-run with disjoint seeds; it is *reproduced* iff the replication's one-sided
p < alpha (single pre-registered test, no correction needed) and its effect has the claimed sign; else
*irreproducible* and the acceptance is withdrawn.

Config generators: ``grid`` (Cartesian product), ``random_configs`` (i.i.d. draws), ``sobol_configs`` (scrambled
Sobol low-discrepancy sequence via scipy.stats.qmc; for n points its star discrepancy is O((log n)^d / n) vs
O(n^-1/2) for random, i.e. better space coverage per trial). Dimensions: Uniform, LogUniform, IntRange, Choice.

BoundedExecutor: each trial runs in a forked child process with RLIMIT_CPU (hard CPU-seconds cap enforced by the
kernel), a wall-clock timeout (child killed), single-threaded torch, and a global wall budget across trials
(remaining trials are recorded as ``skipped_budget``). Statuses: ok | timeout | error | cpu_limit | skipped_budget.
"""
from __future__ import annotations

import itertools
import math
import multiprocessing as mp
import os
import random
import resource
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import stats

TrialFn = Callable[[Dict[str, Any], int], Dict[str, float]]


# ------------------------------------------------------------------ search spaces & generators
@dataclass(frozen=True)
class Uniform:
    lo: float
    hi: float

    def at(self, u: float) -> float:
        return self.lo + u * (self.hi - self.lo)


@dataclass(frozen=True)
class LogUniform:
    lo: float
    hi: float

    def at(self, u: float) -> float:
        return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))


@dataclass(frozen=True)
class IntRange:
    lo: int
    hi: int

    def at(self, u: float) -> int:
        return min(self.hi, self.lo + int(u * (self.hi - self.lo + 1)))


@dataclass(frozen=True)
class Choice:
    options: tuple

    def at(self, u: float) -> Any:
        return self.options[min(len(self.options) - 1, int(u * len(self.options)))]


def grid(space: Dict[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    keys = list(space)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]


def random_configs(space: Dict[str, Any], n: int, seed: int = 0) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    return [{k: d.at(rng.random()) for k, d in space.items()} for _ in range(n)]


def sobol_configs(space: Dict[str, Any], n: int, seed: int = 0) -> List[Dict[str, Any]]:
    from scipy.stats import qmc
    keys = list(space)
    u = qmc.Sobol(d=len(keys), scramble=True, seed=seed).random(n)
    return [{k: space[k].at(float(row[i])) for i, k in enumerate(keys)} for row in u]


# ------------------------------------------------------------------ executor
@dataclass
class TrialResult:
    config: Dict[str, Any]
    seed: int
    status: str
    metrics: Dict[str, float] = field(default_factory=dict)
    wall_s: float = 0.0
    cpu_s: float = 0.0
    error: str = ""


def _child(fn: TrialFn, config: Dict[str, Any], seed: int, cpu_s: int, conn) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 5))
        os.environ["OMP_NUM_THREADS"] = "1"
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:  # pragma: no cover
            pass
        conn.send(("ok", fn(config, seed), ""))
    except BaseException as e:  # noqa: BLE001 - report every failure to the parent
        conn.send(("error", {}, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
    finally:
        conn.close()


class BoundedExecutor:
    def __init__(self, timeout_s: float = 120.0, cpu_s: int = 120, total_budget_s: float = 600.0, isolate: bool = True):
        self.timeout_s, self.cpu_s, self.budget, self.isolate = timeout_s, cpu_s, total_budget_s, isolate
        self.spent = 0.0
        self.results: List[TrialResult] = []

    def run(self, fn: TrialFn, config: Dict[str, Any], seed: int) -> TrialResult:
        if self.spent >= self.budget:
            r = TrialResult(config, seed, "skipped_budget")
            self.results.append(r)
            return r
        t0 = time.time()
        ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        if not self.isolate:
            c0 = time.process_time()
            try:
                r = TrialResult(config, seed, "ok", fn(config, seed))
            except Exception as e:  # noqa: BLE001
                r = TrialResult(config, seed, "error", error=f"{type(e).__name__}: {e}")
            r.cpu_s = time.process_time() - c0
        else:
            ctx = mp.get_context("fork")
            parent, child = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(fn, config, seed, self.cpu_s, child), daemon=True)
            p.start()
            child.close()
            status, metrics, err = "timeout", {}, f"wall timeout {self.timeout_s}s"
            if parent.poll(self.timeout_s):
                try:
                    status, metrics, err = parent.recv()
                except EOFError:
                    status, err = "error", "child died without result"
            p.join(1.0)
            if p.is_alive():
                p.kill()
                p.join()
            if status != "ok" and p.exitcode is not None and p.exitcode < 0 and -p.exitcode in (24, 9) and status != "timeout":
                status, err = "cpu_limit", f"killed by signal {-p.exitcode} (RLIMIT_CPU={self.cpu_s}s)"
            ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            r = TrialResult(config, seed, status, metrics, error=err)
            r.cpu_s = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
        r.wall_s = time.time() - t0
        self.spent += r.wall_s
        self.results.append(r)
        return r


# ------------------------------------------------------------------ hypotheses
@dataclass
class Hypothesis:
    name: str
    claim: str
    metric: str
    direction: str                     # greater | less  (treatment vs control)
    min_effect: float
    control: Dict[str, Any]
    treatment: Dict[str, Any]
    trial: str                         # key into the trial registry
    seeds: List[int]
    repro_seeds: List[int]


@dataclass
class HypothesisResult:
    hypothesis: Dict[str, Any]
    control: List[float]
    treatment: List[float]
    control_summary: Dict[str, float]
    treatment_summary: Dict[str, float]
    effect: float
    welch: Dict[str, float]
    welch_opposite: Dict[str, float]
    bootstrap: Dict[str, float]
    hedges_g: float
    p_holm: float = 1.0
    p_holm_opposite: float = 1.0
    decision: str = "pending"
    reproduction: Optional[Dict[str, Any]] = None
    failed_trials: int = 0


def _sign(direction: str) -> int:
    if direction not in ("greater", "less"):
        raise ValueError("direction must be 'greater' or 'less'")
    return 1 if direction == "greater" else -1


class AutoExperimenter:
    def __init__(self, registry: Dict[str, TrialFn], executor: BoundedExecutor, alpha: float = 0.05,
                 on_trial: Optional[Callable[[Hypothesis, str, TrialResult], None]] = None):
        self.registry, self.ex, self.alpha, self.on_trial = registry, executor, alpha, on_trial

    def _arm(self, h: Hypothesis, arm: str, cfg: Dict[str, Any], seeds: Sequence[int]):
        vals, failed = [], 0
        for s in seeds:
            r = self.ex.run(self.registry[h.trial], cfg, s)
            if self.on_trial:
                self.on_trial(h, arm, r)
            if r.status == "ok" and h.metric in r.metrics:
                vals.append(float(r.metrics[h.metric]))
            else:
                failed += 1
        return vals, failed

    def evaluate(self, h: Hypothesis, seeds: Sequence[int]) -> HypothesisResult:
        a, fa = self._arm(h, "control", h.control, seeds)
        b, fb = self._arm(h, "treatment", h.treatment, seeds)
        sg = _sign(h.direction)
        opp = "less" if h.direction == "greater" else "greater"
        if len(a) < 2 or len(b) < 2:
            nan = {"t": 0.0, "df": 0.0, "p": 1.0, "delta": 0.0}
            return HypothesisResult(asdict(h), a, b, stats.mean_std(a), stats.mean_std(b), 0.0, nan, nan,
                                    {"delta": 0.0, "lo": 0.0, "hi": 0.0}, 0.0, decision="insufficient_data", failed_trials=fa + fb)
        return HypothesisResult(asdict(h), a, b, stats.mean_std(a), stats.mean_std(b), sg * (sum(b) / len(b) - sum(a) / len(a)),
                                stats.welch(a, b, h.direction), stats.welch(a, b, opp), stats.bootstrap_diff(a, b),
                                stats.hedges_g(a, b), failed_trials=fa + fb)

    def decide(self, results: List[HypothesisResult]) -> List[HypothesisResult]:
        idx = [i for i, r in enumerate(results) if r.decision != "insufficient_data"]
        adj = stats.holm([results[i].welch["p"] for i in idx])
        adj_o = stats.holm([results[i].welch_opposite["p"] for i in idx])
        for k, i in enumerate(idx):
            r = results[i]
            r.p_holm, r.p_holm_opposite = adj[k], adj_o[k]
            mfx = r.hypothesis["min_effect"]
            if r.p_holm < self.alpha and r.effect >= mfx:
                r.decision = "accepted"
            elif r.p_holm_opposite < self.alpha:
                r.decision = "refuted"
            else:
                r.decision = "not_supported" if not (r.p_holm < self.alpha) else "not_supported_below_min_effect"
        return results

    def reproduce(self, h: Hypothesis, r: HypothesisResult) -> Dict[str, Any]:
        rr = self.evaluate(h, h.repro_seeds)
        ok = rr.welch["p"] < self.alpha and rr.effect > 0
        rep = {"seeds": h.repro_seeds, "control": rr.control, "treatment": rr.treatment, "effect": rr.effect, "p": rr.welch["p"],
               "bootstrap": rr.bootstrap, "status": "reproduced" if ok else "irreproducible"}
        r.reproduction = rep
        if not ok:
            r.decision = "accepted_but_irreproducible"
        return rep

    def run(self, hyps: Sequence[Hypothesis]) -> List[HypothesisResult]:
        res = self.decide([self.evaluate(h, h.seeds) for h in hyps])
        for h, r in zip(hyps, res):
            if r.decision == "accepted":
                self.reproduce(h, r)
        return res

    def recommend(self, trial: str, metric: str, configs: Sequence[Dict[str, Any]], seeds: Sequence[int],
                  maximize: bool = True) -> Dict[str, Any]:
        """Evaluate every config on ``seeds``; rank by mean metric. Reports whether the winner is separable from the
        runner-up (Welch, one-sided) -- with few seeds the 'best' config is often not significantly best."""
        table = []
        for cfg in configs:
            vals = []
            for s in seeds:
                r = self.ex.run(self.registry[trial], cfg, s)
                if r.status == "ok" and metric in r.metrics:
                    vals.append(float(r.metrics[metric]))
            if vals:
                table.append({"config": cfg, **stats.mean_std(vals), "values": vals})
        table.sort(key=lambda t: t["mean"], reverse=maximize)
        sep = None
        if len(table) >= 2 and table[0]["n"] >= 2 and table[1]["n"] >= 2:
            sep = stats.welch(table[1]["values"], table[0]["values"], "greater" if maximize else "less")
        return {"best": table[0] if table else None, "table": table, "best_vs_runner_up": sep}

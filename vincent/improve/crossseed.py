"""Cross-seed autonomous experiment runner (rebuild of the lost Part B `autoexp`/`trials`, spec: docs/research/ws_improve.md).

Why: the ws_improve headline used a paired bootstrap over pooled final ITEMS (n=2244), whose CI reflects item noise, not
run-to-run (seed) variance. Promotion and research claims must be decided on SEED-LEVEL statistics: one number per
independent run, compared with Welch's t-test, with Holm correction across the family of hypotheses tested together.

Protocol
  1. Pre-registration. A ``Hypothesis`` fixes, before any trial runs: the primary metric, its direction, the minimum effect
     worth acting on, alpha, the seeds, and the two arm configs. ``Hypothesis.digest()`` hashes that spec; the result
     records it and ``analyze`` refuses metrics that differ from the registered one (no metric shopping after the fact).
  2. Bounded execution. ``BoundedExecutor`` runs (hypothesis, arm, seed) trials with a max-trial cap, a total wall-clock
     budget and a per-trial timeout. A trial that errors, times out or returns a non-finite / missing primary metric is
     recorded as failed and is never imputed; a hypothesis with fewer than ``min_seeds`` successful seeds per arm is
     ``inconclusive``.
  3. Analysis. Per hypothesis: seed-level Welch (one-sided in the registered direction), Hedges' g, bootstrap CI of the
     difference of seed means; Holm-adjusted p across the family. ``supported`` iff adj p < alpha, the effect is at least
     ``min_effect`` in the registered direction and the CI excludes zero.
  4. Reproduction. Every supported hypothesis is re-run on NEW, disjoint seeds. It is ``reproduced`` only if the fresh
     run is again significant (unadjusted one-sided p < alpha) in the same direction with effect >= min_effect / 2;
     otherwise it is marked ``irreproducible`` and must not be used for promotion.

``seed_level_gate`` is the promotion-facing form: candidate vs base per-seed scores -> verdict + numbers, used by
``vincent.improve.promotion.PromotionEvidence``.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import stats

TrialFn = Callable[[Dict[str, Any], int], Dict[str, float]]


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


@dataclass(frozen=True)
class Hypothesis:
    name: str
    statement: str
    metric: str                               # pre-registered primary metric (key in the trial result)
    baseline: Dict[str, Any]
    treatment: Dict[str, Any]
    seeds: Sequence[int] = (0, 1, 2, 3, 4)
    repro_seeds: Sequence[int] = (100, 101, 102, 103, 104)
    direction: str = "greater"                # treatment expected greater | less than baseline
    min_effect: float = 0.0                   # smallest effect (metric units) worth acting on
    alpha: float = 0.05
    min_seeds: int = 5
    secondary: Sequence[str] = ()             # reported, never used for the decision

    def __post_init__(self):
        if self.direction not in ("greater", "less"):
            raise ValueError("direction must be 'greater' or 'less'")
        if set(self.seeds) & set(self.repro_seeds):
            raise ValueError("reproduction seeds must be disjoint from discovery seeds")
        if len(set(self.seeds)) < self.min_seeds:
            raise ValueError(f"need >= {self.min_seeds} distinct seeds")

    def spec(self) -> Dict[str, Any]:
        d = asdict(self)
        d["seeds"], d["repro_seeds"], d["secondary"] = list(self.seeds), list(self.repro_seeds), list(self.secondary)
        return d

    def digest(self) -> str:
        return sha256_json(self.spec())


@dataclass
class Trial:
    hypothesis: str
    arm: str
    seed: int
    status: str = "pending"                   # ok | error | timeout | invalid | skipped_budget
    metrics: Dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""


class BoundedExecutor:
    """Runs trials under hard limits. Threads cannot be killed: a timed-out trial is abandoned and recorded as failed;
    trial functions should also honour their own step budgets."""

    def __init__(self, max_trials: int = 200, wall_budget_s: float = 600.0, trial_timeout_s: float = 120.0):
        self.max_trials, self.wall_budget_s, self.trial_timeout_s = max_trials, wall_budget_s, trial_timeout_s
        self.started = 0
        self.t0: Optional[float] = None

    def run(self, fn: TrialFn, trials: List[Trial], configs: Dict[str, Dict[str, Any]], metric: str) -> List[Trial]:
        if self.t0 is None:
            self.t0 = time.monotonic()
        for tr in trials:
            if self.started >= self.max_trials or time.monotonic() - self.t0 > self.wall_budget_s:
                tr.status, tr.error = "skipped_budget", "trial or wall-clock budget exhausted"
                continue
            self.started += 1
            remaining = self.wall_budget_s - (time.monotonic() - self.t0)
            box: Dict[str, Any] = {}

            def target(cfg=dict(configs[tr.arm]), seed=tr.seed):
                try:
                    box["res"] = fn(cfg, seed)
                except BaseException as e:  # noqa: BLE001 - recorded, never imputed
                    box["err"] = e
            t = time.monotonic()
            th = threading.Thread(target=target, daemon=True)     # a fresh daemon thread: a hung trial cannot block the next
            th.start()
            th.join(max(0.0, min(self.trial_timeout_s, remaining)))
            tr.seconds = round(time.monotonic() - t, 3)
            if th.is_alive():
                tr.status, tr.error = "timeout", f"exceeded {self.trial_timeout_s}s (abandoned)"
            elif "err" in box:
                e = box["err"]
                tr.status, tr.error = "error", f"{type(e).__name__}: {e}"
            else:
                res = box.get("res")
                val = res.get(metric) if isinstance(res, dict) else None
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                    tr.status, tr.error = "invalid", f"missing or non-finite primary metric {metric!r}"
                else:
                    tr.status = "ok"
                tr.metrics = {k: float(v) for k, v in (res or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        return trials


def _values(trials: Sequence[Trial], arm: str, metric: str) -> List[float]:
    return [t.metrics[metric] for t in sorted(trials, key=lambda t: t.seed) if t.arm == arm and t.status == "ok"]


def compare_seeds(base: Sequence[float], cand: Sequence[float], direction: str = "greater", alpha: float = 0.05,
                  boot_seed: int = 0) -> Dict[str, Any]:
    """Seed-level comparison of cand vs base (one value per independent run)."""
    w = stats.welch(base, cand, alternative=direction)
    ci = stats.bootstrap_diff(base, cand, iters=4000, seed=boot_seed, alpha=alpha)
    return {"n_base": len(base), "n_cand": len(cand), "base": stats.mean_std(base), "cand": stats.mean_std(cand),
            "delta": w["delta"], "ci": [ci["lo"], ci["hi"]], "welch_t": w["t"], "welch_df": w["df"], "p": w["p"],
            "hedges_g": stats.hedges_g(base, cand)}


def _effect_ok(delta: float, h: Hypothesis, frac: float = 1.0) -> bool:
    signed = delta if h.direction == "greater" else -delta
    return signed > 0 and signed >= h.min_effect * frac


def _ci_excludes_zero(ci: Sequence[float], direction: str) -> bool:
    return ci[0] > 0 if direction == "greater" else ci[1] < 0


def _trials(h: Hypothesis, seeds: Sequence[int]) -> List[Trial]:
    return [Trial(h.name, arm, s) for s in seeds for arm in ("baseline", "treatment")]


def analyze(hyps: Sequence[Hypothesis], trials: Dict[str, List[Trial]], metric_overrides: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, Any]]:
    """Family-wise analysis. ``metric_overrides`` exists only so tests can prove that switching metrics is refused."""
    out: Dict[str, Dict[str, Any]] = {}
    for h in hyps:
        if metric_overrides and metric_overrides.get(h.name, h.metric) != h.metric:
            raise ValueError(f"{h.name}: metric {metric_overrides[h.name]!r} is not the pre-registered {h.metric!r}")
        b, c = _values(trials[h.name], "baseline", h.metric), _values(trials[h.name], "treatment", h.metric)
        rec: Dict[str, Any] = {"prereg_digest": h.digest(), "metric": h.metric, "direction": h.direction,
                               "baseline_values": b, "treatment_values": c,
                               "failed_trials": [asdict(t) for t in trials[h.name] if t.status != "ok"]}
        if min(len(b), len(c)) < h.min_seeds:
            rec.update(status="inconclusive", reason=f"only {len(b)}/{len(c)} successful seeds (< {h.min_seeds})")
        else:
            rec.update(compare_seeds(b, c, h.direction, h.alpha))
            rec["secondary"] = {m: compare_seeds(_values(trials[h.name], "baseline", m), _values(trials[h.name], "treatment", m), h.direction, h.alpha)
                                for m in h.secondary if _values(trials[h.name], "baseline", m)}
        out[h.name] = rec
    tested = [n for n, r in out.items() if "p" in r]
    for n, adj in zip(tested, stats.holm([out[n]["p"] for n in tested])):
        r, h = out[n], next(x for x in hyps if x.name == n)
        r["p_holm"] = adj
        ok = adj < h.alpha and _effect_ok(r["delta"], h) and _ci_excludes_zero(r["ci"], h.direction)
        r["status"] = "supported" if ok else "not_supported"
        if not ok:
            r["reason"] = ("p_holm >= alpha" if adj >= h.alpha else "effect below pre-registered min_effect" if not _effect_ok(r["delta"], h)
                           else "bootstrap CI includes zero")
    return out


def run_family(hyps: Sequence[Hypothesis], fn: TrialFn, executor: Optional[BoundedExecutor] = None, reproduce: bool = True) -> Dict[str, Any]:
    """Discovery on registered seeds, Holm across the family, then reproduction of every supported hypothesis on new seeds."""
    if len({h.name for h in hyps}) != len(hyps):
        raise ValueError("hypothesis names must be unique")
    ex = executor or BoundedExecutor()
    prereg = {h.name: {"digest": h.digest(), "spec": h.spec()} for h in hyps}     # frozen before any trial runs
    t0 = time.monotonic()
    disc = {h.name: ex.run(fn, _trials(h, h.seeds), {"baseline": h.baseline, "treatment": h.treatment}, h.metric) for h in hyps}
    res = analyze(hyps, disc)
    for h in hyps:
        r = res[h.name]
        if r["status"] != "supported":
            r["final"] = r["status"]
            continue
        if not reproduce:
            r["final"] = "supported_unreplicated"
            continue
        rt = ex.run(fn, _trials(h, h.repro_seeds), {"baseline": h.baseline, "treatment": h.treatment}, h.metric)
        b, c = _values(rt, "baseline", h.metric), _values(rt, "treatment", h.metric)
        if min(len(b), len(c)) < h.min_seeds:
            rep = {"status": "inconclusive", "baseline_values": b, "treatment_values": c}
            r["final"] = "irreproducible"
        else:
            rep = compare_seeds(b, c, h.direction, h.alpha, boot_seed=1)
            rep.update(baseline_values=b, treatment_values=c)
            ok = rep["p"] < h.alpha and _effect_ok(rep["delta"], h, 0.5)
            rep["status"] = "reproduced" if ok else "failed"
            r["final"] = "reproduced" if ok else "irreproducible"
        r["reproduction"] = rep
    return {"preregistration": prereg, "results": res, "trials_started": ex.started, "seconds": round(time.monotonic() - t0, 2),
            "statistics": "seed-level Welch (one-sided, registered direction) + Holm across family; bootstrap CI of seed means"}


def seed_level_gate(base_by_seed: Dict[int, float], cand_by_seed: Dict[int, float], min_effect: float = 0.0, alpha: float = 0.05,
                    min_seeds: int = 5, max_regression: Optional[float] = None) -> Dict[str, Any]:
    """Promotion gate on per-seed scores (NOT pooled items). Seeds must match exactly (same seeds for both arms)."""
    if set(base_by_seed) != set(cand_by_seed):
        return {"pass": False, "reason": "candidate and base were scored on different seeds"}
    seeds = sorted(base_by_seed)
    if len(seeds) < min_seeds:
        return {"pass": False, "reason": f"{len(seeds)} seeds < required {min_seeds}"}
    b, c = [float(base_by_seed[s]) for s in seeds], [float(cand_by_seed[s]) for s in seeds]
    if not all(math.isfinite(x) for x in b + c):
        return {"pass": False, "reason": "non-finite score"}
    r = compare_seeds(b, c, "greater", alpha)
    r["seeds"] = seeds
    if max_regression is not None:          # non-inferiority mode: pass if the CI lower bound is above -max_regression
        r["mode"] = "non_inferiority"
        r["pass"] = r["ci"][0] > -max_regression
        r["reason"] = "" if r["pass"] else f"CI lower bound {r['ci'][0]:.4f} <= -{max_regression}"
    else:
        r["mode"] = "superiority"
        r["pass"] = r["p"] < alpha and r["delta"] >= min_effect and r["ci"][0] > 0
        r["reason"] = "" if r["pass"] else "no significant seed-level improvement >= min_effect"
    return r

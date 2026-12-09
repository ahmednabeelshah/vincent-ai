"""Walk-forward validation auditor.

Input: fold definitions (train / optional validation / test windows, half-open ``[start, end)`` in epoch seconds,
ISO-8601 strings or ``datetime``), the label horizon (how far past its timestamp a sample's label looks), an embargo,
and the record of which fold/split/metric drove each selection decision. Output: findings with severity, the hold-out
reuse count per test window and OOS/IS degradation with bootstrap uncertainty.

Rules (Lopez de Prado 2018, *Advances in Financial Machine Learning*, ch. 7 "purging" and "embargo"; Bailey et al.
2014 on hold-out reuse):

* ``invalid_window``            start >= end.
* ``leakage_overlap``           train / validation / test of one fold intersect.
* ``missing_purge``             a fitting window ends less than ``label_horizon`` before the evaluation window
                                starts: the last training labels are computed from evaluation-period prices.
* ``missing_embargo``           the purge gap is respected but shorter than ``label_horizon + embargo``.
* ``test_precedes_train``       evaluation before fitting (not walk-forward; needs purging on both sides).
* ``non_monotone_folds``        test windows do not advance strictly; training ends move backwards.
* ``oos_overlap_across_folds``  test windows (label-extended) of different folds intersect: OOS samples counted
                                twice inflate the apparent evidence.
* ``oos_used_for_selection``    a selection decision used a test split; ``holdout_reuse`` counts the decisions
                                touching each test window (> 1 means the hold-out is no longer out of sample).
* ``too_few_folds``             fewer than ``min_folds`` folds.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .stats import DualMismatch

SPLITS = ("train", "validation", "test")
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def to_seconds(t: Any) -> float:
    if isinstance(t, bool):
        raise TypeError("bool timestamp")
    if isinstance(t, (int, float)):
        return float(t)
    if isinstance(t, datetime):
        return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(t, str):
        return to_seconds(datetime.fromisoformat(t.replace("Z", "+00:00")))
    raise TypeError(f"unsupported timestamp {t!r}")


def to_duration(d: Any) -> float:
    if isinstance(d, timedelta):
        return d.total_seconds()
    return float(d or 0)


@dataclass
class Fold:
    name: str
    train: Tuple[Any, Any]
    test: Tuple[Any, Any]
    validation: Optional[Tuple[Any, Any]] = None
    is_metric: Optional[float] = None
    oos_metric: Optional[float] = None

    def window(self, split: str) -> Optional[Tuple[float, float]]:
        w = getattr(self, split)
        return None if w is None else (to_seconds(w[0]), to_seconds(w[1]))


def _overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _overlap_sweep(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Independent: sweep the four endpoints, accumulating length where both intervals are open."""
    ev = sorted([(a[0], 1), (a[1], -1), (b[0], 1), (b[1], -1)], key=lambda e: (e[0], e[1]))
    depth, last, total = 0, None, 0.0
    for t, d in ev:
        if depth == 2 and last is not None:
            total += t - last
        depth += d
        last = t
    return total


def overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    x, y = _overlap(a, b), _overlap_sweep(a, b)
    if abs(x - y) > 1e-9 * max(1.0, abs(x)):
        raise DualMismatch(f"overlap {x} != {y}")
    return x


def _f(check: str, severity: str, detail: str, **kw) -> Dict[str, Any]:
    return {"check": check, "severity": severity, "detail": detail, **kw}


def _paired_bootstrap(is_v: Sequence[float], oos_v: Sequence[float], B: int, seed: int) -> Tuple[List[float], List[float]]:
    k = len(is_v)
    rng = random.Random(seed)
    diffs, ratios = [], []
    draws = []
    for _ in range(B):
        idx = [rng.randrange(k) for _ in range(k)]
        draws.append(idx)
        mi = math.fsum(is_v[i] for i in idx) / k
        mo = math.fsum(oos_v[i] for i in idx) / k
        diffs.append(mo - mi)
        ratios.append(mo / mi if mi > 0 else math.nan)
    # independent vectorised recomputation from the same draws
    D = np.asarray(draws)
    a, b = np.asarray(is_v)[D].mean(axis=1), np.asarray(oos_v)[D].mean(axis=1)
    if not np.allclose(b - a, diffs, rtol=1e-10, atol=1e-12):
        raise DualMismatch("paired bootstrap differences")
    return diffs, ratios


def _pct(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(math.floor(q * len(s)))))]


def degradation(folds: Sequence[Fold], B: int = 2000, seed: int = 0, alpha: float = 0.05) -> Optional[Dict[str, Any]]:
    """OOS vs IS: mean difference with paired SE and fold-bootstrap percentile CIs for the difference and for the
    ratio mean(OOS)/mean(IS) (ratio only when mean IS > 0; bootstrap draws with non-positive IS mean are excluded and
    counted)."""
    pairs = [(float(f.is_metric), float(f.oos_metric)) for f in folds if f.is_metric is not None and f.oos_metric is not None]
    if not pairs:
        return None
    is_v, oos_v = [p[0] for p in pairs], [p[1] for p in pairs]
    k = len(pairs)
    mi, mo = statistics.fmean(is_v), statistics.fmean(oos_v)
    d = [o - i for i, o in pairs]
    se = statistics.stdev(d) / math.sqrt(k) if k > 1 else None
    out: Dict[str, Any] = {"folds_with_metrics": k, "mean_is": mi, "mean_oos": mo, "mean_diff": mo - mi,
                           "se_diff": se, "ratio": mo / mi if mi > 0 else None,
                           "per_fold_ratio": [o / i if i > 0 else None for i, o in pairs],
                           "oos_positive_folds": sum(o > 0 for o in oos_v)}
    if k >= 2:
        diffs, ratios = _paired_bootstrap(is_v, oos_v, B, seed)
        ok = [r for r in ratios if not math.isnan(r)]
        out["diff_ci"] = [_pct(diffs, alpha / 2), _pct(diffs, 1 - alpha / 2)]
        out["ratio_ci"] = [_pct(ok, alpha / 2), _pct(ok, 1 - alpha / 2)] if ok else None
        out["ratio_draws_undefined"] = len(ratios) - len(ok)
        out["bootstrap"] = {"B": B, "seed": seed, "level": 1 - alpha}
    if mi <= 0:
        out["verdict"] = "IS_NOT_POSITIVE"
    elif mo <= 0:
        out["verdict"] = "OOS_NOT_POSITIVE"
    else:
        out["verdict"] = "DEGRADED" if mo / mi < 0.5 else "HOLDS"
    out["dual_verified"] = True
    return out


def audit_walkforward(folds: Sequence[Fold], *, label_horizon: Any = 0, embargo: Any = 0,
                      selection: Sequence[Dict[str, Any]] = (), min_folds: int = 5, B: int = 2000,
                      seed: int = 0) -> Dict[str, Any]:
    h, emb = to_duration(label_horizon), to_duration(embargo)
    findings: List[Dict[str, Any]] = []
    by_name = {f.name: f for f in folds}
    if len(by_name) != len(folds):
        findings.append(_f("duplicate_fold_names", "medium", "fold names are not unique"))
    for f in folds:
        wins = {s: f.window(s) for s in SPLITS}
        for s, w in wins.items():
            if w is not None and not w[0] < w[1]:
                findings.append(_f("invalid_window", "high", f"{f.name}.{s}: start {w[0]} >= end {w[1]}", fold=f.name))
        if any(w is not None and not w[0] < w[1] for w in wins.values()):
            continue
        present = [s for s in SPLITS if wins[s] is not None]
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                ov = overlap(wins[a], wins[b])
                if ov > 0:
                    findings.append(_f("leakage_overlap", "high", f"{f.name}: {a} and {b} share {ov:g} s", fold=f.name,
                                       splits=[a, b], overlap=ov))
        fit_eval = [("train", "test")] + ([("train", "validation"), ("validation", "test")] if wins["validation"] else [])
        for fit, ev in fit_eval:
            fw, ew = wins[fit], wins[ev]
            if overlap(fw, ew) > 0:
                continue
            if fw[1] <= ew[0]:
                gap = ew[0] - fw[1]
            else:
                gap = fw[0] - ew[1]
                findings.append(_f("test_precedes_train", "medium", f"{f.name}: {ev} lies before {fit}; not walk-forward",
                                   fold=f.name, splits=[fit, ev]))
            if gap < h:
                findings.append(_f("missing_purge", "high",
                                   f"{f.name}: gap {fit}->{ev} = {gap:g} s < label horizon {h:g} s: labels of the last "
                                   f"{fit} samples use {ev}-period prices", fold=f.name, gap=gap, required=h + emb))
            elif gap < h + emb:
                findings.append(_f("missing_embargo", "medium",
                                   f"{f.name}: gap {fit}->{ev} = {gap:g} s < horizon + embargo {h + emb:g} s",
                                   fold=f.name, gap=gap, required=h + emb))
    valid = [f for f in folds if all((w := f.window(s)) is None or w[0] < w[1] for s in SPLITS)]
    for prev, cur in zip(valid, valid[1:]):
        if not cur.window("test")[0] > prev.window("test")[0]:
            findings.append(_f("non_monotone_folds", "medium", f"test window of {cur.name} does not start after {prev.name}'s",
                               folds=[prev.name, cur.name]))
        if cur.window("train")[1] < prev.window("train")[1]:
            findings.append(_f("non_monotone_folds", "medium", f"training of {cur.name} ends before {prev.name}'s",
                               folds=[prev.name, cur.name]))
    for i, a in enumerate(valid):
        for b in valid[i + 1:]:
            wa, wb = a.window("test"), b.window("test")
            ov = overlap((wa[0], wa[1] + h), (wb[0], wb[1] + h))
            if ov > 0:
                findings.append(_f("oos_overlap_across_folds", "medium",
                                   f"test windows of {a.name} and {b.name} (label-extended by {h:g} s) share {ov:g} s",
                                   folds=[a.name, b.name], overlap=ov))
    reuse: Dict[str, int] = {f.name: 0 for f in folds}
    for sel in selection:
        split, fold = sel.get("split"), sel.get("fold")
        if fold not in by_name:
            findings.append(_f("unknown_selection_fold", "medium", f"selection refers to unknown fold {fold!r}"))
            continue
        if split == "test":
            findings.append(_f("oos_used_for_selection", "high",
                               f"selection '{sel.get('decision', '?')}' used {fold}.test ({sel.get('metric', '?')})",
                               fold=fold))
            if by_name[fold] not in valid:
                continue
            sw = by_name[fold].window("test")
            for g in valid:
                if overlap(sw, g.window("test")) > 0:
                    reuse[g.name] += 1
    for name, c in reuse.items():
        if c > 1:
            findings.append(_f("holdout_reuse", "high", f"test window of {name} informed {c} selection decisions",
                               fold=name, count=c))
    if len(folds) < min_folds:
        findings.append(_f("too_few_folds", "medium", f"{len(folds)} folds < minimum {min_folds}", folds=len(folds)))
    deg = degradation(folds, B=B, seed=seed)
    if deg and deg["verdict"] in ("IS_NOT_POSITIVE", "OOS_NOT_POSITIVE", "DEGRADED"):
        findings.append(_f("oos_degradation", "medium", f"OOS/IS verdict {deg['verdict']}", verdict=deg["verdict"]))
    findings.sort(key=lambda x: (SEVERITY_ORDER[x["severity"]], x["check"]))
    sev = {x["severity"] for x in findings}
    return {"folds": len(folds), "label_horizon_s": h, "embargo_s": emb, "min_folds": min_folds,
            "verdict": "FAIL" if "high" in sev else "WARN" if "medium" in sev else "PASS",
            "findings": findings, "holdout_reuse": reuse, "degradation": deg, "dual_verified": True}

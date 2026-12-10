"""Multi-teacher disagreement analysis, confidence calibration and capability routing.

* :func:`disagreement_report` -- per-teacher majority answers, pairwise agreement matrix, per-item consensus and
  contested items (no strict majority among teachers, or a tie).
* Confidence features per record: mean token log-probability of the sampled response and self-consistency (the
  share of the same teacher's samples on that item that reached the same final answer).
* :class:`ReliabilityCalibrator` -- reliability-bin calibration of a confidence feature against verifier outcomes
  measured on a validation split; reports ECE before / after. Calibrated p(correct) is the training weight.
* :class:`CapabilityRouter` -- routes each task family to the teacher with the highest verified accuracy on that
  family's validation items (ranked by the Wilson lower bound, so a teacher with few samples does not win by luck).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .provenance import TeacherRecord
from .verify import _norm, as_verdict, extract_final_answer


def _teacher(r: TeacherRecord) -> str:
    return r.provenance.teacher_id


@dataclass
class Graded:
    record: TeacherRecord
    answer: Optional[str]
    correct: bool


def grade(records: Iterable[TeacherRecord], items: Dict[str, Any], verifier: Callable) -> List[Graded]:
    out = []
    for r in records:
        it = items.get(r.item_id)
        if it is None or it.prompt != r.prompt:
            continue
        ans, _ = extract_final_answer(r.response)
        out.append(Graded(r, _norm(ans) if ans is not None else None, as_verdict(verifier(it, r.response)).correct))
    return out


def self_consistency(graded: Sequence[Graded]) -> Dict[int, float]:
    """id(record) -> share of that teacher's samples on the item with the same (non-null) final answer."""
    groups: Dict[Tuple[str, str], List[Graded]] = defaultdict(list)
    for g in graded:
        groups[(_teacher(g.record), g.record.item_id)].append(g)
    out = {}
    for gs in groups.values():
        c = Counter(g.answer for g in gs if g.answer is not None)
        for g in gs:
            out[id(g.record)] = c[g.answer] / len(gs) if g.answer is not None else 0.0
    return out


def disagreement_report(graded: Sequence[Graded], contested_below: float = 0.5 + 1e-9, min_answering: int = 2) -> Dict[str, Any]:
    """Contested = at least ``min_answering`` teachers gave a parseable answer and there is no strict majority
    among them (support <= 1/2, or a tie). Items with fewer answering teachers are marked ``insufficient``."""
    teachers = sorted({_teacher(g.record) for g in graded})
    maj: Dict[str, Dict[str, Optional[str]]] = defaultdict(dict)        # item -> teacher -> majority answer
    maj_ok: Dict[str, Dict[str, bool]] = defaultdict(dict)
    by = defaultdict(list)
    for g in graded:
        by[(g.record.item_id, _teacher(g.record))].append(g)
    for (iid, t), gs in by.items():
        c = Counter(g.answer for g in gs if g.answer is not None)
        if c:
            top = max(c.items(), key=lambda kv: (kv[1], kv[0]))[0]
            maj[iid][t] = top
            maj_ok[iid][t] = any(g.correct for g in gs if g.answer == top)
        else:
            maj[iid][t] = None
            maj_ok[iid][t] = False
    matrix = {a: {b: None for b in teachers} for a in teachers}
    counts = {a: {b: 0 for b in teachers} for a in teachers}
    for a in teachers:
        for b in teachers:
            both = [i for i in maj if maj[i].get(a) is not None and maj[i].get(b) is not None]
            counts[a][b] = len(both)
            matrix[a][b] = sum(maj[i][a] == maj[i][b] for i in both) / len(both) if both else None
    items = {}
    for iid in sorted(maj):
        answers = [a for a in maj[iid].values() if a is not None]
        c = Counter(answers)
        n_ans = len(answers)                                    # teachers that produced a parseable answer
        if c:
            ranked = c.most_common()
            top, k = ranked[0]
            tie = len(ranked) > 1 and ranked[1][1] == k
        else:
            top, k, tie = None, 0, False
        support = k / n_ans if n_ans else 0.0
        insufficient = n_ans < min_answering
        cons_ok = any(maj_ok[iid][t] for t in maj[iid] if maj[iid][t] == top) if top is not None else False
        items[iid] = {"consensus": None if tie else top, "support": support, "n_answering": n_ans,
                      "n_teachers": len(maj[iid]), "tie": tie, "insufficient": insufficient,
                      "contested": (not insufficient) and (tie or support < contested_below),
                      "consensus_correct": cons_ok and not tie, "any_teacher_correct": any(maj_ok[iid].values()),
                      "teacher_answers": dict(sorted(maj[iid].items()))}
    con = [v for v in items.values() if v["contested"]]
    unc = [v for v in items.values() if not v["contested"] and not v["insufficient"]]
    acc = lambda vs: sum(v["consensus_correct"] for v in vs) / len(vs) if vs else None
    teacher_acc = {t: _rate([maj_ok[i][t] for i in maj if t in maj_ok[i]]) for t in teachers}
    return {"teachers": teachers, "agreement_matrix": matrix, "agreement_counts": counts, "items": items,
            "n_items": len(items), "n_contested": len(con),
            "n_insufficient": sum(v["insufficient"] for v in items.values()), "contested_items": sorted(k for k, v in items.items() if v["contested"]),
            "consensus_accuracy_contested": acc(con), "consensus_accuracy_uncontested": acc(unc),
            "teacher_majority_accuracy": teacher_acc}


def _rate(xs: Sequence[bool]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------ calibration
def confidence(g: Graded, sc: Dict[int, float], feature: str) -> float:
    if feature == "self_consistency":
        return sc.get(id(g.record), 0.0)
    if feature == "seq_prob":                                   # geometric-mean token probability
        lp = g.record.mean_logprob
        return math.exp(lp) if lp > -1e9 else 0.0
    if feature == "combined":
        return 0.5 * sc.get(id(g.record), 0.0) + 0.5 * confidence(g, sc, "seq_prob")
    raise ValueError(feature)


def ece(conf: Sequence[float], outcomes: Sequence[bool], n_bins: int = 10) -> float:
    if not conf:
        return 0.0
    bins = defaultdict(list)
    for c, o in zip(conf, outcomes):
        bins[min(n_bins - 1, int(max(0.0, min(1.0, c)) * n_bins))].append((c, o))
    return sum(len(v) / len(conf) * abs(sum(c for c, _ in v) / len(v) - sum(o for _, o in v) / len(v)) for v in bins.values())


@dataclass
class ReliabilityCalibrator:
    """Equal-width reliability bins on [0, 1]; each bin maps to its (Beta(1,1)-smoothed) empirical accuracy."""
    n_bins: int = 5
    feature: str = "combined"
    table: List[Tuple[int, int]] = field(default_factory=list)          # (correct, n) per bin
    report: Dict[str, Any] = field(default_factory=dict)

    def _bin(self, c: float) -> int:
        return min(self.n_bins - 1, int(max(0.0, min(1.0, c)) * self.n_bins))

    def fit(self, conf: Sequence[float], outcomes: Sequence[bool]) -> "ReliabilityCalibrator":
        self.table = [(0, 0)] * self.n_bins
        for c, o in zip(conf, outcomes):
            b = self._bin(c)
            k, n = self.table[b]
            self.table[b] = (k + int(o), n + 1)
        cal = [self.predict(c) for c in conf]
        self.report = {"n": len(conf), "base_rate": _rate(list(outcomes)), "ece_raw": ece(conf, outcomes),
                       "ece_calibrated_in_sample": ece(cal, outcomes),
                       "bins": [{"lo": b / self.n_bins, "hi": (b + 1) / self.n_bins, "n": n, "accuracy": (k / n if n else None)}
                                for b, (k, n) in enumerate(self.table)]}
        return self

    def predict(self, c: float) -> float:
        k, n = self.table[self._bin(c)]
        return (k + 1) / (n + 2)


def fit_calibrators(graded: Sequence[Graded], feature: str = "combined", n_bins: int = 5) -> Dict[str, ReliabilityCalibrator]:
    sc = self_consistency(graded)
    by_t = defaultdict(list)
    for g in graded:
        by_t[_teacher(g.record)].append(g)
    return {t: ReliabilityCalibrator(n_bins, feature).fit([confidence(g, sc, feature) for g in gs], [g.correct for g in gs])
            for t, gs in sorted(by_t.items())}


def calibrated_weights(graded: Sequence[Graded], calibrators: Dict[str, ReliabilityCalibrator]) -> Dict[int, float]:
    """id(record) -> calibrated p(correct) from its teacher's calibrator (0.5 if the teacher has none)."""
    sc = self_consistency(graded)
    out = {}
    for g in graded:
        cal = calibrators.get(_teacher(g.record))
        out[id(g.record)] = cal.predict(confidence(g, sc, cal.feature)) if cal else 0.5
    return out


def evaluate_calibration(graded: Sequence[Graded], calibrators: Dict[str, ReliabilityCalibrator]) -> Dict[str, Any]:
    """Held-out ECE of the raw confidence vs the calibrated probability."""
    sc = self_consistency(graded)
    raw, cal, out = [], [], []
    for g in graded:
        c = calibrators.get(_teacher(g.record))
        if c is None:
            continue
        x = confidence(g, sc, c.feature)
        raw.append(x)
        cal.append(c.predict(x))
        out.append(g.correct)
    return {"n": len(out), "ece_raw": ece(raw, out), "ece_calibrated": ece(cal, out)}


# ------------------------------------------------------------------ capability routing
def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


class CapabilityRouter:
    """Family -> teacher, chosen from measured validation accuracy (never from a declared specialty)."""

    def __init__(self):
        self.table: Dict[str, Dict[str, Dict[str, float]]] = {}
        self.best: Dict[str, str] = {}
        self.overall_best: Optional[str] = None

    def fit(self, graded: Sequence[Graded]) -> "CapabilityRouter":
        cnt: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        tot: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for g in graded:
            if g.record.item_id and g.record.provenance is not None:
                c = cnt[g.record.family][_teacher(g.record)]
                c[0] += int(g.correct)
                c[1] += 1
                tot[_teacher(g.record)][0] += int(g.correct)
                tot[_teacher(g.record)][1] += 1
        key = lambda kn: (wilson_lower(*kn[1]), kn[1][0] / max(1, kn[1][1]))
        for fam, per in sorted(cnt.items()):
            self.table[fam] = {t: {"correct": k, "n": n, "accuracy": k / n if n else 0.0, "wilson_lower": wilson_lower(k, n)}
                               for t, (k, n) in sorted(per.items())}
            self.best[fam] = max(sorted(per.items()), key=key)[0]
        if tot:
            self.overall_best = max(sorted(tot.items()), key=key)[0]
        return self

    def route(self, family: str) -> Optional[str]:
        return self.best.get(family, self.overall_best)

    def report(self) -> Dict[str, Any]:
        return {"best": dict(self.best), "overall_best": self.overall_best, "table": self.table}

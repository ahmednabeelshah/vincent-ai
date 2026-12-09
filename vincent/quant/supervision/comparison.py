"""Continuous comparison of historical, shadow and paper (later: live) performance of one strategy family.

Every figure carries its uncertainty: Newey-West (HAC) standard errors, autocorrelation- and cluster-based effective
sample sizes, and a circular block-bootstrap interval. Differences between stages are tested, and each difference is
explained only by drivers for which evidence is supplied (cost per trade, out-of-plan fills, publication delay,
funding omission, non-overlapping windows, sample size). Absent evidence is reported as absent; nothing is inferred.

The statistics are reused from ``vincent.quant.research_integrity.stats`` (dual-verified implementations); this module
only organises them. It makes no profitability claim unless the lower confidence bound of a paper/live track is above
zero with at least ``MIN_NEFF`` effective observations, and even then it says "supported", never "profitable".
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Sequence, Tuple

STAGES = ("historical", "shadow", "paper", "live")
MIN_NEFF = 30
Z = NormalDist().inv_cdf


@dataclass
class Track:
    name: str
    stage: str
    values: Optional[Sequence[float]] = None        # per-trade net returns, fraction of notional, time-ordered
    clusters: Optional[Sequence[Any]] = None        # e.g. decision bar: trades sharing a bar are not independent
    summary: Optional[Dict[str, float]] = None      # when only aggregates exist: n, mean, optional sd / pf
    window: Optional[Tuple[int, int]] = None        # [start, end] epoch seconds
    cost_round_trip: Optional[float] = None
    funding_included: Optional[bool] = None
    source: str = ""
    notes: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"stage {self.stage!r} not in {STAGES}")
        if self.values is None and self.summary is None:
            raise ValueError("a track needs values or a summary")
        if self.values is not None:
            if any(not math.isfinite(float(v)) for v in self.values):
                raise ValueError(f"{self.name}: non-finite return")
            if self.clusters is not None and len(self.clusters) != len(self.values):
                raise ValueError(f"{self.name}: clusters and values differ in length")


def _stats():
    from vincent.quant.research_integrity import stats
    return stats


def summarize(t: Track, alpha: float = 0.05, B: int = 2000, seed: int = 0) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": t.name, "stage": t.stage, "source": t.source, "window": t.window,
                           "cost_round_trip": t.cost_round_trip, "funding_included": t.funding_included,
                           "notes": list(t.notes)}
    if t.values is None:
        s = dict(t.summary or {})
        out.update(basis="aggregate_only", n=s.get("n"), mean=s.get("mean"), sd=s.get("sd"),
                   profit_factor=s.get("pf"), se_hac=None, n_eff=None, ci=None,
                   uncertainty="not estimable: only aggregates were published (no per-trade series)")
        if s.get("sd") is not None and s.get("n"):
            se = s["sd"] / math.sqrt(s["n"])
            out.update(se_iid=se, ci=[s["mean"] - Z(1 - alpha / 2) * se, s["mean"] + Z(1 - alpha / 2) * se],
                       uncertainty="iid normal interval from published sd: serial dependence unknown, likely too narrow")
        return out
    st = _stats()
    x = [float(v) for v in t.values]
    n = len(x)
    out.update(basis="per_trade", n=n, mean=sum(x) / n)
    if n < 3:
        out.update(se_hac=None, n_eff=n, ci=None, uncertainty="fewer than 3 observations")
        return out
    if max(x) == min(x):
        out.update(sd=0.0, se_hac=None, n_eff=None, ci=None,
                   uncertainty="zero variance: every trade has the same return; degenerate or fabricated record, not testable")
        out["notes"].append("ZERO_VARIANCE")
        return out
    nw = st.newey_west_se(x)
    ne = st.neff_autocorr(x)
    neffs = {"autocorr_geyer": ne["n_eff"]}
    se = nw["se_hac"]
    k = len(set(t.clusters)) if t.clusters is not None else None
    if k == 1:
        out.update(se_hac=None, n_eff=1.0, ci=None, uncertainty="all trades share one cluster: one independent observation")
        return out
    if t.clusters is not None and k < n:
        nc = st.neff_clusters(list(t.clusters), x)
        neffs["clusters"] = nc["n_eff_design"]
        # inflate the HAC se by the design effect when clustering removes more information than serial correlation
        if nc["n_eff_design"] < n:
            se = max(se, nw["se_iid_pop"] * math.sqrt(n / nc["n_eff_design"]))
    n_eff = min(neffs.values())
    boot = st.block_bootstrap_ci(x, B=B, seed=seed, alpha=alpha)
    z = Z(1 - alpha / 2)
    ci = [out["mean"] - z * se, out["mean"] + z * se]
    out.update(sd=math.sqrt(sum((v - out["mean"]) ** 2 for v in x) / (n - 1)), se_hac=se, lags=nw["lags"],
               t=out["mean"] / se if se else None, n_eff=n_eff, n_eff_by=neffs, ci=ci, ci_bootstrap=boot["ci"],
               bootstrap_block=boot["block"], win_rate=sum(1 for v in x if v > 0) / n,
               uncertainty=f"{int((1 - alpha) * 100)}% HAC interval (cluster-inflated when clusters given)")
    pos, neg = sum(v for v in x if v > 0), -sum(v for v in x if v < 0)
    out["profit_factor"] = pos / neg if neg else None
    return out


def verdict(s: Dict[str, Any]) -> str:
    if s.get("ci") is None:
        return "UNTESTABLE"
    if (s.get("n_eff") or 0) < MIN_NEFF:
        return "INSUFFICIENT_SAMPLE"
    lo, hi = s["ci"]
    if lo > 0:
        return "POSITIVE_EDGE_SUPPORTED"
    if hi < 0:
        return "NEGATIVE_EDGE"
    return "NO_EDGE_DETECTABLE"


def compare(a: Dict[str, Any], b: Dict[str, Any], alpha: float = 0.05) -> Dict[str, Any]:
    """b minus a for two independently sampled tracks."""
    res = {"from": a["name"], "to": b["name"], "diff_mean": None, "ci": None, "z": None, "status": "UNTESTABLE"}
    if a.get("mean") is None or b.get("mean") is None:
        return res
    res["diff_mean"] = b["mean"] - a["mean"]
    if a.get("se_hac") is None or b.get("se_hac") is None:
        res["status"] = "UNTESTABLE"
        res["reason"] = "at least one track has no standard error (aggregate-only or n<3)"
        return res
    se = math.sqrt(a["se_hac"] ** 2 + b["se_hac"] ** 2)
    z = Z(1 - alpha / 2)
    res.update(se=se, z=res["diff_mean"] / se if se else None,
               ci=[res["diff_mean"] - z * se, res["diff_mean"] + z * se])
    res["status"] = "DIFFERENT" if (res["ci"][0] > 0 or res["ci"][1] < 0) else "NOT_DISTINGUISHABLE"
    return res


def paired(name: str, a: Sequence[float], b: Sequence[float], clusters: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Per-decision differences b - a (e.g. paper minus shadow for the same decision). Stronger than ``compare``."""
    if len(a) != len(b):
        raise ValueError("paired series differ in length")
    d = [float(y) - float(x) for x, y in zip(a, b)]
    s = summarize(Track(name, "paper", values=d, clusters=clusters))
    s["status"] = ("UNTESTABLE" if s.get("ci") is None else
                   "DIFFERENT" if (s["ci"][0] > 0 or s["ci"][1] < 0) else "NOT_DISTINGUISHABLE")
    return s


def explain(diff: Dict[str, Any], evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Attribute a stage gap only to drivers with supplied evidence. Each entry states magnitude and its basis."""
    out: List[Dict[str, Any]] = []
    gap = diff.get("diff_mean")
    if diff.get("status") == "NOT_DISTINGUISHABLE":
        out.append({"driver": "sampling_noise", "evidence": f"difference CI {diff['ci']} includes 0",
                    "conclusion": "the stages are not statistically different at this sample size"})
    c = evidence.get("cost_round_trip")
    if c and c.get("from") is not None and c.get("to") is not None and c["from"] != c["to"]:
        out.append({"driver": "cost_model_difference", "magnitude": -(c["to"] - c["from"]), "unit": "fraction/trade",
                    "evidence": f"round-trip cost {c['from']:.5f} -> {c['to']:.5f}",
                    "share_of_gap": (-(c["to"] - c["from"]) / gap) if gap else None})
    o = evidence.get("out_of_plan")
    if o:
        contrib = o["share"] * (o["mean_outside"] - o["mean_inside"])
        out.append({"driver": "out_of_plan_fills", "magnitude": contrib, "unit": o.get("unit", "R"),
                    "evidence": (f"{o['share']:.1%} of fills outside plan; mean {o['mean_outside']:+.4f} vs "
                                 f"{o['mean_inside']:+.4f} inside")})
    p = evidence.get("publication_delay_s")
    if p is not None:
        out.append({"driver": "publication_delay", "magnitude": p, "unit": "s",
                    "evidence": f"median plan creation {p:.0f} s after the decision; shadow prices at the decision bar"})
    f = evidence.get("funding")
    if f and f.get("from") != f.get("to"):
        out.append({"driver": "funding_treatment", "evidence": f"funding included: {f['from']} -> {f['to']}"})
    w = evidence.get("windows")
    if w and w.get("from") and w.get("to"):
        lo, hi = max(w["from"][0], w["to"][0]), min(w["from"][1], w["to"][1])
        overlap = max(0, hi - lo) / max(1, min(w["from"][1] - w["from"][0], w["to"][1] - w["to"][0]))
        if overlap < 0.5:
            out.append({"driver": "different_market_windows", "magnitude": overlap, "unit": "overlap fraction",
                        "evidence": "tracks cover mostly different periods; regime differences cannot be excluded"})
    if not out:
        out.append({"driver": "unexplained", "evidence": "no driver evidence supplied"})
    return out


def run(tracks: List[Track], pairs: Optional[List[Dict[str, Any]]] = None,
        evidence: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None, as_of: Optional[str] = None) -> Dict[str, Any]:
    sums = {t.name: summarize(t) for t in tracks}
    for s in sums.values():
        s["verdict"] = verdict(s)
    order = sorted(tracks, key=lambda t: STAGES.index(t.stage))
    comps = []
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if a.stage == b.stage:
                continue
            c = compare(sums[a.name], sums[b.name])
            c["explanations"] = explain(c, (evidence or {}).get((a.name, b.name), {}))
            comps.append(c)
    claims = [s["name"] for s in sums.values() if s["stage"] in ("paper", "live") and s["verdict"] == "POSITIVE_EDGE_SUPPORTED"]
    return {"as_of": as_of, "tracks": sums, "comparisons": comps, "paired": pairs or [],
            "profitability_supported_by": claims,
            "claim_policy": ("A positive edge is reported as supported only when a paper/live track's HAC lower bound is "
                             f"> 0 with n_eff >= {MIN_NEFF}. Historical and shadow tracks never support a claim alone.")}


def drift(t: Track, split: float = 0.5) -> Dict[str, Any]:
    """Early vs late half of one track: detects deterioration over time with the same uncertainty machinery."""
    if t.values is None or len(t.values) < 12:
        return {"name": t.name, "status": "UNTESTABLE", "reason": "needs a per-trade series of >= 12"}
    k = int(len(t.values) * split)
    cl = t.clusters
    a = Track(t.name + ":early", t.stage, values=t.values[:k], clusters=cl[:k] if cl else None)
    b = Track(t.name + ":late", t.stage, values=t.values[k:], clusters=cl[k:] if cl else None)
    c = compare(summarize(a), summarize(b))
    c["deteriorating"] = c["status"] == "DIFFERENT" and c["diff_mean"] < 0
    return c


def history_line(report: Dict[str, Any]) -> str:
    """Continuous mode: one JSON line per run so trends across runs stay auditable. The supervision package never
    writes files; the caller appends this line (e.g. ``scripts/compare_tracks_real.py --history PATH``)."""
    row = {"as_of": report.get("as_of"),
           "tracks": {k: {f: v.get(f) for f in ("n", "mean", "se_hac", "n_eff", "ci", "verdict")}
                      for k, v in report["tracks"].items()}}
    return json.dumps(row, sort_keys=True) + "\n"

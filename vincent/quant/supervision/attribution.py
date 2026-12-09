"""Performance attribution of closed paper trades.

Only trades whose stored result was reproduced by the execution audit (``execution.audit_position``: no
lifecycle error, recomputed R / net % within the 1e-8 storage band) are attributed. Their stored 8-place values
(Rupaiyya's official figures, now independently reproduced) are used, so every statistic is a terminating decimal.
Everything else is listed as excluded, with the reason.

Conventions (stated in the report):
* a trade's R is the simulator's realized R (net of costs; 1R = |plan entry − plan SL| / plan entry);
  ``cost_r`` is the cost leg alone in R, so gross R = R + cost R;
* the equity path is one unit of notional per trade, trades ordered by close time, not compounded:
  equity = 100 + cumulative net %; drawdown is peak-relative in % (``RiskMaxDrawdown``) and absolute in R;
* Sharpe / Sortino are per trade (no annualisation; trades overlap in time); VaR / ES are historical over
  per-trade net % at 95 % (``RiskVaR`` / ``RiskES``). Each comes from the task-family Variant's exact solver and
  its independent second solver.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction
from typing import Any, Dict, List

from ..tasks.core import dec_sqrt
from ..tasks.risk import RiskES, RiskMaxDrawdown, RiskProfitFactor, RiskSharpe, RiskSortino, RiskVaR, RiskWinRate
from .verify import Figure, dual, from_variant, undefined

MIN_SAMPLE = 30
DIMENSIONS = ("symbol", "side", "source_mode", "close_reason", "tp1_hit")


def eligible(execution: Dict[str, Any], snap) -> Dict[str, Any]:
    trades, excluded = [], []
    for r in execution["positions"]:
        if r["state"] != "closed":
            continue
        key = (r["signal_id"], r["user"])
        errs = [i.code for i in r["issues"] if i.severity == "error"]
        if errs or "recorded" not in r:
            excluded.append({"ref": "/".join(key), "reason": ",".join(errs) or "no verifiable outcome"})
            continue
        o = snap.outcomes[key]
        trades.append({"ref": "/".join(key), "symbol": r["symbol"], "side": r["side"], "source_mode": r["source_mode"] or "unknown",
                       "close_reason": o.reason, "tp1_hit": "tp1" in snap.events.get(key, {}), "closed_ms": o.closed_ms,
                       "r": o.realized_r, "pct": o.net_return_pct, "cost_r": r["cost_r"]})
    trades.sort(key=lambda t: (t["closed_ms"], t["ref"]))
    return {"trades": trades, "excluded": excluded}


def _group_figures(prefix: str, ts: List[Dict[str, Any]]) -> List[Figure]:
    rs = [t["r"] for t in ts]
    n = len(rs)
    out = [dual(f"{prefix}.trades", lambda: n, lambda: float(len(ts)), "", 0, "count | float count"),
           dual(f"{prefix}.total_r", lambda: sum(rs, Fraction(0)), lambda: math.fsum(map(float, rs)), "R", 4, "Σ exact | fsum"),
           dual(f"{prefix}.expectancy_r", lambda: sum(rs, Fraction(0)) / n, lambda: statistics.fmean(map(float, rs)), "R", 4,
                "exact mean | statistics.fmean"),
           dual(f"{prefix}.cost_r", lambda: sum((t["cost_r"] for t in ts), Fraction(0)),
                lambda: math.fsum(float(t["cost_r"]) for t in ts), "R", 4, "Σ exact | fsum"),
           from_variant(f"{prefix}.win_rate_pct", RiskWinRate, {"pnl": rs, "frac": False}, "%")]
    if any(x > 0 for x in rs) and any(x < 0 for x in rs):
        out.append(from_variant(f"{prefix}.profit_factor", RiskProfitFactor, {"pnl": rs}))
    else:
        out.append(undefined(f"{prefix}.profit_factor", "", "needs at least one win and one loss"))
    return out


def _drawdown_r(cum: List[Fraction]) -> Figure:
    def primary():
        peak, best = Fraction(0), Fraction(0)
        for c in cum:
            peak = max(peak, c)
            best = max(best, peak - c)
        return best

    def brute():
        path = [Fraction(0)] + cum
        return float(max((path[i] - path[j] for i in range(len(path)) for j in range(i, len(path))), default=0))

    return dual("portfolio.max_drawdown_r", primary, brute, "R", 4, "running peak | O(n²) pairs")


def _t_stat(rs: List[Fraction]) -> Figure:
    n = len(rs)
    if n < 2 or len(set(rs)) < 2:
        return undefined("portfolio.mean_r_t_stat", "", "needs at least two distinct trade results")
    m = sum(rs) / n
    var = sum((x - m) ** 2 for x in rs) / (n - 1)
    return dual("portfolio.mean_r_t_stat", lambda: m / dec_sqrt(var / n),
                lambda: statistics.fmean(map(float, rs)) / (statistics.stdev(map(float, rs)) / math.sqrt(n)), "", 3,
                "exact moments + 50-digit sqrt | statistics.stdev")


def analyze(execution: Dict[str, Any], snap) -> Dict[str, Any]:
    el = eligible(execution, snap)
    ts = el["trades"]
    figs: List[Figure] = []
    groups: Dict[str, Dict[str, List[Figure]]] = {}
    if not ts:
        return {"figures": [undefined("portfolio.trades", "", "no verified closed trades")], "groups": {},
                "excluded": el["excluded"], "trades": [], "sample_ok": False, "identities": []}
    figs += _group_figures("portfolio", ts)
    rs = [t["r"] for t in ts]
    pcts = [t["pct"] for t in ts]
    cum, c = [], Fraction(0)
    for r in rs:
        c += r
        cum.append(c)
    eq, e = [Fraction(100)], Fraction(100)
    for p in pcts:
        e += p
        eq.append(e)
    figs.append(_drawdown_r(cum))
    if min(eq) > 0:
        figs.append(from_variant("portfolio.max_drawdown_pct", RiskMaxDrawdown, {"eq": eq}, "%"))
    else:
        figs.append(undefined("portfolio.max_drawdown_pct", "%", "unit equity path not positive"))
    if len(set(pcts)) > 1:
        figs.append(from_variant("portfolio.sharpe_per_trade", RiskSharpe, {"rets": pcts, "k": 1}))
    else:
        figs.append(undefined("portfolio.sharpe_per_trade", "", "needs two distinct trade returns"))
    if any(p < 0 for p in pcts):
        figs.append(from_variant("portfolio.sortino_per_trade", RiskSortino, {"rets": pcts}))
        figs.append(from_variant("portfolio.var95_pct", RiskVaR, {"rets": pcts, "alpha": 95}, "%"))
        figs.append(from_variant("portfolio.es95_pct", RiskES, {"rets": pcts, "alpha": 95}, "%"))
    else:
        for name in ("sortino_per_trade", "var95_pct", "es95_pct"):
            figs.append(undefined(f"portfolio.{name}", "", "no losing trade"))
    figs.append(_t_stat(rs))

    identities = []
    for dim in DIMENSIONS:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for t in ts:
            buckets.setdefault(str(t[dim]), []).append(t)
        groups[dim] = {k: _group_figures(f"{dim}={k}", v) for k, v in sorted(buckets.items())}
        # Attribution identity: the parts must add up to the whole (exact, and independently in floats).
        identities.append(dual(f"identity.{dim}.sum_of_parts_minus_total_r",
                               lambda b=buckets: sum((sum((t["r"] for t in v), Fraction(0)) for v in b.values()), Fraction(0)) - sum(rs),
                               lambda b=buckets: 0.0 if abs(math.fsum(float(t["r"]) for v in b.values() for t in v)
                                                            - math.fsum(map(float, rs))) < 1e-9 else 1.0,
                               "R", 8, "exact Σ parts − total | float Σ parts ≈ total"))
    return {"figures": figs, "groups": groups, "identities": identities, "excluded": el["excluded"],
            "trades": ts, "sample_ok": len(ts) >= MIN_SAMPLE, "min_sample": MIN_SAMPLE}

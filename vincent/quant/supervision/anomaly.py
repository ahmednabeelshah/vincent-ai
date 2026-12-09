"""Anomaly detection over verified paper-trading data.

* Robust outliers: modified z = 0.6745 (x − median) / MAD (Iglewicz–Hoaglin), flagged beyond 3.5, on per-trade R,
  entry slippage, stop gaps and arming-to-fill latency. Median and MAD are exact order statistics, checked
  against ``statistics.median`` in floats.
* Drift: the mean R of the most recent trades against the earlier baseline,
  z = (mean_recent − mean_base) / sqrt(var_base / n_recent); flagged at z <= −2 (needs >= 20 baseline and
  >= 10 recent trades; otherwise reported as insufficient, never guessed).
* Losing streaks: the longest run of losing trades and the exact probability of a run at least that long under
  independent trades at the observed loss rate (state-space DP in rationals | classical run recurrence in floats).
* Signal / plan consistency with the pinned scanner rules (5m signals only): side vs taker-buy ratio thresholds,
  volume z floor, plan levels equal to the signal's, SL/TP distances equal to the pinned percentages.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction
from typing import Any, Dict, List, Optional

from ..tasks import rupaiyya_ref
from ..tasks.core import dec_sqrt
from .snapshot import Issue, Snapshot
from .verify import Figure, dual, undefined

MOD_Z = Fraction("0.6745")
MOD_Z_FLAG = Fraction("3.5")
DRIFT_FLAG = Fraction(-2)
DRIFT_RECENT = 10
DRIFT_BASE_MIN = 20
STREAK_ALPHA = Fraction(1, 20)
LEVEL_TOL = Fraction(1, 10 ** 6)     # scanner rounds levels to 6 places from floats


def _c(name: str) -> Fraction:
    return Fraction(rupaiyya_ref.CONSTANTS[name][0])


def _median(xs: List[Fraction]) -> Fraction:
    s = sorted(xs)
    n = len(s)
    return (s[(n - 1) // 2] + s[n // 2]) / 2


def robust_outliers(name: str, items: List[Dict[str, Any]], unit: str) -> Dict[str, Any]:
    """``items``: [{"ref", "x"}]. Returns the median / MAD figures and the flagged items."""
    xs = [it["x"] for it in items]
    if len(xs) < 5:
        return {"figures": [undefined(f"{name}.mad", unit, f"{len(xs)} observations (< 5)")], "flags": []}
    med = _median(xs)
    mad = _median([abs(x - med) for x in xs])
    figs = [dual(f"{name}.median", lambda: med, lambda: statistics.median(map(float, xs)), unit, 4, "exact | statistics.median"),
            dual(f"{name}.mad", lambda: mad, lambda: statistics.median(abs(float(x) - statistics.median(map(float, xs))) for x in xs),
                 unit, 4, "exact | statistics.median")]
    if mad == 0:
        return {"figures": figs, "flags": [], "note": "MAD is zero (over half the values identical); no robust scale"}
    flags = []
    for it in items:
        z = MOD_Z * (it["x"] - med) / mad
        if abs(z) > MOD_Z_FLAG:
            f = dual(f"{name}.modified_z[{it['ref']}]", lambda z=z: z,
                     lambda it=it: 0.6745 * (float(it["x"]) - statistics.median(map(float, xs))) /
                     statistics.median(abs(float(x) - statistics.median(map(float, xs))) for x in xs), "", 2,
                     "exact | float")
            flags.append({"ref": it["ref"], "value": float(it["x"]), "figure": f})
    return {"figures": figs, "flags": flags}


def drift(rs: List[Fraction]) -> Dict[str, Any]:
    if len(rs) < DRIFT_BASE_MIN + DRIFT_RECENT:
        return {"figure": undefined("drift.recent_mean_r_z", "", f"{len(rs)} trades (< {DRIFT_BASE_MIN + DRIFT_RECENT})"),
                "flag": False}
    base, recent = rs[:-DRIFT_RECENT], rs[-DRIFT_RECENT:]
    mb = sum(base) / len(base)
    vb = sum((x - mb) ** 2 for x in base) / (len(base) - 1)
    if vb == 0:
        return {"figure": undefined("drift.recent_mean_r_z", "", "constant baseline"), "flag": False}
    mr = sum(recent) / len(recent)
    f = dual("drift.recent_mean_r_z", lambda: (mr - mb) / dec_sqrt(vb / len(recent)),
             lambda: (statistics.fmean(map(float, recent)) - statistics.fmean(map(float, base)))
             / math.sqrt(statistics.variance(map(float, base)) / len(recent)), "", 3,
             "exact moments + 50-digit sqrt | statistics")
    return {"figure": f, "flag": f.fraction() <= DRIFT_FLAG, "recent": len(recent), "baseline": len(base)}


def longest_run(flags: List[bool]) -> int:
    best = cur = 0
    for b in flags:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    return best


def p_run_at_least(n: int, L: int, p: Fraction) -> Fraction:
    """Exact P(some run of >= L successes in n Bernoulli(p) trials): DP over the current run length."""
    if L <= 0:
        return Fraction(1)
    state = [Fraction(0)] * L
    state[0] = Fraction(1)
    hit = Fraction(0)
    for _ in range(n):
        nxt = [Fraction(0)] * L
        for k, w in enumerate(state):
            if not w:
                continue
            nxt[0] += w * (1 - p)
            if k + 1 >= L:
                hit += w * p
            else:
                nxt[k + 1] += w * p
        state = nxt
    return hit


def p_run_recurrence(n: int, L: int, p: float) -> float:
    """Independent: u_m = u_{m-1} − (1−p) p^L u_{m−L−1} (probability of *no* run of length L); answer 1 − u_n."""
    if L <= 0:
        return 1.0
    u = [1.0] * (n + 1)
    for m in range(n + 1):
        if m < L:
            u[m] = 1.0
        elif m == L:
            u[m] = 1.0 - p ** L
        else:
            u[m] = u[m - 1] - (1 - p) * p ** L * u[m - L - 1]
    return 1.0 - u[n]


def streak(rs: List[Fraction]) -> Dict[str, Any]:
    losses = [r < 0 for r in rs]
    n, L = len(rs), longest_run(losses)
    figs: List[Figure] = [dual("streak.longest_losing_run", lambda: L,
                               lambda: float(max((len(s) for s in "".join("L" if b else "W" for b in losses).split("W")), default=0)),
                               "trades", 0, "running count | split on wins")]
    if n < 10 or L == 0:
        figs.append(undefined("streak.p_value", "", "fewer than 10 trades or no losses"))
        return {"figures": figs, "flag": False}
    p = Fraction(sum(losses), n)
    pv = dual("streak.p_value", lambda: p_run_at_least(n, L, p), lambda: p_run_recurrence(n, L, float(p)), "", 4,
              "run-length DP (exact) | run recurrence (float)", rel_tol=Fraction(1, 10 ** 7))
    figs.append(pv)
    return {"figures": figs, "flag": pv.fraction() < STREAK_ALPHA, "longest": L, "loss_rate": float(p)}


def signal_consistency(snap: Snapshot) -> List[Issue]:
    out: List[Issue] = []
    tbr_long, tbr_short, vz = _c("tbr_long_min"), _c("tbr_short_max"), _c("vol_z_min")
    pct = {"sl": _c("sl_pct"), "tp1": _c("tp1_pct"), "tp2": _c("tp2_pct")}
    for sid, s in sorted(snap.signals.items()):
        if s.timeframe != "5m":
            continue
        if s.tbr is not None and not ((s.side == 1 and s.tbr >= tbr_long) or (s.side == -1 and s.tbr <= tbr_short)):
            out.append(Issue("signal_side_vs_tbr", "warning", "signals", sid, f"side {'LONG' if s.side == 1 else 'SHORT'} with tbr {float(s.tbr)}"))
        if s.vol_z is not None and s.vol_z < vz:
            out.append(Issue("signal_volume_below_floor", "warning", "signals", sid, f"vol_z {float(s.vol_z)} < {float(vz)}"))
        if s.entry is not None:
            for k, sign in (("sl", -1), ("tp1", 1), ("tp2", 1)):
                lvl = getattr(s, k)
                if lvl is None:
                    continue
                want = s.entry * (1 + s.side * sign * pct[k])
                if abs(lvl - want) > LEVEL_TOL:
                    out.append(Issue("signal_level_distance", "warning", "signals", sid,
                                     f"{k} {float(lvl)} vs entry·(1{'+' if s.side * sign > 0 else '−'}{float(pct[k])}) = {float(want)}"))
        plan = snap.plans.get(sid)
        if plan is not None:
            for k in ("entry", "sl", "tp1", "tp2"):
                sv: Optional[Fraction] = getattr(s, k)
                if sv is not None and sv != getattr(plan, k):
                    out.append(Issue("plan_differs_from_signal", "error", "plans", sid,
                                     f"{k}: plan {float(getattr(plan, k))} vs signal {float(sv)}"))
            if plan.side != s.side:
                out.append(Issue("plan_differs_from_signal", "error", "plans", sid, "side differs"))
    return out


def analyze(snap: Snapshot, execution: Dict[str, Any], attribution: Dict[str, Any]) -> Dict[str, Any]:
    trades = attribution.get("trades", [])
    rs = [t["r"] for t in trades]
    per = execution["positions"]

    def items(fig_name):
        return [{"ref": f"{r['signal_id']}/{r['user']}", "x": f.fraction()} for r in per for f in r["figures"]
                if f.name == fig_name and f.defined]

    outliers = {"trade_r": robust_outliers("outlier.trade_r", [{"ref": t["ref"], "x": t["r"]} for t in trades], "R"),
                "entry_slippage_bps": robust_outliers("outlier.entry_slippage_bps", items("entry_slippage_bps"), "bps"),
                "stop_gap_bps": robust_outliers("outlier.stop_gap_bps", items("exit_slippage_bps_vs_sl"), "bps"),
                "entry_latency_ms": robust_outliers("outlier.entry_latency_ms",
                                                    [{"ref": f"{r['signal_id']}/{r['user']}", "x": Fraction(r["entry_latency_ms"])}
                                                     for r in per if "entry_latency_ms" in r], "ms")}
    d = drift(rs)
    s = streak(rs)
    figs = [f for o in outliers.values() for f in o["figures"]] + [fl["figure"] for o in outliers.values() for fl in o["flags"]]
    figs += [d["figure"]] + s["figures"]
    return {"outliers": outliers, "drift": d, "streak": s, "signal_issues": signal_consistency(snap), "figures": figs}

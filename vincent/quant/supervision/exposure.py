"""Portfolio risk and exposure of Rupaiyya's *live* paper positions (state armed or open).

Rupaiyya's paper positions carry no quantity: every return is per unit of entry notional. Exposure is therefore
measured in equal-notional units (one live position = one unit) and in R (multiples of the plan's stop distance,
the simulator's own risk unit). Everything is per snapshot ``as_of``; quotes count only when the simulator itself
would use them (``Quote.fresh``: futures, <= 120 s old, >= 3 venues).

Per position: risk to stop (the net loss, in R and %, if the stop filled exactly at its level, after costs and
after any TP1 half already banked; armed plans assume a fill at the plan entry), unrealised result at a fresh mark,
whether the simulator is blind (open with no fresh quote, so stops are not being checked), overdue (past expiry
but still live) or about to exit (the fresh mark already crosses SL/TP2).

Portfolio: gross / net units, long share, per-symbol concentration and Herfindahl index, total R at risk,
per-user use of the 30-slot cap, and correlation clusters when per-symbol return history is supplied.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction
from typing import Any, Dict, List

from ..tasks.core import dec_sqrt
from .execution import exit_event, returns_exact
from .snapshot import LIVE_STATES, SLOT_CAP, Issue, Snapshot, num
from .verify import Figure, dual, undefined

SLOT_WARN = Fraction(4, 5)
MIN_CORR_OBS = 20


def _position_view(snap: Snapshot, key) -> Dict[str, Any]:
    pos, plan = snap.positions[key], snap.plans[key[0]]
    ev = snap.events.get(key, {})
    q = snap.quotes.get(plan.symbol)
    fresh = q is not None and q.fresh(snap.as_of_ms)
    tp1 = num(ev["tp1"].details.get("price")) if "tp1" in ev else None
    v: Dict[str, Any] = {"signal_id": pos.signal_id, "user": pos.user, "state": pos.state, "symbol": plan.symbol,
                         "side": plan.side, "fresh_quote": fresh, "overdue": snap.as_of_ms >= plan.expires_ms}
    if pos.state == "open" and "entry" in ev:
        fill = num(ev["entry"].details.get("price"))
        r, pct = returns_exact(plan, fill, plan.sl, tp1)
        v.update(fill=fill, risk_r=-r, risk_pct=-pct, tp1_banked=tp1 is not None)
        if fresh:
            ur, upct = returns_exact(plan, fill, q.price, tp1)
            v.update(mark=q.price, unrealized_r=ur, unrealized_pct=upct, pending_exit=exit_event(plan, q.price, tp1 is not None))
    else:
        r, pct = returns_exact(plan, plan.entry, plan.sl)
        v.update(risk_r=-r, risk_pct=-pct)
    return v


def _pearson_exact(x: List[Fraction], y: List[Fraction]) -> Fraction:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / dec_sqrt(sxx * syy)


def correlations(snap: Snapshot, symbols: List[str]) -> Dict[str, Any]:
    figs: List[Figure] = []
    pairs: Dict[tuple, Fraction] = {}
    usable = [s for s in symbols if len(set(snap.returns_history.get(s, ()))) > 1]
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            n = min(len(snap.returns_history[a]), len(snap.returns_history[b]))
            x, y = list(snap.returns_history[a][-n:]), list(snap.returns_history[b][-n:])
            name = f"corr[{a},{b}]"
            if n < MIN_CORR_OBS or len(set(x)) < 2 or len(set(y)) < 2:
                figs.append(undefined(name, "", f"{n} aligned observations (< {MIN_CORR_OBS}) or constant series"))
                continue
            f = dual(name, lambda: _pearson_exact(x, y), lambda: statistics.correlation(list(map(float, x)), list(map(float, y))),
                     "", 4, "exact moments + 50-digit sqrt | statistics.correlation")
            figs.append(f)
            pairs[(a, b)] = f.fraction()
    return {"figures": figs, "pairs": pairs, "symbols_without_history": sorted(set(symbols) - set(usable))}


def clusters(symbols: List[str], pairs: Dict[tuple, Fraction], threshold: Fraction) -> List[List[str]]:
    """Single-linkage groups of symbols whose pairwise correlation >= threshold (union-find)."""
    parent = {s: s for s in symbols}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for (a, b), rho in pairs.items():
        if rho >= threshold:
            parent[find(a)] = find(b)
    groups: Dict[str, List[str]] = {}
    for s in symbols:
        groups.setdefault(find(s), []).append(s)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g))


def analyze(snap: Snapshot, corr_threshold: Fraction = Fraction(7, 10)) -> Dict[str, Any]:
    live_keys = sorted(k for k, p in snap.positions.items() if p.state in LIVE_STATES and k[0] in snap.plans)
    views = []
    issues: List[Issue] = []
    for k in live_keys:
        try:
            views.append(_position_view(snap, k))
        except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
            issues.append(Issue("exposure_unavailable", "error", "exposure", "/".join(k), f"{type(exc).__name__}: {exc}"))
    open_v = [v for v in views if v["state"] == "open"]
    figs: List[Figure] = []
    n_open = len(open_v)
    longs = sum(1 for v in open_v if v["side"] == 1)

    figs.append(dual("open_positions", lambda: n_open, lambda: float(sum(1.0 for _ in open_v)), "units", 0, "count | float sum"))
    figs.append(dual("armed_positions", lambda: len(views) - n_open, lambda: float(sum(1 for v in views if v["state"] == "armed")),
                     "units", 0, "difference | direct count"))
    figs.append(dual("net_units", lambda: sum(v["side"] for v in open_v), lambda: float(longs - (n_open - longs)), "units", 0,
                     "Σ side | longs − shorts"))
    if n_open:
        figs.append(dual("long_share_pct", lambda: Fraction(100 * longs, n_open), lambda: 100.0 * longs / n_open, "%", 2,
                         "exact | float"))
    else:
        figs.append(undefined("long_share_pct", "%", "no open positions"))

    by_symbol: Dict[str, Dict[str, int]] = {}
    for v in open_v:
        d = by_symbol.setdefault(v["symbol"], {"units": 0, "net": 0})
        d["units"] += 1
        d["net"] += v["side"]
    if n_open:
        shares = [Fraction(d["units"], n_open) for d in by_symbol.values()]
        top_sym = max(sorted(by_symbol), key=lambda s: by_symbol[s]["units"])
        figs.append(dual("max_symbol_share_pct", lambda: max(shares) * 100,
                         lambda: 100.0 * max(by_symbol[s]["units"] for s in by_symbol) / float(n_open), "%", 2,
                         "max exact share | max count / n"))
        figs.append(dual("symbol_hhi", lambda: sum(s * s for s in shares),
                         lambda: math.fsum((d["units"] / n_open) ** 2 for d in by_symbol.values()), "", 4,
                         "Σ share² exact | fsum float"))
    else:
        top_sym = None
        figs += [undefined("max_symbol_share_pct", "%", "no open positions"), undefined("symbol_hhi", "", "no open positions")]

    risk = [v["risk_r"] for v in views]
    figs.append(dual("total_risk_to_stop_r", lambda: sum(risk, Fraction(0)), lambda: math.fsum(map(float, risk)), "R", 4,
                     "Σ exact | fsum"))
    figs.append(dual("open_risk_to_stop_pct_units", lambda: sum((v["risk_pct"] for v in open_v), Fraction(0)),
                     lambda: math.fsum(float(v["risk_pct"]) for v in open_v), "% of one unit", 4, "Σ exact | fsum"))
    marked = [v for v in open_v if "unrealized_r" in v]
    if marked:
        figs.append(dual("unrealized_r_marked", lambda: sum((v["unrealized_r"] for v in marked), Fraction(0)),
                         lambda: math.fsum(float(v["unrealized_r"]) for v in marked), "R", 4, "Σ exact | fsum"))

    per_user: Dict[str, int] = {}
    for v in views:
        per_user[v["user"]] = per_user.get(v["user"], 0) + 1
    if per_user:
        top_user = max(sorted(per_user), key=lambda u: per_user[u])
        figs.append(dual("max_slot_usage_pct", lambda: Fraction(100 * per_user[top_user], SLOT_CAP),
                         lambda: 100.0 * max(per_user.values()) / SLOT_CAP, "%", 2, "exact | float"))
    for u, n in sorted(per_user.items()):
        if n > SLOT_CAP:
            issues.append(Issue("slot_cap_exceeded", "error", "exposure", u, f"{n} live positions > cap {SLOT_CAP}"))

    blind = [v for v in open_v if not v["fresh_quote"]]
    overdue = [v for v in views if v["overdue"]]
    pending = [v for v in marked if v.get("pending_exit")]

    corr = correlations(snap, sorted(by_symbol))
    figs += corr["figures"]
    groups = clusters(sorted(by_symbol), corr["pairs"], corr_threshold) if by_symbol else []
    cluster_rows = [{"symbols": g, "units": sum(by_symbol[s]["units"] for s in g), "net": sum(by_symbol[s]["net"] for s in g)}
                    for g in groups]
    if cluster_rows and n_open and len(by_symbol) > 1 and corr["pairs"]:
        big = cluster_rows[0]
        figs.append(dual("largest_correlated_cluster_share_pct", lambda: Fraction(100 * big["units"], n_open),
                         lambda: 100.0 * big["units"] / n_open, "%", 2, "exact | float"))

    return {"positions": views, "figures": figs, "issues": issues, "by_symbol": by_symbol, "top_symbol": top_sym,
            "per_user": per_user, "slot_cap": SLOT_CAP, "slot_warn_pct": float(SLOT_WARN * 100),
            "blind": [f"{v['signal_id']}/{v['user']}" for v in blind],
            "overdue": [f"{v['signal_id']}/{v['user']}" for v in overdue],
            "pending_exit": [{"ref": f"{v['signal_id']}/{v['user']}", "event": v["pending_exit"]} for v in pending],
            "clusters": cluster_rows, "symbols_without_history": corr["symbols_without_history"],
            "corr_threshold": float(corr_threshold)}

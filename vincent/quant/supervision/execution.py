"""Execution-quality and lifecycle audit of Rupaiyya's simulated fills.

For every paper position this module re-derives, from the plan and the recorded events alone, what the pinned
simulator should have done, and checks the record against it:

* lifecycle: the event set matches the position state (armed / open / closed / expired), timestamps never go
  backwards, the entry follows the armed event and precedes plan expiry, each terminal event has exactly one
  matching outcome;
* fills: entry details (``quote_at`` = event time, >= 3 distinct venues, ``FIRST_FRESH_OBSERVED_QUOTE``), TP1
  closes half, exit events are the ones ``exit_event`` gives for the recorded price, cost rates are the pinned ones;
* realized R and net return: recomputed twice (closed-form exact rationals, and an independent per-leg notional
  ledger in floats) and compared with the stored ``realized_r`` / ``net_return_pct`` (which the simulator
  rounds to 8 places from binary floats, hence the 1e-8 consistency band);
* quality: entry slippage vs the plan entry, exit slippage vs the stop / TP2 level (gaps), time from arming to
  first fresh quote, fill and expiry rates.

Optionally (``cross_check=True``) the same closed trades are replayed through the *actual* pinned
``paper_trade_simulator.returns`` / ``exit_event`` in the sandboxed subprocess of ``rupaiyya_ref.cross_check``.
"""
from __future__ import annotations

import math
import statistics
from fractions import Fraction
from typing import Any, Dict, List, Optional

from ..tasks import rupaiyya_ref
from .snapshot import (ENTRY_COST, EXIT_COST, FILL_ASSUMPTION, MIN_VENUES, TERMINAL_EVENTS, TP1_FRACTION, Issue,
                       Plan, Snapshot, num)
from .verify import Figure, dual, undefined

RECORD_TOL = Fraction(1, 10 ** 8)   # stored values are round(float, 8)
BPS = 10_000


# ------------------------------------------------------------------------------------- simulator semantics
def exit_event(plan: Plan, price: Fraction, has_tp1: bool) -> Optional[str]:
    """Exact-rational restatement of ``paper_trade_simulator.exit_event`` (sl, then tp2, then tp1)."""
    s = plan.side
    if s * (price / plan.sl - 1) <= 0:
        return "sl"
    if s * (price / plan.tp2 - 1) >= 0:
        return "tp2"
    if not has_tp1 and s * (price / plan.tp1 - 1) >= 0:
        return "tp1"
    return None


def returns_exact(plan: Plan, entry: Fraction, exit_price: Fraction, tp1_price: Optional[Fraction] = None):
    """Closed form of ``paper_trade_simulator.returns`` in exact rationals, *unrounded*: (realized R, net %)."""
    remaining = TP1_FRACTION if tp1_price is not None else Fraction(1)
    gross = plan.side * ((1 - remaining) * (tp1_price / entry - 1) if tp1_price is not None else 0)
    gross += plan.side * remaining * (exit_price / entry - 1)
    cost = ENTRY_COST + EXIT_COST * (((1 - remaining) * tp1_price / entry if tp1_price is not None else 0)
                                     + remaining * exit_price / entry)
    net = gross - cost
    return net / plan.risk_fraction, net * 100


def returns_ledger(side: int, plan_entry: float, plan_sl: float, entry: float, exit_price: float,
                   tp1_price: Optional[float] = None, notional: float = 1000.0):
    """Independent implementation: buy/sell a unit of notional leg by leg and keep a cash ledger in floats."""
    qty = notional / entry
    legs = [(qty / 2, tp1_price), (qty / 2, exit_price)] if tp1_price is not None else [(qty, exit_price)]
    cash = -side * qty * entry - ENTRY_COST_F * qty * entry
    for q, px in legs:
        cash += side * q * px - EXIT_COST_F * q * px
    net = cash / notional
    one_r = abs(plan_entry - plan_sl) / plan_entry
    return net / one_r, net * 100


ENTRY_COST_F = float(ENTRY_COST)
EXIT_COST_F = float(EXIT_COST)


# ------------------------------------------------------------------------------------- per-position audit
def _price(details, key="price") -> Fraction:
    return num(details.get(key))


def audit_position(snap: Snapshot, key) -> Dict[str, Any]:
    pos = snap.positions[key]
    plan = snap.plans.get(pos.signal_id)
    ev = snap.events.get(key, {})
    out_row = snap.outcomes.get(key)
    ref = f"{pos.signal_id}/{pos.user}"
    issues: List[Issue] = []
    rec: Dict[str, Any] = {"signal_id": pos.signal_id, "user": pos.user, "state": pos.state, "figures": [], "issues": issues}

    def bad(code, detail, severity="error"):
        issues.append(Issue(code, severity, "lifecycle", ref, detail))

    if plan is None:
        bad("no_plan", "position has no plan; nothing can be verified")
        return rec
    rec.update(symbol=plan.symbol, side=plan.side_name, source_mode=plan.source_mode)
    keys = set(ev)
    terminal = sorted(keys & set(TERMINAL_EVENTS))

    # 1. state <-> event set
    if "armed" not in keys:
        bad("missing_armed", "approved position has no 'armed' event")
    expect = {"armed": lambda: not keys - {"armed"},
              "open": lambda: "entry" in keys and not terminal and "expired" not in keys,
              "closed": lambda: "entry" in keys and len(terminal) == 1 and "expired" not in keys,
              "expired": lambda: "expired" in keys and "entry" not in keys and not terminal}[pos.state]
    if not expect():
        bad("state_events_mismatch", f"state {pos.state!r} with events {sorted(keys)}")
    if len(terminal) > 1:
        bad("multiple_terminal_events", f"terminal events {terminal}")
    if (pos.state == "closed") != (out_row is not None):
        bad("outcome_presence", f"state {pos.state!r} but outcome row {'present' if out_row else 'missing'}")

    # 2. ordering
    order = [k for k in ("armed", "entry", "tp1", *TERMINAL_EVENTS, "expired") if k in ev]
    times = [ev[k].at_ms for k in order]
    if times != sorted(times):
        bad("events_out_of_order", " <= ".join(f"{k}@{ev[k].at_ms}" for k in order))
    if "expired" in ev and ev["expired"].at_ms < plan.expires_ms:
        bad("expired_early", "expired event before the plan's expires_at")

    # 3. entry fill
    entry = None
    if "entry" in ev:
        e = ev["entry"]
        try:
            entry = _price(e.details)
            if entry <= 0:
                raise ValueError("non-positive")
        except (TypeError, ValueError, ZeroDivisionError):
            bad("entry_price_invalid", "entry event has no valid price")
            entry = None
        d = e.details
        if d.get("quote_at") != e.at_ms:
            bad("entry_quote_time", "entry event_at differs from the quote it filled at")
        if len(set(d.get("venues") or ())) < MIN_VENUES:
            bad("entry_venues", f"entry quote from fewer than {MIN_VENUES} distinct venues")
        if d.get("fill_assumption") != FILL_ASSUMPTION:
            bad("fill_assumption", f"fill_assumption {d.get('fill_assumption')!r}")
        if "armed" in ev and not e.at_ms > ev["armed"].at_ms:
            bad("entry_not_after_armed", "entry quote is not newer than the armed event")
        if e.at_ms >= plan.expires_ms:
            bad("entry_after_expiry", "entry filled at or after plan expiry")
        if "armed" in ev:
            rec["entry_latency_ms"] = e.at_ms - ev["armed"].at_ms
            rec["approval_delay_ms"] = ev["armed"].at_ms - plan.created_ms
        # Confirmed against live data (2026-12-09): the pinned simulator fills at the first fresh quote without
        # checking it against the plan levels, so a fill can already sit at/through the stop or the first target.
        if entry is not None and plan.side * (entry - plan.sl) <= 0:
            bad("entry_beyond_stop", f"filled at {float(entry)} at/through the stop {float(plan.sl)}: the position "
                "starts beyond its own stop and the next quote is labelled 'sl' whatever its P&L", "warning")
        elif entry is not None and plan.side * (entry - plan.tp1) >= 0:
            bad("entry_beyond_tp1", f"filled at {float(entry)} at/through TP1 {float(plan.tp1)}: the planned reward "
                "is already gone at entry", "warning")
        if entry is not None:
            rec["figures"].append(dual(
                "entry_slippage_bps", lambda: plan.side * (entry - plan.entry) / plan.entry * BPS,
                lambda: plan.side * (float(entry) / float(plan.entry) - 1.0) * BPS, "bps", 4,
                "side·(fill−plan)/plan exact | side·(fill/plan−1) float"))

    # 4. TP1 partial
    tp1 = None
    if "tp1" in ev:
        t = ev["tp1"]
        try:
            tp1 = _price(t.details)
        except (TypeError, ValueError):
            bad("tp1_price_invalid", "tp1 event has no valid price")
        if t.details.get("fraction_closed") not in (0.5, "0.5"):
            bad("tp1_fraction", f"fraction_closed {t.details.get('fraction_closed')!r} (pinned: 0.5)")
        if tp1 is not None and exit_event(plan, tp1, False) != "tp1":
            bad("tp1_price_inconsistent", f"tp1 recorded at {tp1} which exit_event classifies as {exit_event(plan, tp1, False)!r}")

    # 5. terminal exit + outcome
    if terminal:
        k = terminal[0]
        t = ev[k]
        try:
            px = _price(t.details)
        except (TypeError, ValueError):
            px = None
            bad("exit_price_invalid", f"{k} event has no valid price")
        d = t.details
        try:
            rates_ok = num(d.get("exit_cost_rate")) == EXIT_COST and num(d.get("entry_cost_rate")) == ENTRY_COST
        except (TypeError, ValueError):
            rates_ok = False
        if not rates_ok:
            bad("cost_rates", f"cost rates {d.get('entry_cost_rate')!r}/{d.get('exit_cost_rate')!r} differ from pinned")
        want_rem = Fraction(1, 2) if "tp1" in ev else Fraction(1)
        try:
            if num(d.get("remaining_fraction_closed")) != want_rem:
                raise ValueError
        except (TypeError, ValueError):
            bad("remaining_fraction", f"remaining_fraction_closed {d.get('remaining_fraction_closed')!r}, expected {want_rem}")
        if px is not None:
            cls = exit_event(plan, px, "tp1" in ev)
            if (k == "close" and cls is not None) or (k != "close" and cls != k):
                bad("exit_event_inconsistent", f"{k} at {px}, but the price classifies as {cls!r}")
            if k == "close" and t.at_ms < plan.expires_ms - 120_000:
                bad("close_before_expiry", "time-stop close well before plan expiry", "warning")
            level = {"sl": plan.sl, "tp2": plan.tp2}.get(k)
            if level is not None:
                rec["figures"].append(dual(
                    f"exit_slippage_bps_vs_{k}", lambda: plan.side * (level - px) / level * BPS,
                    lambda: -plan.side * (float(px) / float(level) - 1.0) * BPS, "bps", 4,
                    "side·(level−fill)/level exact | −side·(fill/level−1) float"))
        if out_row is not None:
            if out_row.reason != k:
                bad("outcome_reason", f"outcome close_reason {out_row.reason!r} vs terminal event {k!r}")
            if out_row.closed_ms != t.at_ms:
                bad("outcome_time", "outcome closed_at differs from the terminal event time")
        if px is not None and entry is not None and ("tp1" not in ev or tp1 is not None):
            r_ex, pct_ex = returns_exact(plan, entry, px, tp1)
            r_led, pct_led = returns_ledger(plan.side, float(plan.entry), float(plan.sl), float(entry), float(px),
                                            float(tp1) if tp1 is not None else None)
            fr = dual("realized_r", lambda: r_ex, lambda: r_led, "R", 8, "closed form exact | per-leg float ledger")
            fp = dual("net_return_pct", lambda: pct_ex, lambda: pct_led, "%", 8, "closed form exact | per-leg float ledger")
            rec["figures"] += [fr, fp]
            rec["realized_r"], rec["net_return_pct"] = r_ex, pct_ex
            if (k == "sl" and r_ex > 0) or (k == "tp2" and r_ex < 0):
                bad("exit_label_sign_mismatch", f"'{k}' exit with realized R {float(r_ex):+.4f}: the label is relative "
                    "to the plan levels, not to the actual fill", "warning")
            rec["cost_r"] = (ENTRY_COST + EXIT_COST * ((1 - want_rem) * tp1 / entry if tp1 is not None else 0)
                             + EXIT_COST * want_rem * px / entry) / plan.risk_fraction
            rec["cross_case"] = {"kind": "returns", "plan": _plan_json(plan), "entry": float(entry), "exit": float(px),
                                 "tp1": None if tp1 is None else float(tp1)}
            if out_row is not None:
                rec["recorded"] = {"realized_r": out_row.realized_r, "net_return_pct": out_row.net_return_pct}
                for name, got, want in (("realized_r", out_row.realized_r, r_ex), ("net_return_pct", out_row.net_return_pct, pct_ex)):
                    if abs(got - want) > RECORD_TOL:
                        bad("recorded_return_mismatch", f"{name}: stored {float(got)!r}, recomputed {float(want)!r}")
    return rec


def _plan_json(plan: Plan) -> Dict[str, Any]:
    return {"side": plan.side_name, "entry": float(plan.entry), "sl": float(plan.sl), "tp1": float(plan.tp1), "tp2": float(plan.tp2)}


def _mean(name, xs, unit, places=4) -> Figure:
    if not xs:
        return undefined(name, unit, "no observations")
    return dual(name, lambda: sum(xs, Fraction(0)) / len(xs), lambda: math.fsum(map(float, xs)) / len(xs), unit, places,
                "exact mean | fsum/n")


def _median(name, xs, unit) -> Figure:
    if not xs:
        return undefined(name, unit, "no observations")
    s = sorted(xs)
    n = len(s)
    return dual(name, lambda: (s[(n - 1) // 2] + s[n // 2]) / 2, lambda: statistics.median(map(float, xs)), unit, 4,
                "exact order statistic | statistics.median")


def _rate(name, k, n) -> Figure:
    if not n:
        return undefined(name, "%", "no observations")
    return dual(name, lambda: Fraction(100 * k, n), lambda: 100.0 * k / n, "%", 2, "exact ratio | float ratio")


def analyze(snap: Snapshot, cross_check: bool = False) -> Dict[str, Any]:
    rows = []
    for k in sorted(snap.positions):
        try:
            rows.append(audit_position(snap, k))
        except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:   # one malformed record must not stop the audit
            pos = snap.positions[k]
            rows.append({"signal_id": pos.signal_id, "user": pos.user, "state": pos.state, "figures": [],
                         "issues": [Issue("audit_failed", "error", "lifecycle", "/".join(k), f"{type(exc).__name__}: {exc}")]})
    by = lambda name: [f.fraction() for r in rows for f in r["figures"] if f.name == name and f.defined]  # noqa: E731
    entered = sum(1 for r in rows if any(f.name == "entry_slippage_bps" for f in r["figures"]))
    expired = sum(1 for r in rows if r["state"] == "expired")
    sl_gaps = by("exit_slippage_bps_vs_sl")
    lat = [Fraction(r["entry_latency_ms"]) for r in rows if "entry_latency_ms" in r]
    fill_bad = {"entry_beyond_stop", "entry_beyond_tp1"}
    inside = [r["realized_r"] for r in rows if "realized_r" in r and not any(i.code in fill_bad for i in r["issues"])]
    outside = [r["realized_r"] for r in rows if "realized_r" in r and any(i.code in fill_bad for i in r["issues"])]
    delay_in = [Fraction(r["approval_delay_ms"], 60_000) for r in rows if "approval_delay_ms" in r
                and not any(i.code in fill_bad for i in r["issues"])]
    delay_out = [Fraction(r["approval_delay_ms"], 60_000) for r in rows if "approval_delay_ms" in r
                 and any(i.code in fill_bad for i in r["issues"])]
    figures = [_mean("expectancy_r_fills_inside_plan", inside, "R"),
               _mean("expectancy_r_fills_outside_plan", outside, "R"),
               _median("median_approval_delay_min_inside_plan", delay_in, "min"),
               _median("median_approval_delay_min_outside_plan", delay_out, "min"),
               _mean("mean_entry_slippage_bps", by("entry_slippage_bps"), "bps"),
               _median("median_entry_slippage_bps", by("entry_slippage_bps"), "bps"),
               _mean("mean_stop_gap_bps", sl_gaps, "bps"),
               _mean("mean_entry_latency_ms", lat, "ms", 1),
               _rate("fill_rate_pct", entered, entered + expired),
               _rate("recorded_return_consistency_pct",
                     sum(1 for r in rows if "recorded" in r and not any(i.code == "recorded_return_mismatch" for i in r["issues"])),
                     sum(1 for r in rows if "recorded" in r))]
    result: Dict[str, Any] = {"positions": rows, "figures": figures,
                              "issues": [i for r in rows for i in r["issues"]],
                              "counts": {"positions": len(rows), "entered": entered, "expired_unfilled": expired,
                                         "closed_verified": sum(1 for r in rows if "recorded" in r)}}
    if cross_check:
        result["rupaiyya_cross_check"] = run_cross_check(rows)
    return result


def run_cross_check(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Replay closed trades through the actual pinned simulator functions (sandboxed, offline)."""
    cases, refs = [], []
    for r in rows:
        if "cross_case" in r and "recorded" in r:
            c = r["cross_case"]
            cases.append({"kind": "returns", "plan": c["plan"], "entry": c["entry"], "exit": c["exit"], "tp1": c["tp1"]})
            refs.append(r)
    if not cases:
        return {"available": rupaiyya_ref.available(), "cases": 0, "mismatches": []}
    got = rupaiyya_ref.cross_check(cases)
    if got is None:
        return {"available": False, "cases": len(cases), "mismatches": []}
    mismatches = []
    for r, g in zip(refs, got):
        rr, pct = g["r"], g["net_pct"]
        rec = r["recorded"]
        if abs(num(rr) - rec["realized_r"]) > RECORD_TOL or abs(num(pct) - rec["net_return_pct"]) > RECORD_TOL:
            mismatches.append({"signal_id": r["signal_id"], "user": r["user"], "pinned": [rr, pct],
                               "recorded": [float(rec["realized_r"]), float(rec["net_return_pct"])]})
    return {"available": True, "commit": rupaiyya_ref.COMMIT, "cases": len(cases), "mismatches": mismatches}

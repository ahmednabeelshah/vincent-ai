"""Evidence-grounded training/evaluation items from VERIFIED real Rupaiyya paper trades.

Source: an md5-pinned, anonymised Supabase export (``vincent.quant.supervision.ingest``). An item is produced only
for a closed trade whose stored outcome Vincent reproduced (exact closed form == per-leg float ledger, within the
1e-8 storage band of the stored value, no lifecycle error). Two item kinds per trade:

* ``real.paper_realized_r`` — compute the simulator's realized R from the plan, the actual fill, the TP1 half-exit
  (if any) and the exit, with the pinned costs; the answer is the exact value to 4 dp;
* ``real.fill_vs_plan`` — classify the actual fill against the plan (INSIDE_PLAN / BEYOND_STOP / BEYOND_TP1),
  the confirmed simulator defect.

Leakage control: chronological split by plan creation time (train → validation → test) with an embargo — a trade
whose position is still open when the next split begins is dropped, so no outcome straddles a boundary; signal ids
are disjoint across splits; no symbol-level future information is placed in a prompt. Every item carries
provenance (export md5, signal id, stored values, verification methods). Nothing is fabricated: all numbers come
from the export, and the answer is recomputed, not copied.
"""
from __future__ import annotations

import hashlib
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from ..supervision import execution
from ..supervision.snapshot import Snapshot
from ..tasks.core import Item, fmt, reference_text

LABELS = ("INSIDE_PLAN", "BEYOND_STOP", "BEYOND_TP1")
SUFFIX = "\n\nReason through it in a few steps and conclude with a line reading `ANSWER: <value>`."
FRACTIONS = (Fraction(70, 100), Fraction(85, 100))


def _f(x: Fraction) -> str:
    return fmt(x) if x.denominator in (1, 2, 4, 5, 8, 10) or len(fmt(x, 12).rstrip("0")) < 14 else fmt(x, 10)


def _fill_label(plan, fill: Fraction) -> str:
    if plan.side * (fill - plan.sl) <= 0:
        return "BEYOND_STOP"
    if plan.side * (fill - plan.tp1) >= 0:
        return "BEYOND_TP1"
    return "INSIDE_PLAN"


def eligible(snap: Snapshot) -> List[Dict[str, Any]]:
    ex = execution.analyze(snap)
    out = []
    for r in ex["positions"]:
        if r["state"] != "closed" or "recorded" not in r:
            continue
        if any(i.severity == "error" for i in r["issues"]) or not all(f.agree for f in r["figures"]):
            continue
        key = (r["signal_id"], r["user"])
        ev = snap.events[key]
        out.append({"key": key, "plan": snap.plans[r["signal_id"]], "row": r, "ev": ev, "outcome": snap.outcomes[key]})
    return sorted(out, key=lambda t: (t["plan"].created_ms, t["key"]))


def split_chronological(trades: List[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    n = len(trades)
    cut = [int(n * f) for f in FRACTIONS]
    raw = {"train": trades[:cut[0]], "validation": trades[cut[0]:cut[1]], "test": trades[cut[1]:]}
    starts = {"validation": raw["validation"][0]["plan"].created_ms if raw["validation"] else None,
              "test": raw["test"][0]["plan"].created_ms if raw["test"] else None}
    dropped = {"train": 0, "validation": 0}
    out = {"test": raw["test"]}
    for name, nxt in (("train", "validation"), ("validation", "test")):
        keep = []
        for t in raw[name]:
            if starts[nxt] is not None and t["outcome"].closed_ms >= starts[nxt]:
                dropped[name] += 1          # embargo: outcome not known before the next split starts
                continue
            keep.append(t)
        out[name] = keep
    return out, dropped


def _items_for(t: Dict[str, Any], split: str, export_md5: str) -> List[Item]:
    plan, ev, row, o = t["plan"], t["ev"], t["row"], t["outcome"]
    side = plan.side_name
    fill = Fraction(str(ev["entry"].details["price"]))
    term = next(k for k in ("sl", "tp2", "close") if k in ev)
    exit_px = Fraction(str(ev[term].details["price"]))
    tp1 = Fraction(str(ev["tp1"].details["price"])) if "tp1" in ev else None
    r_ex, pct_ex = execution.returns_exact(plan, fill, exit_px, tp1)
    prov = {"source": "supabase:rupaiyya rupaiyya_paper_* (read-only export)", "export_md5": export_md5,
            "signal_id": plan.signal_id, "stored_realized_r": str(o.realized_r), "stored_net_return_pct": str(o.net_return_pct),
            "verified_by": ["exact closed form", "per-leg float ledger", "stored value within 1e-8"],
            "created_ms": plan.created_ms, "closed_ms": o.closed_ms}
    base = hashlib.sha256(f"{export_md5}|{plan.signal_id}".encode()).hexdigest()[:12]
    s = 1 if side == "LONG" else -1
    remaining = Fraction(1, 2) if tp1 is not None else Fraction(1)
    gross = s * ((1 - remaining) * (tp1 / fill - 1) if tp1 is not None else 0) + s * remaining * (exit_px / fill - 1)
    cost = execution.ENTRY_COST + execution.EXIT_COST * (((1 - remaining) * tp1 / fill if tp1 is not None else 0) + remaining * exit_px / fill)
    risk = plan.risk_fraction
    legs = (f"half closed at TP1 {_f(tp1)}, the other half exited at {_f(exit_px)} ({term})" if tp1 is not None
            else f"the whole position exited at {_f(exit_px)} ({term})")
    prompt = (f"Paper {side} {plan.symbol}: plan entry {_f(plan.entry)}, stop {_f(plan.sl)}. Actual fill {_f(fill)}; {legs}. "
              "Costs: 0.045% of entry notional plus 0.165% of each exit leg's notional (as a fraction of entry). "
              "Realized R = net return / (|plan entry − stop| / plan entry). What is the realized R, to 4 decimals?" + SUFFIX)
    steps = [f"Gross = {'+' if s > 0 else '−'}1 × [" + (f"0.5 × ({_f(tp1)}/{_f(fill)} − 1) + 0.5 × " if tp1 is not None else "")
             + f"({_f(exit_px)}/{_f(fill)} − 1)] = {fmt(gross, 8)}.",
             f"Cost = 0.00045 + 0.00165 × " + (f"(0.5 × {_f(tp1)} + 0.5 × {_f(exit_px)}) / {_f(fill)}" if tp1 is not None
                                               else f"{_f(exit_px)} / {_f(fill)}") + f" = {fmt(cost, 8)}.",
             f"Net = {fmt(gross - cost, 8)}; 1R = |{_f(plan.entry)} − {_f(plan.sl)}| / {_f(plan.entry)} = {fmt(risk, 8)}.",
             f"Realized R = {fmt(gross - cost, 8)} / {fmt(risk, 8)} = {fmt(r_ex, 8)} ≈ {fmt(r_ex, 4)}."]
    items = [Item(f"real-{split[:2]}-paper_r-{base}", "real", split, prompt, fmt(r_ex, 4), "decimal",
                  {"abs": "0.00005"}, {"variant": "real.paper_realized_r", "exact": fmt(r_ex, 30), "provenance": prov},
                  reference_text(steps, fmt(r_ex, 4)))]
    label = _fill_label(plan, fill)
    lp = (f"Paper {side} plan on {plan.symbol}: entry {_f(plan.entry)}, stop {_f(plan.sl)}, TP1 {_f(plan.tp1)}, "
          f"TP2 {_f(plan.tp2)}. The simulator filled the entry at {_f(fill)}. Classify the fill: INSIDE_PLAN "
          "(strictly between stop and TP1), BEYOND_STOP (at or through the stop) or BEYOND_TP1 (at or through TP1)." + SUFFIX)
    rel = "below" if fill < plan.sl else "above"
    lsteps = [f"For a {side}, the stop is {'below' if s > 0 else 'above'} the entry and TP1 {'above' if s > 0 else 'below'} it.",
              f"Fill {_f(fill)} vs stop {_f(plan.sl)}: the fill is {rel} the stop; vs TP1 {_f(plan.tp1)}: "
              f"{'above' if fill > plan.tp1 else 'below'} TP1.",
              f"So the fill is {label}."]
    items.append(Item(f"real-{split[:2]}-fill-{base}", "real", split, lp, label, "label", None,
                      {"variant": "real.fill_vs_plan", "labels": list(LABELS), "provenance": prov}, reference_text(lsteps, label)))
    return items


def build(snap: Snapshot, export_md5: str) -> Dict[str, Any]:
    trades = eligible(snap)
    splits, dropped = split_chronological(trades)
    items = {k: [it for t in v for it in _items_for(t, k, export_md5)] for k, v in splits.items()}
    sids = {k: {t["plan"].signal_id for t in v} for k, v in splits.items()}
    assert not (sids["train"] & sids["validation"] or sids["train"] & sids["test"] or sids["validation"] & sids["test"])
    manifest = {"export_md5": export_md5, "eligible_trades": len(trades), "embargo_dropped": dropped,
                "trades": {k: len(v) for k, v in splits.items()}, "items": {k: len(v) for k, v in items.items()},
                "split_starts_ms": {k: (v[0]["plan"].created_ms if v else None) for k, v in splits.items()},
                "labels": {k: {lab: sum(1 for it in v if it.answer == lab) for lab in LABELS} for k, v in items.items()}}
    return {"items": items, "manifest": manifest}

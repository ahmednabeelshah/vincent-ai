"""Reusable audit rules distilled from defects confirmed in Rupaiyya's real records (2026-12-09).

Every rule generalises one confirmed defect so Vincent detects the same class of problem in *future* strategies,
backtests, scanner signals, decision logs and execution records, not only in the data it was found in.

Records are plain dicts in small, documented shapes (see ``SCHEMAS``) so any producer -- Rupaiyya's paper simulator,
a Databricks backtest export, the shadow tracker -- can be audited without importing its code. Source-code checks
(look-ahead, leakage, uncorrected parameter search, survivorship, missing costs/funding, reused hold-out) already live
in ``vincent.quant.research_audit`` and are exposed here as the ``source`` scope rather than re-implemented.

Rules only flag evidence; they never trade, never mutate the producer and never assert profitability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

SEVERITIES = ("high", "medium", "low", "info")

SCHEMAS: Dict[str, Dict[str, str]] = {
    "execution": {
        "id": "position/plan identifier", "side": "+1 long / -1 short (or 'LONG'/'SHORT')",
        "entry": "planned entry", "sl": "planned stop", "tp1": "first target", "fill": "actual entry fill (None if unfilled)",
        "exit_label": "terminal label: sl|tp1|tp2|close|...", "realized_r": "net realized R (None if open)",
        "approval_delay_s": "optional: plan creation -> approval", "cost_r": "optional: round-trip cost in R",
    },
    "signals": {
        "id": "signal id", "status": "terminal status/reason", "outcome_r": "R the producer scored",
        "shadow_r": "optional: shadow/counterfactual R", "actual_r": "optional: R claimed as actually realised",
        "exit": "optional: sl|tp1|tp2|...", "actionable": "optional bool; derived from status when absent",
    },
    "decisions": {
        "decisions": "list of {id, directional: bool, due_ms}", "outcomes": "list of {decision_id}",
        "as_of_ms": "time of the audit",
    },
    "lineage": {
        "plans": "list of {id, decision_id|None, created_ms, decision_ms|None, entry, decision_ref_price|None}",
        "known_decisions": "set/list of decision ids present in the decision store",
    },
    "research_report": {
        "status": "producer status string", "errors": "list of error strings (e.g. 'HTTP 401')",
        "n_trades": "int", "win_rate": "float|None", "gates": "list of {name, threshold, available}",
        "hypotheses_tested": "int", "hypotheses_kept": "int", "alpha": "float", "correction": "str|None",
        "min_trades_floor": "int|None", "holdout_uses": "int (times the hold-out informed a choice)",
        "claims_profit": "bool", "has_oos": "bool", "has_uncertainty": "bool",
    },
    "costs": {
        "round_trip_cost": "fraction of notional", "funding_included": "bool", "holding_hours": "float",
        "instrument": "'perp'|'spot'", "cost_model": "'constant'|'per_venue'|...",
    },
}


@dataclass(frozen=True)
class Hit:
    rule: str
    severity: str
    title: str
    count: int
    n: int
    evidence: str
    examples: List[str] = field(default_factory=list)
    origin: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule, "severity": self.severity, "title": self.title, "count": self.count, "n": self.n,
                "evidence": self.evidence, "examples": self.examples, "origin": self.origin}


@dataclass(frozen=True)
class Rule:
    id: str
    scope: str
    severity: str
    title: str
    origin: str                       # the confirmed defect this rule generalises
    fn: Callable[[Any, Dict[str, Any]], Optional[Hit]]

    def __call__(self, records: Any, **ctx) -> Optional[Hit]:
        return self.fn(records, ctx)


RULES: Dict[str, Rule] = {}


def rule(id: str, scope: str, severity: str, title: str, origin: str):
    assert severity in SEVERITIES and id not in RULES

    def deco(fn):
        def run(records, ctx):
            out = fn(records, ctx)
            if out is None:
                return None
            count, n, evidence, examples = out
            if not count:
                return None
            return Hit(id, ctx.get("severity_override", {}).get(id, severity), title, count, n, evidence,
                       [str(e) for e in examples[:5]], origin)
        RULES[id] = Rule(id, scope, severity, title, origin, run)
        return fn
    return deco


def _side(v) -> int:
    if isinstance(v, bool):
        raise ValueError(f"unknown side {v!r}")
    if v in (1, -1):
        return int(v)
    s = str(v).upper()
    if s in ("LONG", "BUY", "1", "+1"):
        return 1
    if s in ("SHORT", "SELL", "-1"):
        return -1
    raise ValueError(f"unknown side {v!r}")


def _f(x) -> Optional[Fraction]:
    if x is None or x == "":
        return None
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _filled(records):
    for r in records:
        if _f(r.get("fill")) is not None:
            yield r


# ---------------------------------------------------------------- execution records
@rule("EXE-FILL-BEYOND-STOP", "execution", "high", "Entry filled at or through the stop",
      "paper_trade_simulator.advance(): first fresh quote filled without a level check (64/232)")
def _fill_beyond_stop(recs, ctx):
    rs = list(_filled(recs))
    bad = [r["id"] for r in rs if _side(r["side"]) * (_f(r["fill"]) - _f(r["sl"])) <= 0]
    return len(bad), len(rs), f"{len(bad)}/{len(rs)} fills at/through the planned stop", bad


@rule("EXE-FILL-BEYOND-TP1", "execution", "high", "Entry filled at or through the first target",
      "paper_trade_simulator.advance(): reward already gone at entry (47/232)")
def _fill_beyond_tp1(recs, ctx):
    rs = list(_filled(recs))
    bad = [r["id"] for r in rs if _side(r["side"]) * (_f(r["fill"]) - _f(r["tp1"])) >= 0
           and _side(r["side"]) * (_f(r["fill"]) - _f(r["sl"])) > 0]
    return len(bad), len(rs), f"{len(bad)}/{len(rs)} fills at/through TP1 (stop not breached)", bad


@rule("EXE-LABEL-SIGN", "execution", "medium", "Exit label contradicts the sign of realised P&L",
      "exit_event() classifies against plan levels, not the fill (24/232)")
def _label_sign(recs, ctx):
    rs = [r for r in recs if r.get("realized_r") is not None and r.get("exit_label")]
    bad = [r["id"] for r in rs if (r["exit_label"] == "sl" and _f(r["realized_r"]) > 0)
           or (r["exit_label"] in ("tp1", "tp2") and _f(r["realized_r"]) < 0)]
    return len(bad), len(rs), f"{len(bad)}/{len(rs)} closed records with sl&R>0 or tp&R<0", bad


@rule("EXE-STOP-LOSS-BEYOND-1R", "execution", "medium", "Stop exits lose materially more than 1R",
      "signals: 42/42 SL_HIT below -1R (mean -1.3752); paper mean stop gap 78.8 bps")
def _sl_beyond(recs, ctx):
    tol = _f(ctx.get("sl_tolerance_r", "0.25"))
    rs = [r for r in recs if r.get("exit_label") == "sl" and r.get("realized_r") is not None]
    bad = [r["id"] for r in rs if _f(r["realized_r"]) < -1 - tol - (_f(r.get("cost_r")) or 0)]
    return len(bad), len(rs), f"{len(bad)}/{len(rs)} stop exits below -(1+{float(tol)})R after costs", bad


@rule("EXE-DELAY-DEGRADES", "execution", "medium", "Out-of-plan fills follow longer approval delays",
      "median approval delay 13.6 min (out-of-plan) vs 6.7 min (inside); expectancy -0.43 vs -0.20 R")
def _delay(recs, ctx):
    rs = [r for r in _filled(recs) if r.get("approval_delay_s") is not None]
    if len(rs) < 10:
        return None
    out = lambda r: (_side(r["side"]) * (_f(r["fill"]) - _f(r["sl"])) <= 0) or (_side(r["side"]) * (_f(r["fill"]) - _f(r["tp1"])) >= 0)  # noqa: E731
    a = sorted(_f(r["approval_delay_s"]) for r in rs if out(r))
    b = sorted(_f(r["approval_delay_s"]) for r in rs if not out(r))
    if not a or not b:
        return None
    med = lambda xs: (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2  # noqa: E731
    ratio = med(a) / med(b) if med(b) else None
    if ratio is None or ratio < _f(ctx.get("delay_ratio", "1.5")):
        return None
    return len(a), len(rs), (f"median approval delay {float(med(a)) / 60:.1f} min for out-of-plan fills vs "
                             f"{float(med(b)) / 60:.1f} min inside (x{float(ratio):.2f}); plans need a max-staleness guard"), []


@rule("EXE-CONSTANT-GEOMETRY", "execution", "info", "All plans share identical level geometry",
      "60/60/120 bps in all 1,088 plans: levels ignore volatility")
def _geometry(recs, ctx):
    rs = [r for r in recs if r.get("entry") and r.get("sl") and r.get("tp1")]
    if len(rs) < 20:
        return None
    shapes = {(round(abs(_f(r["sl"]) / _f(r["entry"]) - 1) * 10000), round(abs(_f(r["tp1"]) / _f(r["entry"]) - 1) * 10000))
              for r in rs}
    if len(shapes) != 1:
        return None
    s, t = next(iter(shapes))
    return len(rs), len(rs), f"every plan uses stop {s} bps / TP1 {t} bps regardless of instrument or volatility", []


# ---------------------------------------------------------------- scanner signals
_BEFORE_ACTION = ("BEFORE_ACTION", "ENTRY_WINDOW_CLOSED", "DISCONTINUED", "NOT_ACTIONABLE")


def _actionable(r) -> bool:
    if "actionable" in r:
        return bool(r["actionable"])
    return not any(t in str(r.get("status", "")).upper() for t in _BEFORE_ACTION)


@rule("SIG-SCORED-BEFORE-ACTION", "signals", "high", "Outcomes resolved before the user could act are scored",
      "signals: 155/203 closed were *_BEFORE_ACTION yet carry R; mean R -0.11 overall vs about -0.93 actionable")
def _before_action(recs, ctx):
    rs = [r for r in recs if r.get("outcome_r") is not None]
    bad = [r for r in rs if not _actionable(r) and _f(r["outcome_r"]) != 0]
    if not bad:
        return None
    all_mean = sum(_f(r["outcome_r"]) for r in rs) / len(rs)
    act = [_f(r["outcome_r"]) for r in rs if _actionable(r)]
    act_mean = sum(act) / len(act) if act else None
    return len(bad), len(rs), (f"{len(bad)}/{len(rs)} scored signals were not actionable; mean R {float(all_mean):+.4f} "
                               f"with them vs {('n/a' if act_mean is None else f'{float(act_mean):+.4f}')} actionable only"), \
        [r["id"] for r in bad]


@rule("SIG-STALE-PUBLICATION", "signals", "high", "Targets already hit before publication/action",
      "signals: 51 TP2_HIT_BEFORE_ACTION (+144 R) and 5 TP1: move completed before the signal was usable")
def _stale_pub(recs, ctx):
    rs = [r for r in recs if r.get("status")]
    bad = [r["id"] for r in rs if "TP" in str(r["status"]).upper() and "BEFORE_ACTION" in str(r["status"]).upper()]
    share = Fraction(len(bad), len(rs)) if rs else 0
    if share < _f(ctx.get("stale_share", "0.02")):
        return None
    return len(bad), len(rs), f"{len(bad)}/{len(rs)} signals hit a profit target before they could be acted on", bad


@rule("SIG-ACTUAL-COPIES-SHADOW", "signals", "high", "'Actual' outcomes are copies of shadow outcomes",
      "signals: actual_outcome_r == shadow_outcome_r for 206/206")
def _copy(recs, ctx):
    rs = [r for r in recs if r.get("actual_r") is not None and r.get("shadow_r") is not None]
    if len(rs) < 5:
        return None
    same = [r["id"] for r in rs if _f(r["actual_r"]) == _f(r["shadow_r"])]
    if len(same) != len(rs):
        return None
    return len(same), len(rs), f"actual == shadow in {len(same)}/{len(rs)}: no independent realised series exists", []


# ---------------------------------------------------------------- decision/outcome coverage
@rule("DEC-OVERDUE-NO-OUTCOME", "decisions", "medium", "Directional decisions past their horizon have no outcome",
      "OKX 5m shadow: 12 overdue directional decisions without outcomes (survivorship risk)")
def _overdue(bundle, ctx):
    have = {o["decision_id"] for o in bundle.get("outcomes", [])}
    now = bundle["as_of_ms"]
    due = [d for d in bundle.get("decisions", []) if d.get("directional") and d.get("due_ms") is not None and d["due_ms"] <= now]
    bad = [d["id"] for d in due if d["id"] not in have]
    return len(bad), len(due), f"{len(bad)}/{len(due)} due directional decisions have no outcome", bad


@rule("DEC-ORPHAN-OUTCOME", "decisions", "high", "Outcomes without a recorded decision",
      "reconciliation invariant (0 found on OKX shadow, kept as a guard)")
def _orphan(bundle, ctx):
    ids = {d["id"] for d in bundle.get("decisions", [])}
    outs = bundle.get("outcomes", [])
    bad = [o["decision_id"] for o in outs if o["decision_id"] not in ids]
    return len(bad), len(outs), f"{len(bad)}/{len(outs)} outcomes reference no stored decision", bad


# ---------------------------------------------------------------- lineage
@rule("LIN-MISSING-DECISION", "lineage", "high", "Plans cannot be traced to a stored decision",
      "1,005/1,088 paper plans lack their source decision document")
def _lineage(bundle, ctx):
    known = set(bundle.get("known_decisions", ()))
    plans = bundle.get("plans", [])
    bad = [p["id"] for p in plans if not p.get("decision_id") or p["decision_id"] not in known]
    return len(bad), len(plans), f"{len(bad)}/{len(plans)} plans have no resolvable source decision", bad


@rule("LIN-STALE-REFERENCE-PRICE", "lineage", "high", "Plan priced at a stale decision reference",
      "plans created median 1,946 s after decision_at with entry == decision reference price (83/83)")
def _stale_ref(bundle, ctx):
    limit_s = _f(ctx.get("max_plan_lag_s", 300))
    rs = [p for p in bundle.get("plans", []) if p.get("decision_ms") is not None and p.get("decision_ref_price") is not None]
    bad = [p["id"] for p in rs if Fraction(p["created_ms"] - p["decision_ms"], 1000) > limit_s
           and _f(p["entry"]) == _f(p["decision_ref_price"])]
    return len(bad), len(rs), (f"{len(bad)}/{len(rs)} plans created > {float(limit_s):.0f} s after the decision still use "
                               "the decision's reference price as entry"), bad


# ---------------------------------------------------------------- research reports / screens
@rule("RES-UNREACHABLE-GATE", "research_report", "high", "Screening gate can never pass",
      "independent_archive_research.py:213 requires >= 10 markets with 3 symbols configured")
def _gate(rep, ctx):
    gates = rep.get("gates", [])
    bad = [g["name"] for g in gates if g.get("available") is not None and _f(g["threshold"]) > _f(g["available"])]
    return len(bad), len(gates), "; ".join(f"{g['name']}: needs {g['threshold']}, at most {g['available']} possible"
                                            for g in gates if g["name"] in bad), bad


@rule("RES-MULTIPLE-TESTING", "research_report", "high", "Selection from many hypotheses without correction",
      "402,523 hypotheses, 763 kept at alpha 0.05 (~20,126 false positives expected); 144-config grids ranked by max")
def _mt(rep, ctx):
    m, kept = rep.get("hypotheses_tested"), rep.get("hypotheses_kept")
    if not m or m < 2 or rep.get("correction"):
        return None
    alpha = _f(rep.get("alpha", "0.05"))
    expected_fp = alpha * m
    ev = f"{m} hypotheses at alpha {float(alpha)} with no correction: ~{float(expected_fp):.0f} false positives expected"
    if kept is not None:
        ev += f" vs {kept} kept"
    return 1, 1, ev, []


@rule("RES-SMALL-SAMPLE", "research_report", "medium", "Acceptance floor too small for the claim",
      "SCALP_5M_HANDOFF.md:34 accepts strategies with >= 30 trades")
def _small(rep, ctx):
    floor = rep.get("min_trades_floor")
    need = int(ctx.get("min_trades", 100))
    if floor is None or floor >= need:
        return None
    return 1, 1, f"trade floor {floor} < {need}: per-strategy estimates are dominated by noise", []


@rule("RES-ZERO-TRADE-METRICS", "research_report", "medium", "Metrics reported for zero trades",
      "latest_weekly_report.json:12-13: zero trades with win_rate 0.0 instead of null")
def _zero(rep, ctx):
    if rep.get("n_trades") == 0 and rep.get("win_rate") is not None:
        return 1, 1, f"n_trades 0 but win_rate {rep['win_rate']!r} (undefined, must be null)", []
    return None


@rule("RES-STATUS-HIDES-ERROR", "research_report", "high", "Status 'ok' despite upstream errors",
      "latest_weekly_report.json:6: HTTP 401 recorded while status is 'ok'")
def _status(rep, ctx):
    errs = rep.get("errors") or []
    if errs and str(rep.get("status", "")).lower() in ("ok", "success", "passed", "green"):
        return len(errs), len(errs), f"status {rep['status']!r} with errors: {', '.join(map(str, errs[:3]))}", []
    return None


@rule("RES-REUSED-HOLDOUT", "research_report", "medium", "Hold-out reused for selection",
      "scalp_5m_calibration.py:130, validate_intraday_backtests.py:64, mass_quant_v2_backtest.py:133")
def _holdout(rep, ctx):
    u = rep.get("holdout_uses")
    if u is None or u <= 1:
        return None
    return u, u, f"hold-out informed {u} decisions; it is no longer out-of-sample", []


@rule("RES-UNSUPPORTED-PROFIT-CLAIM", "research_report", "high", "Profitability claimed without OOS evidence and uncertainty",
      "research claims ranked on in-sample PF with no confidence interval")
def _claim(rep, ctx):
    if not rep.get("claims_profit"):
        return None
    missing = [k for k in ("has_oos", "has_uncertainty") if not rep.get(k)]
    if rep.get("hypotheses_tested", 1) > 1 and not rep.get("correction"):
        missing.append("multiple_testing_correction")
    if not missing:
        return None
    return len(missing), 3, "profit claim lacks: " + ", ".join(missing), missing


# ---------------------------------------------------------------- cost model
@rule("CST-NO-FUNDING", "costs", "medium", "Perpetual returns exclude funding",
      "mass_quant_v2_backtest.py:35, independent_archive_research.py:42; composite outcomes funding_included=false")
def _funding(c, ctx):
    if c.get("instrument", "perp") == "perp" and not c.get("funding_included") and float(c.get("holding_hours", 0)) >= 1:
        return 1, 1, f"perp held {c.get('holding_hours')} h with funding omitted", []
    return None


@rule("CST-UNREALISTIC", "costs", "high", "Round-trip cost below a realistic taker floor",
      "paper costs total 81 R vs +9.8 R gross: cost assumptions decide the sign of results")
def _cost(c, ctx):
    rt = _f(c.get("round_trip_cost"))
    floor = _f(ctx.get("min_round_trip_cost", "0.0010"))   # 2 x 5 bps taker, before slippage
    if rt is None:
        return 1, 1, "no transaction cost modelled", []
    if rt < floor:
        return 1, 1, f"round-trip cost {float(rt) * 100:.3f}% < floor {float(floor) * 100:.3f}%", []
    return None


# ---------------------------------------------------------------- runners
def rules_for(scope: str) -> List[Rule]:
    return [r for r in RULES.values() if r.scope == scope]


def run_scope(scope: str, records: Any, **ctx) -> List[Hit]:
    hits = []
    for r in rules_for(scope):
        try:
            h = r(records, **ctx)
        except KeyError as exc:
            raise ValueError(f"{r.id}: record is missing required field {exc.args[0]!r} "
                             f"(schema: {SCHEMAS[scope]})") from None
        if h is not None:
            hits.append(h)
    return hits


def audit(bundle: Dict[str, Any], **ctx) -> Dict[str, Any]:
    """Run every rule whose scope is present in ``bundle``. ``source`` maps paths to text and delegates to research_audit."""
    hits: List[Hit] = []
    for scope in SCHEMAS:
        if scope in bundle:
            hits += run_scope(scope, bundle[scope], **ctx)
    source_findings: List[Dict[str, Any]] = []
    if "source" in bundle:
        from vincent.quant import research_audit
        for path, text in bundle["source"].items():
            source_findings += research_audit.audit_source(path, text)
    order = {s: i for i, s in enumerate(SEVERITIES)}
    hits.sort(key=lambda h: (order[h.severity], h.rule))
    return {"hits": [h.as_dict() for h in hits], "source_findings": source_findings,
            "counts": {s: sum(1 for h in hits if h.severity == s) for s in SEVERITIES},
            "rules_evaluated": sorted(r.id for s in SCHEMAS if s in bundle for r in rules_for(s))}


# ---------------------------------------------------------------- adapters
def execution_records_from_snapshot(snap) -> List[Dict[str, Any]]:
    """Normalise a supervision Snapshot (e.g. the real Rupaiyya export) into ``execution`` records."""
    from vincent.quant.supervision.execution import analyze
    res = analyze(snap)
    out = []
    for row in res["positions"]:
        plan = snap.plans.get(row["signal_id"])
        if plan is None:
            continue
        ev = snap.events.get((row["signal_id"], row["user"]), {})
        fill = ev["entry"].details.get("price") if "entry" in ev else None
        label = next((k for k in ("sl", "tp2", "close") if k in ev), None)
        out.append({"id": row["signal_id"], "side": plan.side, "entry": plan.entry, "sl": plan.sl, "tp1": plan.tp1,
                    "fill": fill, "exit_label": label, "realized_r": row.get("realized_r"),
                    "cost_r": row.get("cost_r"),
                    "approval_delay_s": (Fraction(row["approval_delay_ms"], 1000) if "approval_delay_ms" in row else None)})
    return out


def as_iterable(x: Iterable) -> Sequence:   # small helper for callers passing generators
    return list(x)

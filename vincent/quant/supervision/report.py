"""Structured, advisory-only supervision report.

:func:`supervise` runs the read-only pipeline (snapshot → execution audit → exposure → attribution → anomalies)
and turns the results into recommendations for a human operator. Every recommendation cites the figures it rests
on; it is published only if each cited figure's two independent calculations agree, otherwise it is kept with
``status = "withheld_unverified"`` and the mismatch is reported. Recommendations describe what to *review*; they
never contain orders, order sizes, approvals or parameter values, and the report's ``automated_actions`` is
always empty. Strategy questions are routed to Rupaiyya's own research workstream rather than answered here.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Union

from ..tasks import rupaiyya_ref
from . import anomaly, attribution, execution, exposure
from .snapshot import Snapshot, load_snapshot, verify_schema
from .verify import Figure

REPORT_VERSION = "1"
CAPABILITIES = {"place_orders": False, "cancel_or_amend_orders": False, "approve_or_reject_plans": False,
                "modify_strategy_or_parameters": False, "write_rupaiyya_storage": False, "network_access": False}
OWNER = "human operator (Rupaiyya)"

# Review thresholds: when a figure crosses one, a recommendation is raised for a person to look at.
POLICY = {
    "slot_usage_warn_pct": Fraction(80),
    "symbol_share_warn_pct": Fraction(25), "symbol_share_min_open": 4,
    "cluster_share_warn_pct": Fraction(50),
    "side_crowding_pct": Fraction(80), "side_crowding_min_open": 5,
    "entry_slippage_warn_bps": Fraction(5),
    "stop_gap_warn_bps": Fraction(10),
    "fill_rate_warn_pct": Fraction(50),
    "cost_share_warn": Fraction(1, 2),
    "segment_min_trades": 10,
}

CONVENTIONS = [
    "Paper positions have no size: exposure is in equal-notional units (one live position = one unit) and in R.",
    "R = simulator realized R: net return / (|plan entry − plan SL| / plan entry), costs 4.5 bps entry + 16.5 bps exit.",
    "Equity path for drawdown: one unit per trade in close-time order, not compounded (100 + cumulative net %).",
    "Sharpe / Sortino per trade, not annualised; VaR / ES historical at 95 % on per-trade net %.",
    "A quote counts only if the simulator would use it: futures, <= 120 s old at as_of, >= 3 distinct venues.",
    "Users appear only as salted SHA-256 pseudonyms (u_…); no account identifiers are reported.",
]


def _j(x: Any) -> Any:
    if isinstance(x, Fraction):
        return str(x) if x.denominator == 1 else repr(float(x))
    if isinstance(x, Figure):
        return x.to_dict()
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if hasattr(x, "to_dict"):
        return x.to_dict()
    return x


class _Recs:
    def __init__(self, figures: Dict[str, Figure]):
        self.figures = figures
        self.items: List[Dict[str, Any]] = []

    def add(self, rid: str, severity: str, category: str, finding: str, review: str, evidence=(), refs=()):
        ev = [self.figures[n] for n in evidence if n in self.figures]
        ok = all(f.agree for f in ev)
        self.items.append({
            "id": rid, "severity": severity, "category": category, "finding": finding, "suggested_review": review,
            "evidence": [{"name": f.name, "value": f.display, "unit": f.unit, "agree": f.agree} for f in ev],
            "refs": list(refs)[:50], "owner": OWNER, "automated_action": None,
            "status": "verified" if ok else "withheld_unverified"})

    def fig(self, name: str) -> Optional[Fraction]:
        f = self.figures.get(name)
        return f.fraction() if f is not None and f.defined and f.agree else None


def _recommend(snap: Snapshot, ex: Dict[str, Any], xp: Dict[str, Any], at: Dict[str, Any], an: Dict[str, Any],
               figures: Dict[str, Figure], cross: Optional[Dict[str, Any]], schema: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    R = _Recs(figures)
    P = POLICY
    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

    if schema and schema.get("available") and not schema.get("all_found"):
        bad = [k for k, v in schema["rules"].items() if not v["found"]]
        R.add("INTEGRITY-SCHEMA-PIN", "critical", "data_integrity",
              f"Pinned Rupaiyya rules not found at {schema['commit']}: {', '.join(bad)}.",
              "Re-pin Vincent's Rupaiyya reference before relying on this report.")
    snap_err = snap.errors()
    if snap_err:
        codes = sorted({i.code for i in snap_err})
        R.add("INTEGRITY-SNAPSHOT", "high", "data_integrity",
              f"{len(snap_err)} snapshot rows are invalid, duplicated with conflicts or orphaned ({', '.join(codes)}); they are excluded.",
              "Check the export from Rupaiyya; figures below cover only the valid rows.",
              refs=[f"{i.table}:{i.ref}" for i in snap_err])
    life = [i for i in ex["issues"] if i.severity == "error" and i.code != "recorded_return_mismatch"]
    if life:
        R.add("EXECUTION-LIFECYCLE", "high", "execution",
              f"{len(life)} lifecycle / fill inconsistencies against the pinned simulator ({', '.join(sorted({i.code for i in life}))}).",
              "Inspect these positions' event history in Rupaiyya; affected trades are excluded from attribution.",
              refs=[i.ref for i in life])
    mism = [i for i in ex["issues"] if i.code == "recorded_return_mismatch"]
    if mism:
        R.add("EXECUTION-RECORDED-RETURNS", "critical", "execution",
              f"{len(mism)} stored realized R / net return values differ from the independent recomputation by more than 1e-8.",
              "Treat Rupaiyya's stored outcomes for these trades as unreliable until reconciled.",
              ["recorded_return_consistency_pct"], [i.ref for i in mism])
    if cross and cross.get("mismatches"):
        R.add("EXECUTION-PINNED-REPLAY", "critical", "execution",
              f"{len(cross['mismatches'])} stored outcomes differ from a replay through the pinned simulator code.",
              "Reconcile the simulator version that produced these outcomes with the pinned commit.",
              refs=[f"{m['signal_id']}/{m['user']}" for m in cross["mismatches"]])

    if xp["blind"]:
        R.add("MONITORING-BLIND-POSITIONS", "high", "monitoring",
              f"{len(xp['blind'])} open positions have no fresh multi-venue quote at as_of, so the simulator cannot check their stops.",
              "Check the common price feed (freshness, venue count) for these symbols.", ["open_positions"], xp["blind"])
    if xp["overdue"]:
        R.add("MONITORING-OVERDUE", "medium", "monitoring",
              f"{len(xp['overdue'])} live positions are past their plan expiry but not yet closed or expired.",
              "Confirm the paper simulator workflow is running on schedule.", refs=xp["overdue"])
    if xp["pending_exit"]:
        R.add("MONITORING-PENDING-EXIT", "info", "monitoring",
              f"{len(xp['pending_exit'])} open positions' fresh marks already cross SL/TP2; the next simulator run should close them.",
              "No action unless they remain open after the next run.", refs=[p["ref"] for p in xp["pending_exit"]])
    for i in xp["issues"]:
        if i.code == "slot_cap_exceeded":
            R.add("EXPOSURE-SLOT-CAP-EXCEEDED", "critical", "exposure", f"{i.detail} for {i.ref}.",
                  "The server-side 30-slot cap appears bypassed; investigate the decision path.", refs=[i.ref])
    su = R.fig("max_slot_usage_pct")
    if su is not None and su >= P["slot_usage_warn_pct"]:
        R.add("EXPOSURE-SLOT-USAGE", "medium", "exposure",
              f"A user is at {float(su):.0f}% of the 30 concurrent paper slots; further approvals will be refused near the cap.",
              "Review whether the remaining capacity matches the user's intent.", ["max_slot_usage_pct"])
    n_open = R.fig("open_positions") or 0
    ms = R.fig("max_symbol_share_pct")
    if ms is not None and n_open >= P["symbol_share_min_open"] and ms > P["symbol_share_warn_pct"]:
        R.add("EXPOSURE-SYMBOL-CONCENTRATION", "medium", "exposure",
              f"{xp['top_symbol']} holds {float(ms):.1f}% of open units (Herfindahl {figures['symbol_hhi'].display}).",
              "Review single-name concentration before approving more plans on this symbol.",
              ["max_symbol_share_pct", "symbol_hhi"])
    cs = R.fig("largest_correlated_cluster_share_pct")
    if cs is not None and cs > P["cluster_share_warn_pct"] and len(xp["clusters"][0]["symbols"]) > 1:
        R.add("EXPOSURE-CORRELATED-CLUSTER", "medium", "exposure",
              f"{float(cs):.1f}% of open units sit in one correlated cluster ({', '.join(xp['clusters'][0]['symbols'])}; ρ >= {xp['corr_threshold']}).",
              "Treat these positions as one risk when reviewing exposure.",
              ["largest_correlated_cluster_share_pct"] + [f.name for f in figures.values() if f.name.startswith("corr[")])
    ls = R.fig("long_share_pct")
    if ls is not None and n_open >= P["side_crowding_min_open"] and (ls >= P["side_crowding_pct"] or ls <= 100 - P["side_crowding_pct"]):
        R.add("EXPOSURE-DIRECTIONAL-CROWDING", "medium", "exposure",
              f"Open book is {float(ls):.0f}% long ({figures['net_units'].display} net units): a broad market move hits most positions together.",
              "Review directional exposure as a single market bet.", ["long_share_pct", "net_units", "total_risk_to_stop_r"])

    beyond = [i for i in ex["issues"] if i.code in ("entry_beyond_stop", "entry_beyond_tp1")]
    if beyond:
        entered = ex["counts"]["entered"] or 1
        R.add("EXECUTION-FILL-OUTSIDE-PLAN", "high", "execution",
              f"{sum(i.code == 'entry_beyond_stop' for i in beyond)} of {entered} simulated entries filled at/through the "
              f"stop and {sum(i.code == 'entry_beyond_tp1' for i in beyond)} at/through TP1: the simulator accepts the first "
              "fresh quote without checking it against the plan, so these trades do not test the plan as designed.",
              "Treat paper results containing these fills as unrepresentative; the fill rule (and approving plans long after "
              "they were created) is for Rupaiyya's owners to review.",
              ["mean_entry_slippage_bps", "median_entry_slippage_bps", "expectancy_r_fills_inside_plan",
               "expectancy_r_fills_outside_plan", "median_approval_delay_min_inside_plan",
               "median_approval_delay_min_outside_plan"], [i.ref for i in beyond])
    lab = [i for i in ex["issues"] if i.code == "exit_label_sign_mismatch"]
    if lab:
        R.add("EXECUTION-EXIT-LABELS", "medium", "execution",
              f"{len(lab)} exits are labelled against plan levels but have the opposite sign of P&L "
              "(profitable 'sl' or losing 'tp2' exits), so SL/TP hit rates misdescribe results.",
              "Use realized R, not exit labels, when reading hit rates.", refs=[i.ref for i in lab])
    sl = R.fig("mean_entry_slippage_bps")
    if sl is not None and sl > P["entry_slippage_warn_bps"]:
        R.add("EXECUTION-ENTRY-SLIPPAGE", "medium", "execution",
              f"Simulated entries fill on average {float(sl):.2f} bps worse than plan entry (first fresh quote after arming).",
              "Account for this drift when reading paper results; it is not in the plan's R.",
              ["mean_entry_slippage_bps", "median_entry_slippage_bps"])
    gap = R.fig("mean_stop_gap_bps")
    if gap is not None and gap > P["stop_gap_warn_bps"]:
        R.add("EXECUTION-STOP-GAPS", "medium", "execution",
              f"Stops fill on average {float(gap):.2f} bps beyond the stop level (quotes are sampled, not continuous).",
              "Losses can exceed 1R by this margin; reflect it when sizing real risk.", ["mean_stop_gap_bps"])
    fr = R.fig("fill_rate_pct")
    if fr is not None and fr < P["fill_rate_warn_pct"]:
        R.add("EXECUTION-FILL-RATE", "low", "execution",
              f"Only {float(fr):.1f}% of finished plans received an entry before expiry.",
              "Check quote availability for armed plans.", ["fill_rate_pct"])

    if not at.get("trades"):
        R.add("PERFORMANCE-NO-DATA", "info", "performance", "No verified closed trades to attribute.", "None.")
    else:
        n = len(at["trades"])
        if not at["sample_ok"]:
            R.add("PERFORMANCE-INSUFFICIENT-SAMPLE", "info", "performance",
                  f"{n} verified closed trades (< {at['min_sample']}); performance figures are descriptive only.",
                  "Draw no conclusions about the strategy's edge from this sample.", ["portfolio.trades"])
        ex_r = R.fig("portfolio.expectancy_r")
        t = R.fig("portfolio.mean_r_t_stat")
        if at["sample_ok"] and ex_r is not None and ex_r <= 0:
            significant = t is not None and t <= -2
            R.add("PERFORMANCE-NEGATIVE-EXPECTANCY", "high" if significant else "medium", "performance",
                  f"Expectancy after costs is {figures['portfolio.expectancy_r'].display} R over {n} trades "
                  f"(t = {figures['portfolio.mean_r_t_stat'].display or 'n/a'}; "
                  + ("significantly below zero)." if significant else "not statistically distinguishable from zero)."),
                  "Refer to Rupaiyya's research workstream; Vincent does not change strategies.",
                  ["portfolio.expectancy_r", "portfolio.mean_r_t_stat", "portfolio.total_r"])
        tot, cost = R.fig("portfolio.total_r"), R.fig("portfolio.cost_r")
        if tot is not None and cost is not None and tot + cost > 0 and cost / (tot + cost) > P["cost_share_warn"]:
            R.add("PERFORMANCE-COST-DRAG", "medium", "performance",
                  f"Costs ({figures['portfolio.cost_r'].display} R) equal {float(100 * cost / (tot + cost)):.0f}% of the gross "
                  f"result before costs ({float(tot + cost):.4f} R).",
                  "Refer cost sensitivity to Rupaiyya's research workstream.", ["portfolio.cost_r", "portfolio.total_r"])
        for dim, groups in at["groups"].items():
            for key, figs in groups.items():
                d = {f.name.split(".", 1)[1]: f for f in figs}
                cnt, e = d["trades"].fraction(), d["expectancy_r"].fraction()
                if (cnt is not None and cnt >= P["segment_min_trades"] and e is not None and e < 0
                        and ex_r is not None and ex_r > 0 and len(groups) > 1):
                    R.add(f"PERFORMANCE-SEGMENT-{dim}={key}", "low", "performance",
                          f"Segment {dim}={key} has negative expectancy ({d['expectancy_r'].display} R over {int(cnt)} trades) while the portfolio is positive.",
                          "Flag for Rupaiyya's research workstream (multiple segments are compared, so expect some by chance).",
                          [f.name for f in figs])

    if an["drift"]["flag"]:
        R.add("ANOMALY-PERFORMANCE-DRIFT", "medium", "anomaly",
              f"The last {an['drift']['recent']} trades' mean R is {figures['drift.recent_mean_r_z'].display} standard errors below the earlier baseline.",
              "Check for a regime or data change before trusting recent paper results.", ["drift.recent_mean_r_z"])
    if an["streak"]["flag"]:
        R.add("ANOMALY-LOSING-STREAK", "medium", "anomaly",
              f"A run of {an['streak']['longest']} consecutive losses has probability {figures['streak.p_value'].display} at the observed loss rate.",
              "Check whether these losses share a cause (symbol, time, feed).", ["streak.longest_losing_run", "streak.p_value"])
    for kind, o in an["outliers"].items():
        if o["flags"]:
            R.add(f"ANOMALY-OUTLIER-{kind}", "low", "anomaly",
                  f"{len(o['flags'])} {kind} observations beyond modified z 3.5.",
                  "Inspect these records individually.",
                  [f"outlier.{kind}.median", f"outlier.{kind}.mad"] + [fl["figure"].name for fl in o["flags"]],
                  [fl["ref"] for fl in o["flags"]])
    if an["signal_issues"]:
        R.add("ANOMALY-SIGNAL-CONSISTENCY", "medium", "data_integrity",
              f"{len(an['signal_issues'])} signals / plans disagree with the pinned scanner rules or with each other "
              f"({', '.join(sorted({i.code for i in an['signal_issues']}))}).",
              "Confirm the scanner and plan writer ran at the pinned configuration.",
              refs=[i.ref for i in an["signal_issues"]])

    disagree = [f.name for f in figures.values() if not f.agree]
    if disagree:
        R.add("VERIFICATION-MISMATCH", "critical", "verification",
              f"{len(disagree)} figures disagree between their two independent implementations.",
              "Do not act on recommendations citing them; report the inputs for investigation.", disagree)
    R.items.sort(key=lambda r: (sev_order[r["severity"]], r["id"]))
    return R.items


def supervise(snapshot: Union[Snapshot, Mapping[str, Any]], cross_check: bool = False, check_pins: bool = True,
              corr_threshold: Fraction = Fraction(7, 10)) -> Dict[str, Any]:
    """Run the full read-only supervision pipeline and return a JSON-serialisable report."""
    snap = snapshot if isinstance(snapshot, Snapshot) else load_snapshot(snapshot)
    schema = verify_schema() if check_pins else None
    ex = execution.analyze(snap, cross_check=cross_check)
    xp = exposure.analyze(snap, corr_threshold)
    at = attribution.analyze(ex, snap)
    an = anomaly.analyze(snap, ex, at)

    all_figs: List[Figure] = list(ex["figures"]) + [f for r in ex["positions"] for f in r["figures"]]
    all_figs += xp["figures"] + at["figures"] + at.get("identities", [])
    all_figs += [f for g in at["groups"].values() for figs in g.values() for f in figs]
    all_figs += an["figures"]
    named: Dict[str, Figure] = {}
    for f in all_figs:
        named.setdefault(f.name, f)
    recs = _recommend(snap, ex, xp, at, an, named, ex.get("rupaiyya_cross_check"), schema)

    issues = list(snap.issues) + ex["issues"] + xp["issues"] + an["signal_issues"]
    return _j({
        "report_version": REPORT_VERSION,
        "boundary": "advisory_only",
        "capabilities": CAPABILITIES,
        "automated_actions": [],
        "rupaiyya": {"repository": rupaiyya_ref.REPOSITORY, "commit": rupaiyya_ref.COMMIT, "schema_pins": schema,
                     "pinned_replay": ex.get("rupaiyya_cross_check")},
        "snapshot": {"sha256": snap.input_sha256, "as_of_ms": snap.as_of_ms, "counts": dict(snap.counts)},
        "conventions": CONVENTIONS,
        "policy": POLICY,
        "verification": {"figures": len(all_figs), "agree": sum(f.agree for f in all_figs),
                         "defined": sum(f.defined for f in all_figs), "disagree": [f.name for f in all_figs if not f.agree]},
        "portfolio_risk": {"figures": xp["figures"], "by_symbol": xp["by_symbol"], "per_user_live": xp["per_user"],
                           "clusters": xp["clusters"], "blind": xp["blind"], "overdue": xp["overdue"],
                           "pending_exit": xp["pending_exit"], "symbols_without_history": xp["symbols_without_history"]},
        "execution_quality": {"figures": ex["figures"], "counts": ex["counts"],
                              "positions": [{k: v for k, v in r.items() if k not in ("cross_case",)} for r in ex["positions"]]},
        "attribution": {"figures": at["figures"], "groups": at["groups"], "identities": at.get("identities", []),
                        "excluded": at["excluded"], "sample_ok": at.get("sample_ok", False)},
        "anomalies": {"figures": an["figures"], "drift_flag": an["drift"]["flag"], "streak_flag": an["streak"]["flag"],
                      "outliers": {k: [{"ref": fl["ref"], "value": fl["value"]} for fl in o["flags"]] for k, o in an["outliers"].items()}},
        "issues": issues,
        "recommendations": recs,
    })


def render_text(report: Dict[str, Any]) -> str:
    """Short human-readable summary of a report."""
    v = report["verification"]
    lines = [f"Vincent supervision report — advisory only (Rupaiyya {report['rupaiyya']['commit']}, snapshot {report['snapshot']['sha256'][:12]})",
             f"Figures: {v['figures']} computed, {v['agree']} independently verified, {len(v['disagree'])} mismatches.", ""]
    for r in report["recommendations"]:
        tag = "" if r["status"] == "verified" else " [WITHHELD: unverified]"
        lines.append(f"[{r['severity'].upper()}] {r['id']}{tag}: {r['finding']}")
        lines.append(f"    review: {r['suggested_review']}")
        for e in r["evidence"]:
            lines.append(f"    · {e['name']} = {e['value']} {e['unit']}".rstrip())
    return "\n".join(lines)

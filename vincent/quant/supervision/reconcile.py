"""Re-runnable, read-only reconciliation of Rupaiyya's decision, outcome, signal and plan stores.

The SQL below is exactly what produced ``data/rupaiyya_real/reconciliation_20261209.json`` (section
``signals_and_decisions``). Each statement is a single SELECT (``assert_read_only`` enforces it) to be run through the
Supabase connector; ``evaluate`` turns the returned aggregate rows into audit-rule findings so a later run can be
compared with the pinned baseline. Vincent never writes to Supabase.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

_BATCH_ROWS = ("select e from rupaiyya_documents, jsonb_array_elements(case when jsonb_typeof(payload->'json')='string' "
               "then (payload->>'json')::jsonb else payload->'json' end) e where collection='paper_composite_outcome_batches'")

QUERIES: Dict[str, str] = {
    "okx_shadow_coverage": """
with d as (select payload p from rupaiyya_documents where collection='okx_5m_shadow_decisions'),
o as (select payload p from rupaiyya_documents where collection='okx_5m_shadow_outcomes')
select (select count(*) from d) decisions,
 (select count(*) from d where p->>'side' in ('LONG','SHORT')) directional,
 (select count(*) from o) outcomes,
 (select count(*) from o where not exists (select 1 from d where d.p->>'symbol'=o.p->>'symbol'
    and d.p->>'entry_bar_ms'=o.p->>'entry_bar_ms')) outcomes_without_decision,
 (select count(*) from d where p->>'side' in ('LONG','SHORT') and not exists (select 1 from o
    where o.p->>'symbol'=d.p->>'symbol' and o.p->>'entry_bar_ms'=d.p->>'entry_bar_ms')) directional_without_outcome,
 (select count(*) from d where p->>'side' in ('LONG','SHORT') and (p->>'entry_bar_ms')::bigint + 3600000 <= (extract(epoch from now())*1000)::bigint
    and not exists (select 1 from o where o.p->>'symbol'=d.p->>'symbol' and o.p->>'entry_bar_ms'=d.p->>'entry_bar_ms')) overdue_without_outcome""",
    "composite_batches": f"""
with r as ({_BATCH_ROWS})
select count(*) rows, count(distinct e->>'id') distinct_ids, count(distinct e->>'decision_id') decisions,
 count(*) filter (where (e->>'funding_included')::boolean) funding_true,
 count(*) filter (where (e->>'exit_bar_open')::bigint - (e->>'entry_bar_open')::bigint <> ((e->>'horizon_hours')::int - 1) * 3600) bad_geometry
from r""",
    "signals_scoring": """
with s as (select payload p from rupaiyya_documents where collection='signals')
select count(*) n,
 count(*) filter (where p->>'global_status' ilike '%before_action%' or p->>'close_reason' ilike '%before_action%'
                  or p->>'global_status'='DISCONTINUED') not_actionable,
 count(*) filter (where p ? 'actual_outcome_r' and p ? 'shadow_outcome_r' and p->'actual_outcome_r' = p->'shadow_outcome_r') actual_eq_shadow,
 count(*) filter (where p ? 'actual_outcome_r' and p ? 'shadow_outcome_r') both_present,
 count(*) filter (where p->>'global_status'='SL_HIT' and (p->>'actual_outcome_r')::numeric < -1) sl_below_minus_1r,
 count(*) filter (where p->>'global_status'='SL_HIT') sl_hits
from s""",
    "plan_lineage": """
select (select count(*) from rupaiyya_paper_plans) plans,
 (select count(*) from rupaiyya_paper_plans pl where not exists (select 1 from rupaiyya_documents d
    where d.collection='paper_composite_decisions' and d.document_id=pl.signal_id)) plans_without_decision""",
    "institutional_book": """
select revision, committed_at::text committed_at, round(extract(epoch from now()-committed_at))::bigint age_s,
 (select count(*) from rupaiyya_institutional_paper_ticks) ticks from rupaiyya_institutional_paper_book""",
}

BASELINE_20261209 = {
    "okx_shadow_coverage": {"decisions": 8493, "directional": 630, "outcomes": 616, "outcomes_without_decision": 0,
                            "directional_without_outcome": 14, "overdue_without_outcome": 12},
    "composite_batches": {"rows": 63527, "distinct_ids": 63527, "decisions": 5400, "funding_true": 0, "bad_geometry": 0},
    "signals_scoring": {"n": 206, "actual_eq_shadow": 206, "both_present": 206, "sl_hits": 42, "sl_below_minus_1r": 42},
    "plan_lineage": {"plans": 1088, "plans_without_decision": 1005},
    "institutional_book": {"revision": 1, "ticks": 2},
}

_WRITE = re.compile(r"\b(insert|update|delete|drop|alter|grant|revoke|truncate|create|copy|call|do|vacuum|"
                    r"comment|lock|refresh|reindex|cluster|security|set\s+role|pg_\w*(?:read|write|file|ls|exec)\w*|lo_\w+|dblink\w*)\b",
                    re.I)


def assert_read_only(sql: str) -> str:
    body = re.sub(r"--[^\n]*", "", sql).strip().rstrip(";")
    if ";" in body:
        raise ValueError("multiple statements")
    if not re.match(r"(?is)^\s*(with|select)\b", body):
        raise ValueError("not a SELECT")
    if _WRITE.search(body):
        raise ValueError(f"forbidden keyword: {_WRITE.search(body).group(0)}")
    return body


for _q in QUERIES.values():
    assert_read_only(_q)


def evaluate(results: Dict[str, Dict[str, Any]], stale_after_s: int = 900) -> List[Dict[str, Any]]:
    """Map one row per query to findings (rule id, count, n, evidence). Missing sections are reported, not guessed."""
    f: List[Dict[str, Any]] = []

    def add(rule, sev, count, n, ev):
        if count:
            f.append({"rule": rule, "severity": sev, "count": int(count), "n": int(n), "evidence": ev})

    o = results.get("okx_shadow_coverage")
    if o:
        add("DEC-OVERDUE-NO-OUTCOME", "medium", o["overdue_without_outcome"], o["directional"],
            f"{o['overdue_without_outcome']}/{o['directional']} due directional shadow decisions lack an outcome")
        add("DEC-ORPHAN-OUTCOME", "high", o["outcomes_without_decision"], o["outcomes"],
            f"{o['outcomes_without_decision']}/{o['outcomes']} shadow outcomes have no decision")
    b = results.get("composite_batches")
    if b:
        add("CST-NO-FUNDING", "medium", b["rows"] - b["funding_true"], b["rows"],
            f"{b['rows'] - b['funding_true']}/{b['rows']} counterfactual rows exclude funding")
        add("DATA-BATCH-GEOMETRY", "high", b["bad_geometry"], b["rows"], "exit/entry bar spacing != horizon-1 hours")
        add("DATA-DUPLICATE-ROWS", "high", b["rows"] - b["distinct_ids"], b["rows"], "duplicate outcome ids in batches")
    s = results.get("signals_scoring")
    if s:
        add("SIG-SCORED-BEFORE-ACTION", "high", s["not_actionable"], s["n"],
            f"{s['not_actionable']}/{s['n']} signals not actionable yet scored")
        if s["both_present"] and s["actual_eq_shadow"] == s["both_present"]:
            add("SIG-ACTUAL-COPIES-SHADOW", "high", s["actual_eq_shadow"], s["both_present"], "actual == shadow everywhere")
        add("EXE-STOP-LOSS-BEYOND-1R", "medium", s["sl_below_minus_1r"], s["sl_hits"],
            f"{s['sl_below_minus_1r']}/{s['sl_hits']} SL_HIT signals below -1R")
    p = results.get("plan_lineage")
    if p:
        add("LIN-MISSING-DECISION", "high", p["plans_without_decision"], p["plans"],
            f"{p['plans_without_decision']}/{p['plans']} plans without a decision document")
    i = results.get("institutional_book")
    if i and i.get("age_s") is not None and i["age_s"] > stale_after_s:
        add("BOOK-STALE", "high", 1, 1, f"institutional book revision {i['revision']} is {i['age_s']} s old")
    for name in QUERIES:
        if name not in results:
            f.append({"rule": "RECON-SECTION-MISSING", "severity": "info", "count": 1, "n": 1,
                      "evidence": f"query {name!r} was not run; nothing concluded for it"})
    return f


def delta(results: Dict[str, Dict[str, Any]], baseline: Dict[str, Dict[str, Any]] = BASELINE_20261209) -> Dict[str, Any]:
    """Field-by-field change against the pinned baseline (growth is expected; shrinkage means rows disappeared)."""
    out: Dict[str, Any] = {}
    for sec, base in baseline.items():
        cur = results.get(sec)
        if cur is None:
            continue
        out[sec] = {k: {"baseline": v, "now": cur.get(k), "shrank": (cur.get(k) is not None and cur[k] < v
                                                                     and k in ("decisions", "outcomes", "rows", "plans", "n", "ticks"))}
                    for k, v in base.items()}
    return out

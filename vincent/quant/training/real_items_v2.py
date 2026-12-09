"""real_v2: more evidence-grounded items from VERIFIED sources already pinned in the repository (CPU, offline,
deterministic). real_v1 is left unchanged.

Sources (nothing else is read; nothing is fabricated):
  * data/rupaiyya_real/paper_export_20261209.txt (md5 9e3e0726..., the read-only paper export). Only trades that
    real_v1 already uses (verified closed trades) are used, and each keeps real_v1's split (chronological with
    embargo; split membership is read from real_v1's provenance, so the two datasets can never disagree).
  * data/rupaiyya_real/research_audit_5cf084a.json (static audit of pinned Rupaiyya files at commit 5cf084a). Every
    number in those prompts is quoted from that file, the source line is quoted verbatim, and the recomputed answer
    must equal the value the audit file itself records. These items are split by Rupaiyya SOURCE FILE (whole-file
    holdout), since they have no time axis.

Export item kinds (answers recomputed from the raw export fields by vincent.quant.training.real_audit — its own
parser — and cross-checked against vincent.quant.supervision.execution's figures for the same trade):
  real.cost_drag_r            total cost (entry + exit legs, rates read from the row) in R, 4 dp
  real.exit_label_consistency is the 'sl' / 'tp2' exit label consistent with the sign of the net realized R?
  real.stop_gap_bps           how far beyond the stop an 'sl' exit filled, bps of the stop level, 2 dp
  real.approval_delay_drift   approval delay (min) and adverse entry drift (bps) at the fill, JSON, 2 dp
Research-audit kinds: research.audit_expected_false_positives (m x alpha), research.audit_fwer (1-(1-alpha)^m, 4 dp),
research.audit_bonferroni (alpha/m, 8 dp), research.audit_fold_hit_rate, research.audit_transfer_ratio.

Prompts show every export number EXACTLY as stored (no display rounding: the real_v1 audit found 11 realized-R items
whose displayed, 10-dp-rounded stop makes the stated answer underivable).
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vincent.quant.tasks.core import Item, check, reference_text
from vincent.quant.training import real_audit as A

AUDIT_JSON = A.ROOT / "data" / "rupaiyya_real" / "research_audit_5cf084a.json"
SUFFIX = "\n\nReason through it in a few steps and conclude with a line reading `ANSWER: <value>`."
CONSISTENCY = ("CONSISTENT", "INCONSISTENT")
FILE_SPLIT = {"research/scalp_5m_calibration.py": "train", "databricks/independent_archive_research.py": "train",
              "research/operational_engine.py": "train", "databricks/validate_intraday_backtests.py": "train",
              "databricks/mass_quant_v2_backtest.py": "validation",
              "databricks/artifacts/weekly_committee/latest_weekly_report.json": "validation",
              "research/SCALP_5M_HANDOFF.md": "test"}


def _n(s: str) -> str:
    return A.norm_num(s)


def _r(x: Fraction, places: int) -> str:
    return A.round_str(x, places)


def _id(split: str, kind: str, key: str) -> str:
    return f"real2-{split[:2]}-{kind}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def _legs_text(r: Dict[str, str], rc: Dict[str, Any]) -> str:
    if rc["tp1_hit"]:
        return (f"a fraction {_n(r['tp1_fraction'])} was closed at TP1 {_n(r['tp1_px'])} and the remaining "
                f"{_n(r['remaining_fraction'])} exited at {_n(r['term_px'])} (label '{r['term_key']}')")
    return f"the whole position exited at {_n(r['term_px'])} (label '{r['term_key']}')"


def _prov(r: Dict[str, str], md5: str, checks: List[str]) -> Dict[str, Any]:
    return {"source": "supabase:rupaiyya rupaiyya_paper_* (read-only export)", "export_md5": md5,
            "export_line": r["_line"], "signal_id": r["signal_id"], "created_ms": int(r["created_ms"]),
            "closed_ms": int(r["closed_ms"]), "stored_realized_r": r["realized_r"],
            "verified_by": ["independent export-line recomputation (real_audit, exact Fractions)"] + checks}


def export_items(r: Dict[str, str], split: str, md5: str, sup: Optional[Dict[str, Any]]) -> List[Item]:
    """sup: vincent.quant.supervision.execution row for the same trade (dual check), or None."""
    rc = A.recompute(r)
    side, sym = r["side"], r["symbol"]
    s = rc["side"]
    out: List[Item] = []
    key = f"{md5}|{r['signal_id']}"
    dual = []
    if sup is not None:
        if abs(Fraction(sup["cost_r"]) - rc["cost_r"]) > Fraction(1, 10 ** 12):
            raise A.AuditError(f"{r['signal_id']}: cost_r disagrees with supervision.execution")
        if abs(Fraction(sup["realized_r"]) - rc["realized_r"]) > Fraction(1, 10 ** 12):
            raise A.AuditError(f"{r['signal_id']}: realized R disagrees with supervision.execution")
        dual.append("vincent.quant.supervision.execution (cost_r, realized_r)")
    lev = f"plan entry {_n(r['entry'])}, stop {_n(r['sl'])}"
    costs = (f"Costs: entry {_n(r['entry_cost_rate'])} of entry notional, exits {_n(r['exit_cost_rate'])} of each "
             "exit leg's notional (notionals as fractions of the entry notional).")
    # 1. cost drag in R
    w = ((f"{_n(r['tp1_fraction'])} × {_n(r['tp1_px'])}/{_n(r['entry_px'])} + " if rc["tp1_hit"] else "")
         + f"{_n(r['remaining_fraction'])} × {_n(r['term_px'])}/{_n(r['entry_px'])}")
    steps = [f"Exit notional (fraction of entry) = {w} = {_r((rc['cost'] - rc['entry_cost']) / rc['exit_cost'], 10)}.",
             f"Cost = {_n(r['entry_cost_rate'])} + {_n(r['exit_cost_rate'])} × that = {_r(rc['cost'], 10)} of entry notional.",
             f"1R = |{_n(r['entry'])} − {_n(r['sl'])}| / {_n(r['entry'])} = {_r(rc['risk'], 10)}.",
             f"Cost in R = {_r(rc['cost'], 10)} / {_r(rc['risk'], 10)} = {_r(rc['cost_r'], 8)} ≈ {_r(rc['cost_r'], 4)}."]
    prompt = (f"Paper {side} {sym}: {lev}. Actual fill {_n(r['entry_px'])}; {_legs_text(r, rc)}. {costs} "
              "Express the total trading cost in R, where 1R = |plan entry − stop| / plan entry. To 4 decimals." + SUFFIX)
    out.append(Item(_id(split, "cost_r", key), "real", split, prompt, _r(rc["cost_r"], 4), "decimal", {"abs": "0.00005"},
                    {"variant": "real.cost_drag_r", "exact": _r(rc["cost_r"], 30), "provenance": _prov(r, md5, dual)},
                    reference_text(steps, _r(rc["cost_r"], 4))))
    # 2. exit label vs PnL sign (sl / tp2 only)
    if r["term_key"] in ("sl", "tp2"):
        rr = rc["realized_r"]
        expect_neg = r["term_key"] == "sl"
        label = "CONSISTENT" if (rr < 0 if expect_neg else rr > 0) else "INCONSISTENT"
        p = (f"Paper {side} {sym}: {lev}. Actual fill {_n(r['entry_px'])}; {_legs_text(r, rc)}. {costs} "
             f"The simulator labels the exit '{r['term_key']}' against the PLAN levels. A stop-loss ('sl') label is "
             "CONSISTENT with the trade only if the net realized R is negative; a TP2 ('tp2') label only if it is "
             "positive. Realized R = net return / (|plan entry − stop| / plan entry). Classify the label: CONSISTENT "
             "or INCONSISTENT." + SUFFIX)
        st = [f"Gross = {_r(rc['gross'], 10)}, cost = {_r(rc['cost'], 10)}, net = {_r(rc['net'], 10)}.",
              f"Realized R = {_r(rc['net'], 10)} / {_r(rc['risk'], 10)} = {_r(rr, 6)}.",
              f"A '{r['term_key']}' label needs R {'< 0' if expect_neg else '> 0'}; R is {'negative' if rr < 0 else 'positive' if rr > 0 else 'zero'}, "
              f"so the label is {label}."]
        out.append(Item(_id(split, "exitlabel", key), "real", split, p, label, "label", None,
                        {"variant": "real.exit_label_consistency", "labels": list(CONSISTENCY),
                         "opposites": {"CONSISTENT": "INCONSISTENT", "INCONSISTENT": "CONSISTENT"},
                         "realized_r_exact": _r(rr, 30), "provenance": _prov(r, md5, dual)}, reference_text(st, label)))
    # 3. stop gap (sl only)
    if r["term_key"] == "sl":
        gap = rc["exit_gap_bps"]
        if sup is not None:
            fig = sup.get("exit_slippage_bps_vs_sl")
            if fig is None or abs(Fraction(fig) - gap) > Fraction(1, 10 ** 9):
                raise A.AuditError(f"{r['signal_id']}: stop gap disagrees with supervision.execution")
        p = (f"Paper {side} {sym}: stop level {_n(r['sl'])}. The stop-loss exit filled at {_n(r['term_px'])}. How many "
             "basis points beyond the stop did it fill, measured as side × (stop − fill) / stop × 10,000 with side +1 "
             "for LONG and −1 for SHORT (positive = worse than the stop)? To 2 decimals." + SUFFIX)
        st = [f"side = {s:+d}.", f"({_n(r['sl'])} − {_n(r['term_px'])}) / {_n(r['sl'])} = {_r((rc['sl'] - rc['exit']) / rc['sl'], 10)}.",
              f"Gap = {s:+d} × that × 10,000 = {_r(gap, 6)} ≈ {_r(gap, 2)} bps."]
        out.append(Item(_id(split, "stopgap", key), "real", split, p, _r(gap, 2), "decimal", {"abs": "0.005"},
                        {"variant": "real.stop_gap_bps", "exact": _r(gap, 30), "unit": "bps",
                         "provenance": _prov(r, md5, dual + (["supervision exit_slippage_bps_vs_sl"] if sup else []))},
                        reference_text(st, _r(gap, 2))))
    # 4. approval delay and entry drift (JSON)
    if rc.get("approval_delay_ms") is not None:
        dms = rc["approval_delay_ms"]
        delay = Fraction(dms, 60000)
        drift = rc["entry_drift_bps"]
        if sup is not None:
            if sup.get("approval_delay_ms") != dms:
                raise A.AuditError(f"{r['signal_id']}: approval delay disagrees with supervision.execution")
            fig = sup.get("entry_slippage_bps")
            if fig is None or abs(Fraction(fig) - drift) > Fraction(1, 10 ** 9):
                raise A.AuditError(f"{r['signal_id']}: entry drift disagrees with supervision.execution")
        ans = f'{{"delay_min": {_r(delay, 2)}, "drift_bps": {_r(drift, 2)}}}'
        p = (f"Paper {side} {sym}: the plan was published with entry {_n(r['entry'])} (the decision-time reference "
             f"price). The user approved it {dms:,} ms after publication, and the simulator filled the entry at the "
             f"first fresh quote after approval, {_n(r['entry_px'])}. Compute (a) the approval delay in minutes and (b) "
             "the adverse entry drift in bps = side × (fill − plan entry) / plan entry × 10,000 (side +1 LONG, −1 SHORT; "
             "positive = worse than plan). Answer as JSON {\"delay_min\": <2 dp>, \"drift_bps\": <2 dp>}." + SUFFIX)
        st = [f"Delay = {dms:,} / 60,000 = {_r(delay, 6)} ≈ {_r(delay, 2)} min.",
              f"Drift = {s:+d} × ({_n(r['entry_px'])} − {_n(r['entry'])}) / {_n(r['entry'])} × 10,000 = {_r(drift, 6)} ≈ {_r(drift, 2)} bps."]
        out.append(Item(_id(split, "delay", key), "real", split, p, ans, "json", None,
                        {"variant": "real.approval_delay_drift", "json_places": 2,
                         "exact": {"delay_min": _r(delay, 30), "drift_bps": _r(drift, 30)},
                         "provenance": _prov(r, md5, dual + (["supervision approval_delay_ms, entry_slippage_bps"]
                                                             if sup else []))},
                        reference_text(st, ans)))
    return out


# ------------------------------------------------------------------ research-audit items
def _dec(x: str) -> Fraction:
    return Fraction(x)


def fwer(m: int, alpha: Fraction, places: int = 4) -> str:
    with localcontext() as ctx:
        ctx.prec = 80
        a = Decimal(alpha.numerator) / Decimal(alpha.denominator)
        v = 1 - (1 - a) ** m
    return A.round_str(Fraction(v), places)


def audit_items(audit: Dict[str, Any], audit_sha: str) -> Tuple[List[Item], List[Dict[str, Any]]]:
    items: List[Item] = []
    checks: List[Dict[str, Any]] = []
    seen = set()
    commit = audit["commit"]
    for f in audit["findings"]:
        if f.get("disposition") != "confirmed":
            continue
        num = f.get("numeric") or {}
        mt = num.get("multiple_testing") if "multiple_testing" in num else (num if "m" in num else None)
        split = FILE_SPLIT[f["file"]]
        where = f"`{f['file']}` line {f['line']}"
        quote = f"Rupaiyya commit {commit}, {where}: `{f['evidence'].strip()}`"
        prov = {"source": "data/rupaiyya_real/research_audit_5cf084a.json", "audit_sha256": audit_sha,
                "rupaiyya_commit": commit, "file": f["file"], "line": f["line"], "rule": f["rule"],
                "file_blob": audit["files"][f["file"]]["blob"], "evidence": f["evidence"]}
        if mt is not None:
            m, alpha = int(mt["m"]), _dec(mt["alpha"])
            dk = (f["file"], m, mt["alpha"])
            if dk in seen:
                continue                       # same m in the same file (e.g. three 4-config grids): one item set
            seen.add(dk)
            efp, bonf, fw = m * alpha, alpha / m, fwer(m, alpha)
            rec = {"expected_false_positives": (A.round_str(efp, 2).rstrip("0").rstrip(".") if efp.denominator != 1
                                                else str(efp)), "bonferroni": A.round_str(bonf, 8), "fwer": fw}
            stated = {k: mt[k] for k in ("expected_false_positives", "bonferroni", "fwer")}
            ok = {k: Fraction(rec[k]) == Fraction(stated[k]) for k in stated}
            checks.append({"file": f["file"], "line": f["line"], "m": m, "alpha": mt["alpha"], "recomputed": rec,
                           "stated_in_audit": stated, "agree": ok})
            if not all(ok.values()):
                raise A.AuditError(f"research audit number disagrees with recomputation: {checks[-1]}")
            ctx = (f"{quote}. The research audit counts m = {m:,} hypotheses/configurations evaluated with no "
                   f"multiple-testing correction; the significance level used for each was {mt['alpha']}.")
            key = f"{audit_sha}|{f['file']}|{m}|{mt['alpha']}"
            q_efp = (ctx + " If all of these configurations are truly worthless and their tests independent, what count of "
                     "spurious discoveries should one expect (m × α)? Exact value." + SUFFIX)
            steps = [f"Expected false positives = m × α = {m:,} × {mt['alpha']}.", f"= {rec['expected_false_positives']}."]
            items.append(Item(_id(split, "efp", key), "research", split, q_efp, rec["expected_false_positives"], "decimal",
                              None, {"variant": "research.audit_expected_false_positives", "provenance": prov},
                              reference_text(steps, rec["expected_false_positives"])))
            q_fw = (ctx + " Same assumptions: compute the chance that one or more of them comes out significant by luck, "
                    "1 − (1 − α)^m. To 4 decimals." + SUFFIX)
            steps = [f"(1 − {mt['alpha']})^{m:,} = {A.round_str(1 - Fraction(fwer(m, alpha, 12)), 12)} (to 12 dp).",
                     f"FWER = 1 − that = {fwer(m, alpha, 12)} ≈ {fw}."]
            items.append(Item(_id(split, "fwer", key), "research", split, q_fw, fw, "decimal", {"abs": "0.00005"},
                              {"variant": "research.audit_fwer", "exact": fwer(m, alpha, 30), "provenance": prov},
                              reference_text(steps, fw)))
            q_b = (ctx + " A Bonferroni correction divides the level by m so the chance of any spurious discovery stays "
                   "at that level; give the corrected threshold, α / m. To 8 decimals." + SUFFIX)
            steps = [f"Bonferroni threshold = α / m = {mt['alpha']} / {m:,}.", f"= {A.round_str(bonf, 12)} ≈ {rec['bonferroni']}."]
            items.append(Item(_id(split, "bonf", key), "research", split, q_b, rec["bonferroni"], "decimal",
                              {"abs": "0.000000005"}, {"variant": "research.audit_bonferroni",
                                                       "exact": A.round_str(bonf, 30), "provenance": prov},
                              reference_text(steps, rec["bonferroni"])))
        if f["rule"] == "overfitting.fold_hit_rate":
            folds, beating = int(num["folds"]), int(num["beating"])
            rate = Fraction(beating, folds)
            if Fraction(A.round_str(rate, 4)) != _dec(num["rate"]):
                raise A.AuditError("fold hit rate disagrees with the audit file")
            checks.append({"file": f["file"], "line": f["line"], "recomputed": {"rate": A.round_str(rate, 4)},
                           "stated_in_audit": {"rate": num["rate"]}, "agree": {"rate": True}})
            p = (f"{quote}. The audit reads {beating} folds beating the baseline out of {folds} folds. What fraction of "
                 "folds beat the baseline? To 4 decimals." + SUFFIX)
            items.append(Item(_id(split, "foldrate", f"{audit_sha}|{f['file']}|{f['line']}"), "research", split, p,
                              A.round_str(rate, 4), "decimal", {"abs": "0.00005"},
                              {"variant": "research.audit_fold_hit_rate", "exact": A.round_str(rate, 30), "provenance": prov},
                              reference_text([f"{beating} / {folds} = {A.round_str(rate, 8)} ≈ {A.round_str(rate, 4)}."],
                                             A.round_str(rate, 4))))
        if f["rule"] == "invalid_oos.selection_did_not_transfer":
            ins, oos = _dec(num["is"]), _dec(num["oos"])
            ratio = oos / ins
            if Fraction(A.round_str(ratio, 6)) != _dec(num["ratio"]):
                raise A.AuditError("transfer ratio disagrees with the audit file")
            checks.append({"file": f["file"], "line": f["line"], "recomputed": {"ratio": A.round_str(ratio, 6)},
                           "stated_in_audit": {"ratio": num["ratio"]}, "agree": {"ratio": True}})
            # the audit file stores these as fields "is"/"oos", but its own explanation (and the quoted line) says
            # baseline PF (all trades) vs train-selected PF on the same retrospective test: phrase it that way.
            p = (f"{quote}. On this retrospective test the unfiltered baseline has profit factor {num['is']} and the "
                 f"train-selected configuration has profit factor {num['oos']}. What is the selected / baseline "
                 "profit-factor ratio (above 1 would mean the selection transferred)? To 6 decimals." + SUFFIX)
            items.append(Item(_id(split, "transfer", f"{audit_sha}|{f['file']}|{f['line']}"), "research", split, p,
                              A.round_str(ratio, 6), "decimal", {"abs": "0.0000005"},
                              {"variant": "research.audit_transfer_ratio", "exact": A.round_str(ratio, 30),
                               "provenance": prov},
                              reference_text([f"{num['oos']} / {num['is']} = {A.round_str(ratio, 10)} ≈ "
                                              f"{A.round_str(ratio, 6)}."], A.round_str(ratio, 6))))
    return items, checks


# ------------------------------------------------------------------ build + verify
def wrong_reply(it: Item) -> str:
    if it.answer_kind == "label":
        opts = [x for x in it.meta["labels"] if x != it.answer]
        return f"ANSWER: {opts[0]}"
    if it.answer_kind == "json":
        d = json.loads(it.answer)
        k = sorted(d)[0]
        d[k] = round(float(d[k]) + 1.0, 2)
        return "ANSWER: " + json.dumps(d)
    v = Fraction(it.answer)
    places = len(it.answer.split(".")[1]) if "." in it.answer else 0
    return f"ANSWER: {A.round_str(v + max(abs(v) / 3, Fraction(1, 10)), places)}"


def verify_items(items: Dict[str, List[Item]]) -> Dict[str, Any]:
    bad = []
    n = 0
    for its in items.values():
        for it in its:
            n += 1
            rt = Item.from_dict(json.loads(json.dumps(it.to_dict())))
            if not (check(rt, rt.reference).correct and check(rt, f"ANSWER: {rt.answer}").correct):
                bad.append({"id": it.id, "reason": "reference or gold rejected"})
            elif check(rt, wrong_reply(rt)).correct:
                bad.append({"id": it.id, "reason": "wrong answer accepted"})
    return {"items": n, "failures": bad, "ok": not bad}


def build(sup_rows: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    rows, info = A.read_export()
    v1 = A.load_items(A.REAL_V1)
    split_of: Dict[str, str] = {}
    for s, its in v1.items():
        for it in its:
            sid = it["meta"]["provenance"]["signal_id"]
            if split_of.setdefault(sid, s) != s:
                raise A.AuditError(f"{sid} in two real_v1 splits")
    out: Dict[str, List[Item]] = {s: [] for s in A.SPLITS}
    for sid in sorted(split_of, key=lambda x: (int(rows[x]["created_ms"]), x)):
        out[split_of[sid]] += export_items(rows[sid], split_of[sid], info["md5"],
                                           None if sup_rows is None else sup_rows.get(sid))
    raw = AUDIT_JSON.read_bytes()
    audit_sha = hashlib.sha256(raw).hexdigest()
    ritems, rchecks = audit_items(json.loads(raw), audit_sha)
    for it in ritems:
        out[it.split].append(it)
    ids = [it.id for its in out.values() for it in its]
    if len(ids) != len(set(ids)):
        raise A.AuditError("duplicate item ids")
    ver = verify_items(out)
    if not ver["ok"]:
        raise A.AuditError(f"verifier round trip failed: {ver['failures'][:3]}")
    from collections import Counter
    manifest = {"schema": "vincent.quant.real_items/2", "export_md5": info["md5"], "research_audit_sha256": audit_sha,
                "research_audit_commit": json.loads(raw)["commit"],
                "split_rule": {"export_items": "same split as the trade's real_v1 items (chronological + embargo)",
                               "research_items": "whole Rupaiyya source file per split", "file_split": FILE_SPLIT},
                "trades": {s: len({it.meta["provenance"]["signal_id"] for it in its if it.family == "real"})
                           for s, its in out.items()},
                "items": {s: len(v) for s, v in out.items()},
                "variants": {s: dict(sorted(Counter(it.meta["variant"] for it in v).items())) for s, v in out.items()},
                "labels": {s: dict(Counter(it.answer for it in v if it.answer_kind == "label")) for s, v in out.items()},
                "dual_verified_with_supervision": sup_rows is not None,
                "research_number_checks": rchecks, "verifier": {"items": ver["items"], "ok": ver["ok"]}}
    return {"items": out, "manifest": manifest}


def supervision_rows() -> Dict[str, Dict[str, Any]]:
    """Per-trade figures from vincent.quant.supervision.execution (the second, independent implementation)."""
    from vincent.quant.supervision import execution, load_snapshot
    from vincent.quant.supervision.ingest import load_export_file
    snap = load_snapshot(load_export_file(str(A.EXPORT), str(A.EXPORT_MANIFEST)))
    out = {}
    for r in execution.analyze(snap)["positions"]:
        d = {"cost_r": r.get("cost_r"), "realized_r": r.get("realized_r"), "approval_delay_ms": r.get("approval_delay_ms")}
        for fig in r.get("figures", []):
            if fig.name in ("entry_slippage_bps", "exit_slippage_bps_vs_sl") and fig.agree:
                d[fig.name] = fig.value
        out[r["signal_id"]] = d
    return out

"""Reusable audit rules: each confirmed Rupaiyya defect becomes a rule that fires on new data of the same shape."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant import audit_rules as A
from vincent.quant.supervision.ingest import load_export_file
from vincent.quant.supervision.snapshot import load_snapshot

ROOT = Path(__file__).resolve().parents[1]
BLOB = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.txt"
MANIFEST = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.manifest.json"


def _ids(hits):
    return {h.rule: h for h in hits}


@pytest.fixture(scope="module")
def real_exec():
    return A.execution_records_from_snapshot(load_snapshot(load_export_file(str(BLOB), str(MANIFEST))))


def test_registry_is_complete_and_documented():
    assert len(A.RULES) >= 20
    for r in A.RULES.values():
        assert r.scope in A.SCHEMAS and r.severity in A.SEVERITIES and r.origin and r.title


def test_real_paper_ledger_reproduces_confirmed_defects(real_exec):
    hits = _ids(A.run_scope("execution", real_exec))
    assert (hits["EXE-FILL-BEYOND-STOP"].count, hits["EXE-FILL-BEYOND-STOP"].n) == (64, 232)
    assert (hits["EXE-FILL-BEYOND-TP1"].count, hits["EXE-FILL-BEYOND-TP1"].n) == (47, 232)
    assert hits["EXE-LABEL-SIGN"].count == 24
    assert "13.6 min" in hits["EXE-DELAY-DEGRADES"].evidence and "6.7 min" in hits["EXE-DELAY-DEGRADES"].evidence
    assert "60 bps" in hits["EXE-CONSTANT-GEOMETRY"].evidence


def _ex(i, side, entry, sl, tp1, fill, label=None, r=None, delay=None):
    return {"id": f"p{i}", "side": side, "entry": entry, "sl": sl, "tp1": tp1, "fill": fill,
            "exit_label": label, "realized_r": r, "approval_delay_s": delay}


def test_execution_rules_fire_on_new_strategy_and_stay_quiet_on_clean_one():
    clean = [_ex(i, "LONG", 100, 99, 101, "100.05", "tp1", "0.9") for i in range(5)] + \
            [_ex(9, "SHORT", 100, 101, 99, 100, "sl", "-1.05")]
    assert A.run_scope("execution", clean) == []
    dirty = [_ex(1, "LONG", 100, 99, 101, 98.9, "sl", "0.2"),          # through stop, positive sl
             _ex(2, "SHORT", 100, 101, 99, 98.9, "tp1", "-0.1"),       # through tp1, negative tp
             _ex(3, 1, 100, 99, 101, None)]                            # unfilled: ignored
    h = _ids(A.run_scope("execution", dirty))
    assert h["EXE-FILL-BEYOND-STOP"].examples == ["p1"] and h["EXE-FILL-BEYOND-STOP"].n == 2
    assert h["EXE-FILL-BEYOND-TP1"].examples == ["p2"]
    assert h["EXE-LABEL-SIGN"].count == 2


def test_stop_loss_tolerance_accounts_for_costs():
    rec = _ex(1, 1, 100, 99, 101, 100, "sl", "-1.30")
    assert _ids(A.run_scope("execution", [rec])).get("EXE-STOP-LOSS-BEYOND-1R")
    rec["cost_r"] = "0.10"
    assert "EXE-STOP-LOSS-BEYOND-1R" not in _ids(A.run_scope("execution", [rec]))


def test_signal_rules_on_scanner_shape():
    sigs = ([{"id": f"a{i}", "status": "SL_HIT", "outcome_r": "-1.3", "actual_r": "-1.3", "shadow_r": "-1.3"} for i in range(10)]
            + [{"id": f"b{i}", "status": "TP2_HIT_BEFORE_ACTION", "outcome_r": "2.8", "actual_r": "2.8", "shadow_r": "2.8"} for i in range(10)])
    h = _ids(A.run_scope("signals", sigs))
    assert h["SIG-SCORED-BEFORE-ACTION"].count == 10
    assert "+0.7500" in h["SIG-SCORED-BEFORE-ACTION"].evidence and "-1.3000" in h["SIG-SCORED-BEFORE-ACTION"].evidence
    assert h["SIG-STALE-PUBLICATION"].count == 10
    assert h["SIG-ACTUAL-COPIES-SHADOW"].count == 20
    sigs[0]["actual_r"] = "-1.0"            # one independent realisation breaks the copy pattern
    assert "SIG-ACTUAL-COPIES-SHADOW" not in _ids(A.run_scope("signals", sigs))


def test_decision_coverage_and_lineage():
    dec = {"as_of_ms": 1000, "decisions": [{"id": "d1", "directional": True, "due_ms": 900},
                                           {"id": "d2", "directional": True, "due_ms": 1100},
                                           {"id": "d3", "directional": False, "due_ms": 10}],
           "outcomes": [{"decision_id": "dX"}]}
    h = _ids(A.run_scope("decisions", dec))
    assert h["DEC-OVERDUE-NO-OUTCOME"].examples == ["d1"]          # d2 not yet due, d3 not directional
    assert h["DEC-ORPHAN-OUTCOME"].examples == ["dX"]
    lin = {"known_decisions": ["d1"],
           "plans": [{"id": "p1", "decision_id": "d1", "created_ms": 2_000_000, "decision_ms": 0, "entry": "10",
                      "decision_ref_price": "10"},
                     {"id": "p2", "decision_id": None, "created_ms": 0, "decision_ms": None, "entry": "1"}]}
    h = _ids(A.run_scope("lineage", lin))
    assert h["LIN-MISSING-DECISION"].examples == ["p2"]
    assert h["LIN-STALE-REFERENCE-PRICE"].examples == ["p1"]


def test_research_report_rules_reproduce_confirmed_findings():
    archive = {"gates": [{"name": "markets_profitable", "threshold": 10, "available": 3}],
               "hypotheses_tested": 144, "alpha": 0.05, "correction": None}
    h = _ids(A.run_scope("research_report", archive))
    assert "needs 10, at most 3" in h["RES-UNREACHABLE-GATE"].evidence
    assert "~7 false positives" in h["RES-MULTIPLE-TESTING"].evidence
    scalp = {"hypotheses_tested": 402523, "hypotheses_kept": 763, "alpha": 0.05, "min_trades_floor": 30,
             "claims_profit": True, "has_oos": True, "has_uncertainty": False}
    h = _ids(A.run_scope("research_report", scalp))
    assert "~20126 false positives" in h["RES-MULTIPLE-TESTING"].evidence and "763 kept" in h["RES-MULTIPLE-TESTING"].evidence
    assert h["RES-SMALL-SAMPLE"] and set(h["RES-UNSUPPORTED-PROFIT-CLAIM"].examples) == {"has_uncertainty", "multiple_testing_correction"}
    weekly = {"status": "ok", "errors": ["HTTP 401"], "n_trades": 0, "win_rate": 0.0}
    h = _ids(A.run_scope("research_report", weekly))
    assert {"RES-STATUS-HIDES-ERROR", "RES-ZERO-TRADE-METRICS"} <= set(h)
    corrected = dict(scalp, correction="holm", min_trades_floor=200, has_uncertainty=True)
    assert A.run_scope("research_report", corrected) == []


def test_cost_rules():
    h = _ids(A.run_scope("costs", {"round_trip_cost": "0.0004", "funding_included": False, "holding_hours": 24}))
    assert {"CST-NO-FUNDING", "CST-UNREALISTIC"} == set(h)
    assert A.run_scope("costs", {"round_trip_cost": "0.0021", "funding_included": True, "holding_hours": 24}) == []
    assert _ids(A.run_scope("costs", {"round_trip_cost": None, "instrument": "spot"}))["CST-UNREALISTIC"]


def test_audit_bundle_runs_all_scopes_and_source_delegation(real_exec):
    src = "import pandas as pd\ndf['signal'] = df['close'].shift(-1) > df['close']\n"
    out = A.audit({"execution": real_exec, "costs": {"round_trip_cost": "0.0021", "funding_included": False,
                                                     "holding_hours": 1}, "source": {"strategy.py": src}})
    assert out["counts"]["high"] >= 2 and out["hits"][0]["severity"] == "high"
    assert any(f["check"] == "lookahead" for f in out["source_findings"])
    assert "CST-NO-FUNDING" in {h["rule"] for h in out["hits"]}


def test_adversarial_inputs_are_rejected_not_misread():
    with pytest.raises(ValueError):
        A.run_scope("execution", [_ex(1, "SIDEWAYS", 100, 99, 101, 100)])
    # exact arithmetic: a fill exactly on the stop is beyond it; a hair above is not
    on_stop = _ex(1, 1, "100", "99", "101", "99")
    above = _ex(2, 1, "100", "99", "101", "99.00000001")
    h = _ids(A.run_scope("execution", [on_stop, above]))
    assert h["EXE-FILL-BEYOND-STOP"].examples == ["p1"]
    assert isinstance(A._f(0.1), Fraction) and A._f(0.1) == Fraction(1, 10)


def test_malformed_records_fail_loudly_with_the_missing_field():
    with pytest.raises(ValueError, match="'sl'"):
        A.run_scope("execution", [{"id": "x", "side": 1, "fill": 1}])
    with pytest.raises(ValueError):
        A.run_scope("execution", [_ex(1, True, 100, 99, 101, 100)])      # bool is not a side
    assert A.run_scope("execution", []) == [] and A.run_scope("signals", []) == []

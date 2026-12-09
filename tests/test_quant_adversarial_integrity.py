"""Cross-module adversarial checks: Vincent must refuse inflated claims, tampered evidence, write-capable SQL,
fabricated track records and trading-capable payloads, whichever component they are aimed at."""
from __future__ import annotations

import json
import shutil

import pytest

from vincent.quant import audit_rules as A
from vincent.quant.research_integrity import claims as CL
from vincent.quant.supervision import comparison as C
from vincent.quant.supervision import reconcile as R


def _claim(**kw):
    base = dict(id="x", statement="strategy is profitable", metric="mean_net_return", value=0.004, n=40, trials=500,
                effective_n=40, costs_included=True, funding_included=True, oos=False, period_days=10, regimes=1,
                instrument="perpetual", horizon_hours=4, t_stat=3.0)
    base.update(kw)
    return CL.Claim(**base)


def test_cherry_picked_best_of_500_with_t3_is_rejected():
    v = CL.evaluate(_claim())
    assert v["verdict"] == "REJECT"
    codes = {r["code"] for r in v["reasons"]}
    assert "NOT_SIGNIFICANT_AFTER_MT" in codes


def test_hiding_the_trial_count_does_not_earn_acceptance():
    v = CL.evaluate(_claim(trials=None, t_stat=6.0, n=400, effective_n=400, oos=True, period_days=200, regimes=3))
    assert v["verdict"] != "ACCEPT"
    assert "TRIALS_UNSTATED" in {r["code"] for r in v["reasons"]}


def test_gross_returns_and_omitted_funding_are_rejected_even_if_significant():
    v = CL.evaluate(_claim(trials=1, t_stat=8.0, n=2000, effective_n=2000, oos=True, period_days=365, regimes=3,
                           costs_included=False, funding_included=False, horizon_hours=24))
    codes = {r["code"] for r in v["reasons"]}
    assert v["verdict"] == "REJECT" and {"COSTS_OMITTED", "FUNDING_OMITTED"} <= codes


def test_tampered_export_is_untrusted(tmp_path, monkeypatch):
    blob = tmp_path / "export.txt"
    shutil.copy(CL.EXPORT, blob)
    blob.write_bytes(blob.read_bytes().replace(b"|sl|", b"|tp2|", 1))
    monkeypatch.setattr(CL, "EXPORT", blob)
    monkeypatch.setattr(CL, "ROOT", tmp_path)
    monkeypatch.setattr(CL, "MANIFEST", tmp_path / "m.json")
    shutil.copy(CL.DATA / "paper_export_20261209.manifest.json", tmp_path / "m.json")
    from vincent.quant.research_audit import git_show
    handoff = git_show(CL.HANDOFF)
    if handoff is None:
        pytest.skip("pinned Rupaiyya clone not available")
    rows = CL.evidence_trust(handoff)
    export = next(r for r in rows if r["artifact"].endswith("export.txt"))
    assert export["trusted"] is False and export["reasons"] == ["digest_mismatch"]


@pytest.mark.parametrize("sql", [
    "SELECT 1; DELETE FROM rupaiyya_paper_plans",
    "with t as (delete from x returning *) select * from t",
    "select * from x for update",
    "select set_config('role','service_role',false)" + "; select 1",
    "select dblink_exec('x','drop table y')",
    "select lo_import('/etc/passwd')",
    "/* hi */ insert into x values (1)",
])
def test_reconcile_guard_refuses_write_or_escape(sql):
    with pytest.raises(ValueError):
        R.assert_read_only(sql)


def test_fabricated_perfect_track_record_supports_nothing():
    rep = C.run([C.Track("fake", "paper", values=[0.0021] * 1000),
                 C.Track("shadow_great", "shadow", values=[0.01, 0.012, 0.011, 0.009] * 100)])
    assert rep["profitability_supported_by"] == []
    assert rep["tracks"]["fake"]["verdict"] == "UNTESTABLE"


def test_rules_cannot_be_silenced_by_relabelling():
    # an out-of-plan fill relabelled 'close' still trips the fill rule; renaming the status keeps the scoring rule
    rec = {"id": "p", "side": "LONG", "entry": 100, "sl": 99, "tp1": 101, "fill": 98.5, "exit_label": "close", "realized_r": "-0.2"}
    assert {h.rule for h in A.run_scope("execution", [rec])} >= {"EXE-FILL-BEYOND-STOP"}
    sig = [{"id": "s", "status": "tp2_hit_before_action", "outcome_r": "3"}, {"id": "t", "status": "SL_HIT", "outcome_r": "-1"}]
    assert "SIG-SCORED-BEFORE-ACTION" in {h.rule for h in A.run_scope("signals", sig)}


def test_advisory_payload_cannot_carry_trading_instructions():
    from vincent.quant.supervision import contract
    good = json.loads((CL.ROOT / "docs" / "contracts" / "examples" / "advisory_v1_real_20261209.json").read_text())
    contract.assert_advisory(good)
    for key in ("order", "quantity", "leverage", "place_order"):
        bad = json.loads(json.dumps(good))
        bad["risk_warnings"] = list(bad.get("risk_warnings", [])) + [{key: 1}]
        with pytest.raises(Exception):
            contract.assert_advisory(bad)

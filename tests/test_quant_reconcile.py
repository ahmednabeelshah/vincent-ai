"""Re-runnable read-only reconciliation: SQL guard, rule mapping, baseline delta, and the observed 06:06Z re-run."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vincent.quant.supervision import reconcile as R

ROOT = Path(__file__).resolve().parents[1]
# Observed by running reconcile.QUERIES through the Supabase connector (read-only) on 2026-12-09 ~06:06 UTC.
OBSERVED = json.loads((ROOT / "data" / "rupaiyya_real" / "reconciliation_20261209.json").read_text())["rerun_0606Z"]["results"]


def test_every_query_is_a_single_select():
    for q in R.QUERIES.values():
        assert R.assert_read_only(q)


@pytest.mark.parametrize("sql", [
    "delete from rupaiyya_paper_plans",
    "select 1; drop table x",
    "with x as (select 1) insert into t select * from x",
    "select pg_read_file('/etc/passwd')",
    "update t set a=1",
    "copy t to '/tmp/x'",
    "grant select on t to anon",
    "  -- comment\n truncate t",
    "explain analyze delete from t",
])
def test_write_or_escape_statements_are_refused(sql):
    with pytest.raises(ValueError):
        R.assert_read_only(sql)


def test_observed_rerun_maps_to_the_confirmed_findings():
    f = {x["rule"]: x for x in R.evaluate(OBSERVED)}
    assert (f["DEC-OVERDUE-NO-OUTCOME"]["count"], f["DEC-OVERDUE-NO-OUTCOME"]["n"]) == (12, 630)
    assert "DEC-ORPHAN-OUTCOME" not in f
    assert f["SIG-SCORED-BEFORE-ACTION"]["count"] == 155
    assert f["SIG-ACTUAL-COPIES-SHADOW"]["count"] == 206
    assert f["EXE-STOP-LOSS-BEYOND-1R"]["count"] == 42
    assert f["LIN-MISSING-DECISION"]["count"] == 1005
    assert f["BOOK-STALE"]["severity"] == "high"
    assert f["CST-NO-FUNDING"]["count"] == f["CST-NO-FUNDING"]["n"] == 64577
    assert "DATA-BATCH-GEOMETRY" not in f and "DATA-DUPLICATE-ROWS" not in f


def test_delta_against_baseline_flags_shrinkage_only():
    d = R.delta(OBSERVED)
    assert d["okx_shadow_coverage"]["decisions"]["now"] > d["okx_shadow_coverage"]["decisions"]["baseline"]
    assert not any(v["shrank"] for sec in d.values() for v in sec.values())
    shrunk = json.loads(json.dumps(OBSERVED))
    shrunk["plan_lineage"]["plans"] = 900
    assert R.delta(shrunk)["plan_lineage"]["plans"]["shrank"] is True


def test_missing_sections_are_reported_not_guessed():
    f = R.evaluate({"plan_lineage": {"plans": 10, "plans_without_decision": 0}})
    missing = [x for x in f if x["rule"] == "RECON-SECTION-MISSING"]
    assert len(missing) == len(R.QUERIES) - 1
    assert not any(x["rule"] == "LIN-MISSING-DECISION" for x in f)

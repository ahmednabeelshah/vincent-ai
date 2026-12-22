import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vincent.research_ledger import ingest, ledger, rank  # noqa: E402

# the real run status of the denied submission (fields the ingester reads)
DENIED = {"run_id": 1078800397023371, "state": {"life_cycle_state": "INTERNAL_ERROR", "result_state": "FAILED"},
          "reports": [{"status": "UNAVAILABLE", "reason": "NO_NOTEBOOK_RESULT"}],
          "settings": {"task_execution_ms": 0, "quota_signal": True, "provider_quota_denied": True}}


def done(flat, parent_unchanged=1):
    return {"run_id": 7, "state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}, "settings": {"task_execution_ms": 10},
            "reports": [{"report": {"quality_gate": {"metrics": {"parent_unchanged": parent_unchanged, "report": flat}}}}]}


def flat(qualified, evaluated=1):
    return {"horizon": 1000, "decision_evaluated": evaluated, "decision_qualified": qualified, "step0_copy_acc": 0.1, "step0_derive_acc": 0.0,
            "step0_letter_gold": 0.25, "control_s1000_copy_acc": 0.2, "control_s1000_derive_acc": 0.1, "cdr_s1000_copy_acc": 0.3, "cdr_s1000_derive_acc": 0.15}


def test_denied_run_is_infrastructure_not_a_result():
    recs = ingest.records_from_run(DENIED)
    assert len(recs) == 1 and recs[0]["infrastructure"] is True and recs[0]["verdict"] == "FAILED_GATE" and "quota" in recs[0]["note"]


def test_pending_and_running_give_nothing():
    for life in ("PENDING", "RUNNING", "QUEUED"):
        assert ingest.records_from_run({"run_id": 1, "state": {"life_cycle_state": life}}) == []


def test_qualified_and_not_qualified_decisions():
    for q, verdict in ((1, "SUPPORTED"), (0, "NOT_SUPPORTED")):
        recs = ingest.records_from_run(done(flat(q)))
        dec = {r["bottleneck"]: r for r in recs if "_decision_" in r["id"]}
        assert {r["verdict"] for r in dec.values()} == {verdict}
        assert dec["copy_number_acc"]["gain"] == 0.1 and dec["derived_number_acc"]["gain"] == 0.05
        assert all("value" not in r for r in dec.values())                 # trained arm values never become the current bottleneck value
        base = [r for r in recs if r.get("baseline")]
        assert {r["bottleneck"]: r["value"] for r in base} == {"copy_number_acc": 0.1, "derived_number_acc": 0.0, "letter_acc_given_gold": 0.25}


def test_gate_holds_and_bad_parent_make_no_claim():
    for doc in (done({}), done(flat(1), parent_unchanged=0), done(flat(1, evaluated=0))):
        recs = ingest.records_from_run(doc)
        assert not any(r["verdict"] in ("SUPPORTED", "NOT_SUPPORTED") for r in recs)
        assert any(r.get("infrastructure") for r in recs)
    futile = flat(0, evaluated=0)
    futile["cdr_futile"] = 1
    assert [r["verdict"] for r in ingest.records_from_run(done(futile)) if not r.get("baseline")] == ["NOT_SUPPORTED"]


def test_append_is_idempotent_and_ranking_reads_parent_values(tmp_path):
    p = tmp_path / "l.jsonl"
    recs = ingest.records_from_run(done(flat(1)))
    assert ingest.append_records(p, recs) == len(recs)
    assert ingest.append_records(p, recs) == 0
    rows = {r["bottleneck"]: r for r in rank.bottlenecks(ledger.load(p))}
    assert rows["copy_number_acc"]["value"] == 0.1 and rows["letter_acc_given_gold"]["headroom"] == 1.0

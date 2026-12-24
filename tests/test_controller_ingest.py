"""Result shapes and the attention rule of scripts/controller_ingest.py."""
import json
import pytest
from scripts import controller_ingest as I
from scripts import controller_next as N

RES = {"units_run": 0, "halted": 0, "blocked_chain": 0, "blocked_noise": 0, "work_remaining": 1, "noise_verdict": 1, "fold_verdict": 6}


def test_every_result_shape_is_read_and_unknown_shape_fails():
    for payload in ({"quality_gate": {"result": RES}}, {"report": {"quality_gate": {"metrics": RES}}}, {"quality_gate": {"metrics": RES}}, RES,
                    {"reports": [{"report": {"quality_gate": {"metrics": RES}}}]}):
        assert I.result_of(payload) == RES
    with pytest.raises(ValueError):
        I.result_of({"report": {"report_status": "X"}})


def test_failed_hypothesis_continues_and_blockers_need_attention(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "1_5.json").write_text(json.dumps({"quality_gate": {"metrics": RES}}))
    I.ingest(tmp_path)
    assert json.loads((tmp_path / "STATE.json").read_text())["attention"] == 0
    assert "rejected" in (tmp_path / "REPORT.md").read_text()
    assert I.attention(dict(RES, halted=1)) == 1 and I.attention(dict(RES, blocked_chain=1, work_remaining=0)) == 1
    assert I.attention(dict(RES, blocked_noise=1)) == 0


STATE = {"latest": "1_7", "attention": 0, "work_remaining": 1}
RECEIPT = {"commit": "b", "ci_run": 5, "conclusion": "success"}
RUN = {"batch": 2, "commit": "b", "run_id": 9, "reserved_at": 0, "outcome": None}


def go(subs, now=10, state=STATE, **k):
    return N.decide(state, RECEIPT, subs, now, **k)


def test_lease_blocks_duplicates_and_expires_to_reconcile():
    held = dict(RUN, run_id=None)
    assert go([held]) == "wait" and go([held], now=4000) == "reconcile"
    assert go([RUN]) == "check_run" and go([RUN], life="RUNNING") == "wait"


def test_terminal_outcomes_and_successor():
    assert go([RUN], life="TERMINATED", result="SUCCESS") == "collect"
    done = dict(RUN, outcome="collected", settled_at=1)
    assert go([done]) == "wait_ingest"                                    # not yet ingested
    assert go([done], state=dict(STATE, latest="2_9")) == "generate"      # rejected or supported alike
    assert go([], state=STATE) == "submit"


def test_quota_cooldown_bounded_retries_and_blockers():
    assert go([RUN], life="TERMINATED", result="FAILED", quota=True) == "settle_quota"
    q = dict(RUN, outcome="quota", settled_at=0)
    assert go([q]) == "cooldown" and go([q], now=30000) == "generate"
    assert go([dict(RUN, commit=c, outcome="failed", settled_at=0) for c in "xyz"]) == "halt"
    assert go([], state=dict(STATE, attention=1)) == "halt" and go([], state=dict(STATE, work_remaining=0)) == "needs_research"


def test_resumes_from_files_after_an_outage(tmp_path):
    (tmp_path / "STATE.json").write_text('{"latest": "1_7", "attention": 0, "work_remaining": 1}')
    N.main([str(tmp_path), "reserve", "2", "b"], now=0)
    N.main([str(tmp_path), "submitted", "9", "--job-id", "3"], now=1)
    assert N.main([str(tmp_path), "next"], now=10**6)["action"] == "check_run"    # days later, a fresh process
    N.main([str(tmp_path), "settle", "failed"], now=10**6)
    assert N.main([str(tmp_path), "next"], now=10**6 + 1)["batch"] == 3


def test_a_notebook_hold_is_a_failure_even_when_the_run_succeeds():
    ok = dict(life="TERMINATED", result="SUCCESS")
    assert go([RUN], status="RESEARCH_CONTROLLER_CPU_V1_HOLD_ValueError", **ok) == "settle_failed"
    assert go([RUN], status="RESEARCH_CONTROLLER_CPU_V1_HOLD_HALTED", **ok) == "collect"   # metrics exist, ingest flags it
    assert go([RUN], status="RESEARCH_CONTROLLER_CPU_V1_COMPLETE", **ok) == "collect"


def test_releasing_a_refused_slot_is_not_a_failure(tmp_path):
    (tmp_path / "STATE.json").write_text('{"latest": "1_7", "attention": 0, "work_remaining": 1}')
    for _ in range(4):                                                      # another workload holds the slot, repeatedly
        N.main([str(tmp_path), "reserve", "2", "b"], now=0)
        N.main([str(tmp_path), "release"], now=1)
    assert N.main([str(tmp_path), "next"], now=2)["action"] == "generate"
    N.main([str(tmp_path), "reserve", "2", "b"], now=3)
    N.main([str(tmp_path), "submitted", "9", "--job-id", "3"], now=4)
    with pytest.raises(SystemExit):
        N.main([str(tmp_path), "release"], now=5)                           # a submitted run is never dropped


def test_a_submission_without_its_job_id_is_not_recorded(tmp_path):
    N.main([str(tmp_path), "reserve", "4", "a" * 40], now=1)
    with pytest.raises(SystemExit):
        N.main([str(tmp_path), "submitted", "9"], now=2)
    assert json.loads((tmp_path / "SUBMISSIONS.json").read_text())[-1]["run_id"] is None

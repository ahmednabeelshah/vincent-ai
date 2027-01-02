import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import watch  # noqa: E402

CONFIG = {"monitor_future_runs": True, "task_key": "vincent", "source_branch": "research/x", "batch": 1, "run_id": 900, "job_id": 1}
STATE = {"status": "PUBLISHED", "last_run_id": 900, "last_completed_batch": 1}


def entry(batch, run_id, job_id, commit="c" * 40, outcome=None):
    return {"batch": batch, "run_id": run_id, "job_id": job_id, "commit": commit, "outcome": outcome}


def run(run_id, job_id, commit="c" * 40):
    return {"run_id": run_id, "job_id": job_id, "git_source": {"git_commit": commit},
            "tasks": [{"task_key": "vincent", "run_id": run_id + 1}]}


class Jobs:
    def __init__(self, *runs):
        self.runs = {r["run_id"]: r for r in runs}

    def get_run(self, *, run_id):
        if run_id not in self.runs:
            raise PermissionError("not visible")
        return self.runs[run_id]


class Client:
    def __init__(self, *runs):
        self.jobs = Jobs(*runs)


def found(bindings, *runs, state=STATE):
    return watch.discover_next_run(CONFIG, state, Client(*runs), bindings=bindings)


def test_batch_comes_from_the_binding_not_from_run_order():
    out = found([entry(3, 300, 3), entry(2, 400, 2)], run(300, 3), run(400, 2))
    assert (out["batch"], out["job_id"], out["run_id"], out["task_run_id"], out["source_commit"]) == (2, 2, 400, 401, "c" * 40)


def test_an_unreadable_batch_fails_closed_and_is_never_replaced_by_a_later_one():
    with pytest.raises(PermissionError):
        found([entry(2, 400, 2), entry(3, 300, 3)], run(300, 3))


def test_reserved_batch_waits_and_a_failed_unsubmitted_one_is_skipped():
    assert found([entry(1, 900, 1)]) is None
    assert found([entry(2, None, None), entry(3, 300, 3)], run(300, 3)) is None
    assert found([entry(2, None, None, outcome="failed"), entry(3, 300, 3)], run(300, 3))["batch"] == 3


@pytest.mark.parametrize("bad", [run(400, 9), run(400, 2, "d" * 40)])
def test_job_or_commit_mismatch_is_refused(bad):
    with pytest.raises(ValueError):
        found([entry(2, 400, 2)], bad)


def test_missing_job_id_or_duplicate_batch_is_refused():
    for bindings in ([entry(2, 400, None)], [entry(2, 400, 2), entry(2, 300, 3)]):
        with pytest.raises(ValueError):
            found(bindings, run(400, 2), run(300, 3))


def test_failed_batch_is_consumed(tmp_path):
    (tmp_path / "WATCHER_STATE.json").write_text(json.dumps({"status": "FAILED", "batch": 2, "run_id": 400}))
    watch.advance_past_failure(tmp_path)
    state = json.loads((tmp_path / "WATCHER_STATE.json").read_text())
    assert (state["status"], state["last_completed_batch"], state["last_run_id"]) == ("PUBLISHED", 2, 400)

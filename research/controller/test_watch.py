import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import watch  # noqa: E402

PATH = "notebooks/research/cpu_research_controller_v1"
CONFIG = {"monitor_future_runs": True, "task_key": "vincent", "source_branch": "research/x", "batch": 1, "run_id": 900, "job_id": 1}
STATE = {"status": "PUBLISHED", "last_run_id": 900, "last_completed_batch": 1}


def run(run_id, job_id, start, path=PATH):
    return {"run_id": run_id, "job_id": job_id, "start_time": start, "git_source": {"git_commit": "c" * 40},
            "tasks": [{"task_key": "vincent", "run_id": run_id + 1, "notebook_task": {"notebook_path": path}}]}


class Jobs:
    def __init__(self, *runs):
        self.runs = {r["run_id"]: r for r in runs}

    def list_runs(self, *, limit, expand_tasks):
        assert limit <= 25
        return iter(self.runs.values())

    def get_run(self, *, run_id):
        return self.runs[run_id]


class Client:
    def __init__(self, *runs):
        self.jobs = Jobs(*runs)


def test_next_batch_is_found_in_another_job_with_a_smaller_run_id():
    client = Client(run(900, 1, 100), run(400, 2, 200), run(300, 3, 300), run(500, 4, 150, path="notebooks/other"))
    found = watch.discover_next_run(CONFIG, STATE, client)
    assert (found["run_id"], found["job_id"], found["batch"], found["task_run_id"]) == (400, 2, 2, 401)


def test_no_later_run_is_idle_and_failed_batch_is_consumed(tmp_path):
    assert watch.discover_next_run(CONFIG, STATE, Client(run(900, 1, 100))) is None
    (tmp_path / "WATCHER_STATE.json").write_text(json.dumps({"status": "FAILED", "batch": 2, "run_id": 400}))
    watch.advance_past_failure(tmp_path)
    state = json.loads((tmp_path / "WATCHER_STATE.json").read_text())
    assert (state["status"], state["last_completed_batch"], state["last_run_id"]) == ("PUBLISHED", 2, 400)

"""Entry point of the completion watcher. Replaces its run discovery, then runs it unchanged (GET only).

The gateway creates a new job per batch and run ids are not ordered, so the next batch is the earliest run of the same
notebook that started after the last one, in any job this principal may view. The runs API allows at most 25 per page."""
import itertools
import json
from pathlib import Path

import databricks_completion_watcher as W

SCAN = 200


def _task(run, key):
    found = [t for t in W._field(run, "tasks") or () if W._field(t, "task_key") == key]
    return found[0] if len(found) == 1 else None


def _notebook(task):
    return W._field(W._field(task, "notebook_task"), "notebook_path") if task is not None else None


def discover_next_run(config, state, client):
    if not config.get("monitor_future_runs") or state.get("status") != "PUBLISHED":
        return None
    key = config["task_key"]
    last = client.jobs.get_run(run_id=state.get("last_run_id", state.get("run_id")))
    path, since = _notebook(_task(last, key)), W._field(last, "start_time")
    if not path or not since:
        raise ValueError("last published run has no notebook path or start time")
    runs = itertools.islice(client.jobs.list_runs(limit=25, expand_tasks=True), SCAN)
    later = [r for r in runs if (W._field(r, "start_time") or 0) > since and _notebook(_task(r, key)) == path]
    if not later:
        return None
    run = client.jobs.get_run(run_id=W._field(min(later, key=lambda r: W._field(r, "start_time")), "run_id"))
    task = _task(run, key)
    source = W._field(task, "git_source") or W._field(run, "git_source")
    commit = W._resolved_git_commit(source)
    branch = W._field(source, "git_branch") if source else None
    ids = (W._field(run, "run_id"), W._field(run, "job_id"), W._field(task, "run_id"))
    if _notebook(task) != path or branch not in (None, config["source_branch"]) or not commit or not all(isinstance(i, int) and i > 0 for i in ids):
        raise ValueError("next run identity mismatch")
    return dict(config, batch=state.get("last_completed_batch", state.get("batch")) + 1, run_id=ids[0], job_id=ids[1],
                task_run_id=ids[2], source_commit=commit)


def advance_past_failure(root: Path):
    """A failed batch is consumed: the successor is a new run with the next batch number."""
    path = root / "WATCHER_STATE.json"
    state = json.loads(path.read_text()) if path.is_file() and not path.is_symlink() else {}
    if state.get("status") == "FAILED":
        state.update(status="PUBLISHED", last_completed_batch=state["batch"], last_run_id=state["run_id"], failed_run_id=state["run_id"])
        W.atomic_json(path, state)


if __name__ == "__main__":
    import sys
    W.discover_next_run = discover_next_run
    if "--probe-only" not in sys.argv:
        advance_past_failure(Path("research/controller"))
    W.main()

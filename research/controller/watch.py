"""Entry point of the completion watcher. Replaces its run discovery, then runs it unchanged (GET only).

The gateway creates a new job per batch, so the next batch is never guessed from run order. It is taken from the
controller's submission ledger on the source branch, which binds batch, job ID, run ID and source commit."""
import json
import re
import subprocess
import sys
from pathlib import Path

import databricks_completion_watcher as W

LEDGER = "research/controller/SUBMISSIONS.json"


def load_bindings(config):
    branch = config.get("source_branch")
    if not isinstance(branch, str) or not re.fullmatch(r"research/[A-Za-z0-9._/-]{1,200}", branch):
        raise ValueError("invalid source branch")
    subprocess.run(["git", "fetch", "--quiet", "--depth=1", "origin", branch], check=True, stdout=subprocess.DEVNULL)
    raw = subprocess.run(["git", "show", "FETCH_HEAD:" + LEDGER], check=True, capture_output=True, text=True).stdout
    return json.loads(raw)


def next_binding(entries, last_batch):
    """Lowest submitted batch after last_batch. A batch still waiting for its run ID blocks the ones after it."""
    batches = [e.get("batch") for e in entries]
    if any(type(b) is not int or b <= 0 for b in batches) or len(set(batches)) != len(batches):
        raise ValueError("invalid submission ledger")
    for e in sorted((e for e in entries if e["batch"] > last_batch), key=lambda e: e["batch"]):
        if e.get("run_id") is None:
            if e.get("outcome") is None:
                return None
            continue
        if any(type(e.get(k)) is not int or e[k] <= 0 for k in ("run_id", "job_id")):
            raise ValueError("submission is missing its job ID or run ID")
        if not isinstance(e.get("commit"), str) or not re.fullmatch(r"[a-f0-9]{40}", e["commit"]):
            raise ValueError("submission is missing its source commit")
        return e
    return None


def discover_next_run(config, state, client, bindings=None):
    if not config.get("monitor_future_runs") or state.get("status") != "PUBLISHED":
        return None
    last_batch = state.get("last_completed_batch", state.get("batch"))
    bound = next_binding(load_bindings(config) if bindings is None else bindings, last_batch)
    if bound is None:
        return None
    run = client.jobs.get_run(run_id=bound["run_id"])
    tasks = [t for t in W._field(run, "tasks") or () if W._field(t, "task_key") == config["task_key"]]
    task = tasks[0] if len(tasks) == 1 else None
    source = W._field(task, "git_source") or W._field(run, "git_source")
    branch = W._field(source, "git_branch") if source else None
    task_run_id = W._field(task, "run_id")
    if (W._field(run, "run_id") != bound["run_id"] or W._field(run, "job_id") != bound["job_id"]
            or W._resolved_git_commit(source) != bound["commit"] or branch not in (None, config["source_branch"])
            or type(task_run_id) is not int or task_run_id <= 0):
        raise ValueError("run does not match its submission binding")
    print("::notice title=watcher::read batch=%d job=%d run=%d" % (bound["batch"], bound["job_id"], bound["run_id"]), file=sys.stderr)
    return dict(config, batch=bound["batch"], run_id=bound["run_id"], job_id=bound["job_id"],
                task_run_id=task_run_id, source_commit=bound["commit"])


def advance_past_failure(root: Path):
    """A failed batch is consumed: the successor is a new run with the next batch number."""
    path = root / "WATCHER_STATE.json"
    state = json.loads(path.read_text()) if path.is_file() and not path.is_symlink() else {}
    if state.get("status") == "FAILED":
        state.update(status="PUBLISHED", last_completed_batch=state["batch"], last_run_id=state["run_id"], failed_run_id=state["run_id"])
        W.atomic_json(path, state)


if __name__ == "__main__":
    W.discover_next_run = discover_next_run
    if "--probe-only" not in sys.argv:
        advance_past_failure(Path("research/controller"))
    W.main()

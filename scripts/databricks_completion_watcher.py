"""Read-only Databricks completion watcher for the registered CPU controller batch.

The watcher never starts/stops jobs. It retrieves the notebook exit JSON only after
Databricks reports a successful terminal state, validates its controller envelope,
then atomically publishes the existing research/controller/results/<batch>_<run>.json.
"""
from __future__ import annotations
import argparse, json, math, os, re, tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ACTIVE_RUN = {
    "batch": 1,
    "run_id": 715219516282053,
    "job_id": 791539388474967,
    "task_run_id": 886977148969384,
    "source_commit": "8c28288c764f7e7876bd663c1b03bebe057f3e01",
}
TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}
SUCCESS = "SUCCESS"
MAX_RESPONSE = 5_000_000
RESULT_KEYS = {"units_run", "records_total", "halted", "blocked_chain", "blocked_noise",
               "noise_verdict", "fold_verdict", "work_remaining"}

def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(name, path)
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass

def api_get(host: str, token: str, endpoint: str, params: dict, opener=urlopen):
    req = Request(host + endpoint + "?" + urlencode(params),
                  headers={"Authorization": "Bearer " + token, "Accept": "application/json"})
    with opener(req, timeout=20) as response:
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("Databricks API response exceeds size limit")
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Databricks API returned a non-object response")
    return obj

def validate_host(host: str):
    p = urlsplit(host)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.query or p.fragment or p.path not in ("", "/"):
        raise ValueError("DATABRICKS_HOST must be an HTTPS workspace origin")

def validate_result(raw: str, batch: int, run_id: int):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_RESPONSE:
        raise ValueError("notebook result is missing or oversized")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not isinstance(payload.get("status"), str) or not re.fullmatch(r"RESEARCH_CONTROLLER_CPU_V1_(?:COMPLETE|HOLD_[A-Z0-9_]+)", payload["status"]):
        raise ValueError("notebook result is not a recognized controller terminal result")
    if payload.get("execution_device") != "cpu" or payload.get("quality_claim_allowed") is not False or payload.get("promotion_allowed") is not False:
        raise ValueError("controller safety envelope mismatch")
    gate = payload.get("quality_gate")
    result = gate.get("result") if isinstance(gate, dict) else None
    if not isinstance(gate, dict) or gate.get("status") != payload["status"] or not isinstance(result, dict) or not RESULT_KEYS.issubset(result):
        raise ValueError("controller quality-gate result schema is incomplete")
    if result.get("batch") != batch:
        raise ValueError("controller batch number does not match the pinned run")
    for key in RESULT_KEYS:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid numeric controller result field: " + key)
    if result["units_run"] < 0 or result["records_total"] < result["units_run"] or result["halted"] not in (0, 1) or result["work_remaining"] not in (0, 1):
        raise ValueError("controller result invariants failed")
    return payload

def poll(config: dict, state_path: Path, results_dir: Path, *, host=None, token=None, opener=urlopen):
    host = host if host is not None else os.environ.get("DATABRICKS_HOST", "")
    token = token if token is not None else os.environ.get("DATABRICKS_READONLY_TOKEN", "")
    if not host or not token:
        return {"status": "BLOCKED_CREDENTIALS", "required": ["DATABRICKS_HOST", "DATABRICKS_READONLY_TOKEN"]}
    validate_host(host)
    run_id, job_id = config.get("run_id"), config.get("job_id")
    task_run_id, batch = config.get("task_run_id"), config.get("batch")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (run_id, job_id, task_run_id, batch)):
        raise ValueError("invalid pinned active-run configuration")
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"schema": 1, "run_id": run_id}
    if state.get("schema") != 1 or state.get("run_id") != run_id:
        raise ValueError("watcher state does not match pinned run")
    result_path = results_dir / f"{batch}_{run_id}.json"
    if result_path.exists():
        state.update(status="PUBLISHED", result_path=str(result_path))
        atomic_json(state_path, state)
        return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": True}
    if state.get("status") in ("FAILED", "PUBLISHED"):
        return {"status": state["status"], "deduplicated": True}
    run = api_get(host, token, "/api/2.1/jobs/runs/get", {"run_id": run_id}, opener)
    if run.get("run_id") != run_id or run.get("job_id") != job_id:
        raise ValueError("Databricks run identity mismatch")
    git_source = run.get("git_source")
    if isinstance(git_source, dict) and git_source.get("git_commit") and git_source["git_commit"] != config.get("source_commit"):
        raise ValueError("Databricks source commit mismatch")
    tasks = run.get("tasks")
    if not isinstance(tasks, list) or not any(isinstance(t, dict) and t.get("run_id") == task_run_id for t in tasks):
        raise ValueError("Databricks task identity mismatch")
    life = (run.get("state") or {}).get("life_cycle_state")
    outcome = (run.get("state") or {}).get("result_state")
    if life not in TERMINAL:
        state.update(status="RUNNING", life_cycle_state=life, checked_at=os.environ.get("GITHUB_RUN_ID", "local"))
        atomic_json(state_path, state)
        return {"status": "RUNNING", "life_cycle_state": life}
    if life != "TERMINATED" or outcome != SUCCESS:
        state.update(status="FAILED", life_cycle_state=life, result_state=outcome)
        atomic_json(state_path, state)
        return {"status": "FAILED", "life_cycle_state": life, "result_state": outcome}
    output = api_get(host, token, "/api/2.1/jobs/runs/get-output", {"run_id": task_run_id}, opener)
    notebook = output.get("notebook_output")
    raw = notebook.get("result") if isinstance(notebook, dict) else None
    payload = validate_result(raw, batch, run_id)
    # Keep the notebook's validated JSON payload unchanged for the existing ingester.
    atomic_json(result_path, payload)
    state.update(status="PUBLISHED", life_cycle_state=life, result_state=outcome, result_path=str(result_path))
    atomic_json(state_path, state)
    return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": False}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="research/controller")
    a = p.parse_args()
    root = Path(a.root)
    try:
        config = json.loads((root/"ACTIVE_RUN.json").read_text(encoding="utf-8"))
        if config.get("schema") != 1 or not re.fullmatch(r"[a-f0-9]{40}", config.get("source_commit", "")):
            raise ValueError("invalid active-run pin")
        outcome = poll(config, root/"WATCHER_STATE.json", root/"results")
        print(json.dumps(outcome, sort_keys=True))
        if outcome["status"] == "BLOCKED_CREDENTIALS":
            return
        if outcome["status"] == "PUBLISHED":
            return
        if outcome["status"] in ("RUNNING", "FAILED"):
            return
        raise SystemExit(1)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "ERROR", "reason": type(exc).__name__}))
        raise SystemExit(1)

if __name__ == "__main__":
    main()

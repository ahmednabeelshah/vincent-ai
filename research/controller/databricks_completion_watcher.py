"""Read-only Databricks completion watcher for one pinned CPU research run.

Databricks access is authenticated with GitHub Actions OIDC via databricks-sdk.
The only Databricks operations used are Jobs GET run metadata and GET task output.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ACTIVE_RUN = {
    "batch": 1,
    "run_id": 715219516282053,
    "job_id": 791539388474967,
    "task_run_id": 886977148969384,
    "source_commit": "8c28288c764f7e7876bd663c1b03bebe057f3e01",
}
TERMINAL = {"TERMINATED", "SKIPPED", "INTERNAL_ERROR"}
SUCCESS = "SUCCESS"
MAX_RESULT_BYTES = 5_000_000
RESULT_KEYS = {
    "batch", "units_run", "records_total", "halted", "blocked_chain",
    "blocked_noise", "noise_verdict", "fold_verdict", "work_remaining",
}


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _enum_text(value):
    if value is None:
        return None
    raw = getattr(value, "value", value)
    return str(raw)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("refusing to replace symlink")
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def validate_host(host: str):
    parsed = urlsplit(host)
    if (
        parsed.scheme != "https" or not parsed.hostname or parsed.username
        or parsed.password or parsed.query or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("DATABRICKS_HOST must be an HTTPS workspace origin")


def validate_result(raw: str, batch: int):
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_RESULT_BYTES:
        raise ValueError("notebook result is missing or oversized")
    payload = json.loads(raw)
    status = payload.get("status") if isinstance(payload, dict) else None
    if not isinstance(status, str) or not re.fullmatch(
        r"RESEARCH_CONTROLLER_CPU_V1_(?:COMPLETE|HOLD_[A-Z0-9_]+)", status
    ):
        raise ValueError("notebook result is not a recognized controller terminal result")
    if (
        payload.get("execution_device") != "cpu"
        or payload.get("quality_claim_allowed") is not False
        or payload.get("promotion_allowed") is not False
    ):
        raise ValueError("controller safety envelope mismatch")
    gate = payload.get("quality_gate")
    result = gate.get("result") if isinstance(gate, dict) else None
    if (
        not isinstance(gate, dict) or gate.get("status") != status
        or not isinstance(result, dict) or not RESULT_KEYS.issubset(result)
    ):
        raise ValueError("controller quality-gate result schema is incomplete")
    if result.get("batch") != batch:
        raise ValueError("controller batch number does not match pinned run")
    for key in RESULT_KEYS - {"batch"}:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid numeric controller result field: " + key)
    if (
        result["units_run"] < 0 or result["records_total"] < result["units_run"]
        or result["halted"] not in (0, 1)
        or result["work_remaining"] not in (0, 1)
    ):
        raise ValueError("controller result invariants failed")
    return payload


def build_client(host: str, client_id: str):
    if not host or not client_id:
        return None
    validate_host(host)
    # GitHub OIDC federation exchanges the runner's short-lived identity token.
    # No Databricks PAT or client secret is stored in GitHub.
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient(host=host, client_id=client_id, auth_type="github-oidc")


def poll(config: dict, state_path: Path, results_dir: Path, *, client=None, host=None, client_id=None, probe_only=False):
    host = host if host is not None else os.environ.get("DATABRICKS_HOST", "")
    client_id = client_id if client_id is not None else os.environ.get("DATABRICKS_CLIENT_ID", "")
    if client is None:
        if not host or not client_id:
            return {"status": "BLOCKED_CONFIGURATION", "required": ["DATABRICKS_HOST", "DATABRICKS_CLIENT_ID"]}
        client = build_client(host, client_id)

    run_id, job_id = config.get("run_id"), config.get("job_id")
    task_run_id, batch = config.get("task_run_id"), config.get("batch")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (run_id, job_id, task_run_id, batch)):
        raise ValueError("invalid pinned active-run configuration")
    if state_path.is_symlink():
        raise ValueError("refusing symlink watcher state")
    identity = {"schema": 1, "run_id": run_id, "job_id": job_id, "task_run_id": task_run_id,
                "source_commit": config.get("source_commit")}
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else dict(identity)
    if state.get("schema") != 1 or state.get("run_id") != run_id or any(
        key in state and state[key] != value for key, value in identity.items()
    ):
        raise ValueError("watcher state does not match pinned run")

    result_path = results_dir / f"{batch}_{run_id}.json"
    if result_path.is_symlink():
        raise ValueError("refusing symlink result")
    existing_payload = None
    if result_path.is_file():
        existing_payload = json.loads(result_path.read_text(encoding="utf-8"))
        validate_result(json.dumps(existing_payload, allow_nan=False), batch)
        if (
            not probe_only and state.get("status") == "PUBLISHED"
            and all(state.get(key) == value for key, value in identity.items())
            and state.get("life_cycle_state") == "TERMINATED"
            and state.get("result_state") == SUCCESS
            and state.get("result_path") == str(result_path)
        ):
            return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": True}
    if not probe_only and state.get("status") == "PUBLISHED" and existing_payload is None:
        raise ValueError("watcher state says PUBLISHED but result file is missing")
    if not probe_only and state.get("status") == "FAILED" and existing_payload is None:
        return {"status": "FAILED", "deduplicated": True}

    run = client.jobs.get_run(run_id=run_id)
    if _field(run, "run_id") != run_id or _field(run, "job_id") != job_id:
        raise ValueError("Databricks run identity mismatch")
    git_source = _field(run, "git_source")
    source_commit = _field(git_source, "git_commit") if git_source else None
    if not source_commit or source_commit != config.get("source_commit"):
        raise ValueError("Databricks source commit missing or mismatched")
    tasks = _field(run, "tasks")
    if not isinstance(tasks, (list, tuple)) or not any(
        _field(task, "run_id") == task_run_id for task in tasks
    ):
        raise ValueError("Databricks task identity mismatch")

    state.update(identity)
    run_state = _field(run, "state")
    life = _enum_text(_field(run_state, "life_cycle_state"))
    outcome = _enum_text(_field(run_state, "result_state"))
    if life not in TERMINAL:
        if not probe_only:
            state.update(identity, status="RUNNING", life_cycle_state=life, result_state=outcome)
            atomic_json(state_path, state)
        return {"status": "RUNNING", "life_cycle_state": life, "probe_only": bool(probe_only)}

    if life != "TERMINATED" or outcome != SUCCESS:
        if not probe_only:
            state.update(identity, status="FAILED", life_cycle_state=life, result_state=outcome)
            atomic_json(state_path, state)
        return {"status": "FAILED", "life_cycle_state": life, "result_state": outcome, "probe_only": bool(probe_only)}

    output = client.jobs.get_run_output(run_id=task_run_id)
    notebook = _field(output, "notebook_output")
    raw = _field(notebook, "result") if notebook else None
    payload = validate_result(raw, batch)
    if probe_only:
        return {"status": "VALIDATED_PROBE", "result_status": payload["status"], "published": False}
    deduplicated = existing_payload is not None
    if existing_payload is not None:
        if existing_payload != payload:
            raise ValueError("existing published result conflicts with verified Databricks output")
    else:
        atomic_json(result_path, payload)
    state.update(identity, status="PUBLISHED", life_cycle_state=life, result_state=outcome, result_path=str(result_path))
    atomic_json(state_path, state)
    return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": deduplicated}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="research/controller")
    parser.add_argument("--probe-only", action="store_true", help="read-only status/output validation; do not write state or results")
    args = parser.parse_args()
    root = Path(args.root)
    try:
        config = json.loads((root / "ACTIVE_RUN.json").read_text(encoding="utf-8"))
        if config.get("schema") != 1 or not re.fullmatch(r"[a-f0-9]{40}", config.get("source_commit", "")):
            raise ValueError("invalid active-run pin")
        outcome = poll(config, root / "WATCHER_STATE.json", root / "results", probe_only=args.probe_only)
        print(json.dumps(outcome, sort_keys=True))
        if outcome["status"] == "BLOCKED_CONFIGURATION":
            raise SystemExit(2)
        if outcome["status"] in ("PUBLISHED", "RUNNING", "FAILED", "VALIDATED_PROBE"):
            return
        raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        # Do not print response bodies, bearer tokens, or provider error payloads.
        print(json.dumps({"status": "ERROR", "reason": type(exc).__name__}))
        raise SystemExit(1)


if __name__ == "__main__":
    main()

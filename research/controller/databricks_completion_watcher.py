"""Read-only Databricks completion watcher for one pinned CPU research run.

Databricks access uses OAuth M2M with a dedicated watcher service principal.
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


def _resolved_git_commit(git_source):
    """Return the actual commit used by a branch-based run, or its configured fixed commit."""
    if not git_source:
        return None
    snapshot = _field(git_source, "git_snapshot")
    used_commit = _field(snapshot, "used_commit") if snapshot else None
    return used_commit or _field(git_source, "git_commit")


def _resolved_source_branch(git_source, job):
    """Prefer run snapshot source; fall back to the read-only current Job settings."""
    branch = _field(git_source, "git_branch") if git_source else None
    if branch:
        return branch
    settings = _field(job, "settings") if job else None
    job_git_source = _field(settings, "git_source") if settings else None
    return _field(job_git_source, "git_branch") if job_git_source else None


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


def discover_next_run(config: dict, state: dict, client):
    """Find exactly one new run from the pinned controller job after the last published batch."""
    if not config.get("monitor_future_runs") or state.get("status") != "PUBLISHED":
        return None
    last_run_id = state.get("last_run_id", state.get("run_id"))
    last_batch = state.get("last_completed_batch", state.get("batch"))
    job_id = config.get("job_id")
    task_key = config.get("task_key")
    source_branch = config.get("source_branch")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (last_run_id, last_batch, job_id)):
        raise ValueError("invalid future-run cursor")
    if not isinstance(task_key, str) or not task_key or not isinstance(source_branch, str) or not source_branch:
        raise ValueError("future-run task/branch pin missing")

    listed = client.jobs.list_runs(job_id=job_id, limit=100, expand_tasks=True)
    summaries = list(listed)
    candidates = []
    for item in summaries:
        candidate_id = _field(item, "run_id")
        if isinstance(candidate_id, bool) or not isinstance(candidate_id, int):
            continue
        if candidate_id > last_run_id:
            candidates.append(candidate_id)
    candidates = sorted(set(candidates))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError("multiple unseen runs exist for the controller job; refusing ambiguous batch selection")

    run_id = candidates[0]
    run = client.jobs.get_run(run_id=run_id)
    if _field(run, "run_id") != run_id or _field(run, "job_id") != job_id:
        raise ValueError("new Databricks run identity mismatch")
    tasks = _field(run, "tasks")
    matching = [task for task in tasks or () if _field(task, "task_key") == task_key]
    if len(matching) != 1:
        raise ValueError("new Databricks run does not contain exactly one pinned controller task")
    task_git_source = _field(matching[0], "git_source")
    git_source = task_git_source or _field(run, "git_source")
    branch = _resolved_source_branch(git_source, client.jobs.get(job_id=job_id))
    commit = _resolved_git_commit(git_source)
    if branch != source_branch or not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("new Databricks run source branch/commit is not the pinned controller source")
    task_run_id = _field(matching[0], "run_id")
    if isinstance(task_run_id, bool) or not isinstance(task_run_id, int) or task_run_id <= 0:
        raise ValueError("new Databricks task run ID is invalid")

    next_config = dict(config)
    next_config.update(batch=last_batch + 1, run_id=run_id, task_run_id=task_run_id, source_commit=commit)
    return next_config

def build_client(host: str, client_id: str, client_secret: str):
    if not host or not client_id or not client_secret:
        return None
    validate_host(host)
    # Explicit M2M selection prevents fallback to an ambient PAT or OIDC identity.
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient(
        host=host, client_id=client_id, client_secret=client_secret,
        auth_type="oauth-m2m", scopes=["jobs:read"],
    )


def poll(config: dict, state_path: Path, results_dir: Path, *, client=None, host=None, client_id=None, client_secret=None, probe_only=False, config_path=None, diagnostic=None):
    def set_stage(value):
        if diagnostic is not None:
            diagnostic["stage"] = value

    set_stage("oauth.client_config")
    host = host if host is not None else os.environ.get("DATABRICKS_HOST", "")
    client_id = client_id if client_id is not None else os.environ.get("DATABRICKS_CLIENT_ID", "")
    client_secret = client_secret if client_secret is not None else os.environ.get("DATABRICKS_CLIENT_SECRET", "")
    if client is None:
        if not host or not client_id or not client_secret:
            return {"status": "BLOCKED_CONFIGURATION", "required": ["DATABRICKS_HOST", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"]}
        set_stage("oauth.client_init")
        client = build_client(host, client_id, client_secret)

    run_id, job_id = config.get("run_id"), config.get("job_id")
    task_run_id, batch = config.get("task_run_id"), config.get("batch")
    schema = config.get("schema")
    if schema not in (1, 2) or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (run_id, job_id, task_run_id, batch)):
        raise ValueError("invalid pinned active-run configuration")
    if state_path.is_symlink():
        raise ValueError("refusing symlink watcher state")
    identity = {"schema": schema, "batch": batch, "run_id": run_id, "job_id": job_id,
                "task_run_id": task_run_id, "source_commit": config.get("source_commit")}
    if schema == 2:
        identity.update(task_key=config.get("task_key"), source_branch=config.get("source_branch"))
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
        **identity, "last_completed_batch": batch - 1, "last_run_id": 0,
    }
    if state.get("schema") != schema or state.get("run_id") != run_id or any(
        key in state and state[key] != value for key, value in identity.items()
    ):
        raise ValueError("watcher state does not match pinned run")

    # A published batch advances the cursor. Discover exactly one subsequent run
    # from this same Databricks job, task key and Git branch without manual repinning.
    if schema == 2 and state.get("status") == "PUBLISHED":
        next_config = discover_next_run(config, state, client)
        if next_config is None:
            return {"status": "IDLE", "last_run_id": state.get("last_run_id", run_id),
                    "last_completed_batch": state.get("last_completed_batch", batch)}
        if not probe_only:
            if config_path is None:
                raise ValueError("config_path is required to persist a discovered run")
            atomic_json(config_path, next_config)
        previous_batch = state.get("last_completed_batch", batch)
        previous_run = state.get("last_run_id", run_id)
        config = next_config
        run_id, job_id = config["run_id"], config["job_id"]
        task_run_id, batch, schema = config["task_run_id"], config["batch"], config["schema"]
        identity = {"schema": schema, "batch": batch, "run_id": run_id, "job_id": job_id,
                    "task_run_id": task_run_id, "source_commit": config.get("source_commit"),
                    "task_key": config.get("task_key"), "source_branch": config.get("source_branch")}
        state = {**identity, "last_completed_batch": previous_batch, "last_run_id": previous_run}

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
            return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": True,
                    "result_status": existing_payload.get("status")}
    if not probe_only and state.get("status") == "PUBLISHED" and existing_payload is None:
        raise ValueError("watcher state says PUBLISHED but result file is missing")
    if not probe_only and state.get("status") == "FAILED" and existing_payload is None:
        return {"status": "FAILED", "deduplicated": True}

    set_stage("jobs.get_run")
    run = client.jobs.get_run(run_id=run_id)
    set_stage("validate.run_identity")
    if _field(run, "run_id") != run_id or _field(run, "job_id") != job_id:
        raise ValueError("Databricks run identity mismatch")
    tasks = _field(run, "tasks")
    expected_task_key = config.get("task_key")
    matching_tasks = [
        task for task in tasks or ()
        if _field(task, "run_id") == task_run_id
        and (not expected_task_key or _field(task, "task_key") == expected_task_key)
    ]
    if len(matching_tasks) != 1:
        raise ValueError("Databricks pinned task identity mismatch")
    task_git_source = _field(matching_tasks[0], "git_source")
    git_source = task_git_source or _field(run, "git_source")
    # For branch-based tasks, git_commit is unset; git_snapshot.used_commit is the actual resolved HEAD.
    source_commit = _resolved_git_commit(git_source)
    job_details = None
    source_branch = _field(git_source, "git_branch") if git_source else None
    if not source_branch:
        set_stage("jobs.get")
        job_details = client.jobs.get(job_id=job_id)
        source_branch = _resolved_source_branch(None, job_details)
    if diagnostic is not None:
        job_settings = _field(job_details, "settings") if job_details else None
        job_git_source = _field(job_settings, "git_source") if job_settings else None
        diagnostic.update(
            git_source_present=bool(git_source),
            git_snapshot_present=bool(_field(git_source, "git_snapshot") if git_source else None),
            source_commit_present=bool(source_commit),
            source_commit_matches=source_commit == config.get("source_commit"),
            source_branch_present=bool(source_branch),
            source_branch_matches=source_branch == config.get("source_branch"),
            job_source_present=bool(job_git_source),
            job_branch_present=bool(_field(job_git_source, "git_branch") if job_git_source else None),
            job_branch_matches=_field(job_git_source, "git_branch") == config.get("source_branch") if job_git_source else False,
        )
    set_stage("validate.source_commit")
    if not source_commit or source_commit != config.get("source_commit"):
        raise ValueError("Databricks source commit missing or mismatched")
    set_stage("validate.source_branch")
    if config.get("source_branch") and source_branch != config.get("source_branch"):
        raise ValueError("Databricks source branch missing or mismatched")
    set_stage("validate.task_identity")

    state.update(identity)
    set_stage("validate.run_state")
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

    set_stage("jobs.get_run_output")
    output = client.jobs.get_run_output(run_id=task_run_id)
    notebook = _field(output, "notebook_output")
    raw = _field(notebook, "result") if notebook else None
    set_stage("validate.task_output")
    payload = validate_result(raw, batch)
    if probe_only:
        return {"status": "VALIDATED_PROBE", "result_status": payload["status"], "published": False}
    deduplicated = existing_payload is not None
    if existing_payload is not None:
        if existing_payload != payload:
            raise ValueError("existing published result conflicts with verified Databricks output")
    else:
        atomic_json(result_path, payload)
    state.update(identity, status="PUBLISHED", life_cycle_state=life, result_state=outcome,
                 result_path=str(result_path), last_completed_batch=batch, last_run_id=run_id)
    atomic_json(state_path, state)
    return {"status": "PUBLISHED", "path": str(result_path), "deduplicated": deduplicated,
            "result_status": payload["status"]}


def safe_error_receipt(exc: Exception, stage: str = None, diagnostic: dict = None) -> dict:
    """Expose only token error class/status/code, never provider messages or response bodies."""
    receipt = {"status": "ERROR", "reason": type(exc).__name__}
    if isinstance(stage, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,63}", stage):
        receipt["stage"] = stage
    if isinstance(diagnostic, dict):
        for key in ("git_source_present", "git_snapshot_present", "source_commit_present",
                    "source_commit_matches", "source_branch_present", "source_branch_matches",
                    "job_source_present", "job_branch_present", "job_branch_matches"):
            value = diagnostic.get(key)
            if isinstance(value, bool):
                receipt[key] = value
    if type(exc).__name__ == "_TokenRequestError":
        status_code = getattr(exc, "status_code", None)
        oauth_error = getattr(exc, "error", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            receipt["http_status"] = status_code
        if isinstance(oauth_error, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", oauth_error):
            receipt["oauth_error"] = oauth_error
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="research/controller")
    parser.add_argument("--probe-only", action="store_true", help="read-only status/output validation; do not write state or results")
    args = parser.parse_args()
    root = Path(args.root)
    diagnostic = {}
    try:
        config = json.loads((root / "ACTIVE_RUN.json").read_text(encoding="utf-8"))
        if config.get("schema") not in (1, 2) or not re.fullmatch(r"[a-f0-9]{40}", config.get("source_commit", "")):
            raise ValueError("invalid active-run pin")
        if config.get("schema") == 2 and (
            not config.get("monitor_future_runs") or not config.get("task_key")
            or not config.get("source_branch")
        ):
            raise ValueError("invalid future-run monitoring policy")
        outcome = poll(config, root / "WATCHER_STATE.json", root / "results", probe_only=args.probe_only,
                       config_path=root / "ACTIVE_RUN.json", diagnostic=diagnostic)
        print(json.dumps(outcome, sort_keys=True))
        if outcome["status"] == "BLOCKED_CONFIGURATION":
            raise SystemExit(2)
        if outcome["status"] in ("PUBLISHED", "RUNNING", "FAILED", "VALIDATED_PROBE", "IDLE"):
            return
        raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        # Do not print response bodies, bearer tokens, or provider error payloads.
        print(json.dumps(safe_error_receipt(exc, diagnostic.get("stage"), diagnostic), sort_keys=True))
        raise SystemExit(1)


if __name__ == "__main__":
    main()

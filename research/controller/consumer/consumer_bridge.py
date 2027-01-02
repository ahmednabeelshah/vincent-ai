"""Fail-closed consumer for a pinned Databricks result publication.

The only path to Claude is: validate watcher receipt + exact publication commit +
controller integrity classes, persist a write-ahead reservation, then explicitly
run the existing Claude routine trigger. No Databricks API or compute operation.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, tempfile, time
from pathlib import Path
from typing import Callable
from . import controller as C
from . import claude_routine_trigger as trigger

KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
SHA_RE = re.compile(r"^[a-f0-9]{40}$")
RESULT_KEYS = {"units_run", "records_total", "halted", "blocked_chain", "blocked_noise", "noise_verdict", "fold_verdict", "work_remaining"}
MAX_BYTES = 5_000_000

class DelayedEvent(Exception):
    """Publication commit has not reached this checkout yet; safe to replay later."""

def read_json(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"missing, symlinked, or oversized JSON: {path.name}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"JSON object required: {path.name}")
    return obj

def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing symlink: {path.name}")
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try: os.unlink(tmp)
        except FileNotFoundError: pass

def git_output(args):
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()

def validate_publication(publication_sha: str, paths, git: Callable = git_output):
    if not isinstance(publication_sha, str) or not SHA_RE.fullmatch(publication_sha):
        raise ValueError("invalid publication commit SHA")
    try:
        git(["merge-base", "--is-ancestor", publication_sha, "HEAD"])
        blobs = {}
        for path in paths:
            at_publication = git(["rev-parse", f"{publication_sha}:{path}"])
            at_head = git(["rev-parse", f"HEAD:{path}"])
            if not at_publication or at_publication != at_head:
                raise ValueError(f"published identity blob changed on main: {path}")
            blobs[path] = at_publication
    except subprocess.CalledProcessError as exc:
        raise DelayedEvent("publication commit or one of its identity blobs is not available in this checkout") from exc
    return blobs

def validate_result(payload: dict, batch: int):
    if payload.get("status") != "RESEARCH_CONTROLLER_CPU_V1_COMPLETE":
        raise ValueError("Databricks controller did not report successful completion")
    if payload.get("execution_device") != "cpu" or payload.get("quality_claim_allowed") is not False or payload.get("promotion_allowed") is not False:
        raise ValueError("controller safety envelope mismatch")
    gate = payload.get("quality_gate")
    result = gate.get("result") if isinstance(gate, dict) else None
    if not isinstance(gate, dict) or gate.get("status") != payload["status"] or not isinstance(result, dict) or not RESULT_KEYS.issubset(result):
        raise ValueError("controller quality-gate schema incomplete")
    if isinstance(result.get("batch"), bool) or result.get("batch") != batch:
        raise ValueError("result batch identity mismatch")
    for key in RESULT_KEYS:
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"invalid numeric result field: {key}")
    if not (1 <= result["units_run"] <= 5) or result["records_total"] < result["units_run"]:
        raise ValueError("controller unit counts invalid")
    if result["halted"] != 0 or result["blocked_chain"] != 0 or result["blocked_noise"] != 0 or result["work_remaining"] not in (0, 1):
        raise ValueError("controller reports halted or blocked work")
    if result["noise_verdict"] not in (0, 1, 2, 3, 4) or result["fold_verdict"] not in (0, 1, 2, 3, 4, 5, 6):
        raise ValueError("unknown controller verdict")
    # In the existing controller, class 0 == OK. classify() emits OK only after
    # actual_model, parent_from_vault, parent_unchanged, frozen_unchanged and
    # marker_unchanged all equal 1; source_verified is supplied by the reviewed job.
    # A missing flag becomes REVIEW, so a nonzero/missing class cannot pass here.
    for i in range(result["units_run"]):
        required = ("kind", "seed", "control", "class", "attempts", "step", "step_seconds", "elapsed_s")
        row = {k: result.get(f"u{i}_{k}") for k in required}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row.values()):
            raise ValueError(f"unit {i} receipt is incomplete")
        if row["class"] != 0 or row["kind"] not in (1, 2, 3) or row["seed"] not in (0, 1) or row["control"] not in (0, 1):
            raise ValueError(f"unit {i} checkpoint integrity or identity failed")
        if row["attempts"] not in (1, 2) or row["step"] <= 0 or row["step_seconds"] <= 0 or row["elapsed_s"] <= 0:
            raise ValueError(f"unit {i} completion receipt invalid")
    return result

def validate_event(root: Path, batch: int, run_id: int, publication_sha: str, git: Callable = git_output):
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (batch, run_id)):
        raise ValueError("batch and run ID must be positive integers")
    config = read_json(root / "ACTIVE_RUN.json")
    expected = (config.get("batch"), config.get("run_id"), config.get("job_id"), config.get("task_run_id"))
    if config.get("schema") not in (1, 2) or expected[:2] != (batch, run_id) or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in expected):
        raise ValueError("dispatch identity does not match ACTIVE_RUN pin")
    source_commit = config.get("source_commit")
    if not isinstance(source_commit, str) or not SHA_RE.fullmatch(source_commit):
        raise ValueError("invalid pinned source commit")
    key = f"{batch}_{run_id}"
    rel = f"research/controller/results/{key}.json"
    validate_publication(publication_sha, [rel, "research/controller/WATCHER_STATE.json", "research/controller/ACTIVE_RUN.json"], git)
    watcher = read_json(root / "WATCHER_STATE.json")
    if config["schema"] == 1:
        watcher_identity = (watcher.get("schema"), watcher.get("run_id"), watcher.get("job_id"),
                            watcher.get("task_run_id"), watcher.get("source_commit"))
        expected_identity = (1, run_id, config["job_id"], config["task_run_id"], source_commit)
    else:
        watcher_identity = (watcher.get("schema"), watcher.get("batch"), watcher.get("run_id"),
                            watcher.get("job_id"), watcher.get("task_run_id"), watcher.get("source_commit"))
        expected_identity = (2, batch, run_id, config["job_id"], config["task_run_id"], source_commit)
    if watcher_identity != expected_identity:
        raise ValueError("watcher receipt identity mismatch")
    if config["schema"] == 2 and (
        watcher.get("task_key") != config.get("task_key")
        or watcher.get("source_branch") != config.get("source_branch")
        or config.get("monitor_future_runs") is not True
    ):
        raise ValueError("future-run watcher identity mismatch")
    if watcher.get("status") != "PUBLISHED" or watcher.get("life_cycle_state") != "TERMINATED" or watcher.get("result_state") != "SUCCESS" or watcher.get("result_path") != rel:
        raise ValueError("watcher does not prove successful terminal publication")
    results_dir = root / "results"
    result_files = list(results_dir.glob("*.json"))
    numbered = []
    for candidate in result_files:
        try:
            candidate_batch = int(candidate.stem.split("_", 1)[0])
        except (ValueError, IndexError) as exc:
            raise ValueError("unexpected file in controller result directory") from exc
        numbered.append((candidate_batch, candidate))
    numbered.sort(key=lambda item: (item[0], item[1].name))
    if not numbered or numbered[-1][0] != batch or numbered[-1][1].stem != key:
        raise ValueError("event is stale or not the latest pinned controller result")
    if len({item[0] for item in numbered}) != len(numbered):
        raise ValueError("multiple result files claim the same controller batch")
    path = root / "results" / f"{key}.json"
    payload = read_json(path)
    result = validate_result(payload, batch)
    return {"key": key, "result_path": rel, "payload": payload, "result": result,
            "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "publication_sha": publication_sha, "source_commit": source_commit,
            "job_id": config["job_id"], "task_run_id": config["task_run_id"],
            "task_key": config.get("task_key"), "source_branch": config.get("source_branch")}

def write_report(root: Path, event):
    result = event["result"]
    sections = ["# Controller report (generated)"]
    files = sorted((root / "results").glob("*.json"), key=lambda p: (int(p.stem.split("_", 1)[0]), p.name))
    for result_file in files[-5:]:
        payload = read_json(result_file)
        item = payload.get("quality_gate", {}).get("result", payload)
        sections.extend([f"## {result_file.stem}", "", C.render(item)])
    report = "\n\n".join(sections) + "\n"
    report_path = root / "REPORT.md"
    tmp = report_path.with_name(report_path.name + ".tmp")
    tmp.write_text(report, encoding="utf-8")
    os.replace(tmp, report_path)
    state = {"latest": event["key"], "attention": C.attention(result),
             "work_remaining": result.get("work_remaining"), "halted": result.get("halted"),
             "noise_verdict": result.get("noise_verdict"), "fold_verdict": result.get("fold_verdict")}
    atomic_json(root / "STATE.json", state)
    return state

def consume(root: Path, batch: int, run_id: int, publication_sha: str, git: Callable = git_output):
    event = validate_event(root, batch, run_id, publication_sha, git)
    state = write_report(root, event)
    return {"status": "CONSUMED", "key": event["key"], "attention": state["attention"], "result_sha256": event["result_sha256"]}

def reserve(root: Path, batch: int, run_id: int, publication_sha: str, now=None, git: Callable = git_output):
    event = validate_event(root, batch, run_id, publication_sha, git)
    state = read_json(root / "STATE.json")
    if state.get("latest") != event["key"]:
        raise ValueError("generated controller state does not match dispatched result")
    synthetic = {"commits": [{"added": [event["result_path"]], "modified": [], "removed": []}]}
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as f:
        json.dump(synthetic, f); event_file = Path(f.name)
    try:
        outcome = trigger.prepare(root, event_file, root / "NO_TEST_MARKER.json", now=now)
    finally:
        event_file.unlink(missing_ok=True)
    if outcome.get("status") == "RESERVED":
        ledger = trigger.load_state(root / trigger.STATE_NAME)
        entry = ledger["entries"][outcome["key"]]
        entry.update(publication_sha=event["publication_sha"], result_sha256=event["result_sha256"],
                     source_commit=event["source_commit"], job_id=event["job_id"], task_run_id=event["task_run_id"],
                     task_key=event.get("task_key"), source_branch=event.get("source_branch"))
        trigger.write_json(root / trigger.STATE_NAME, ledger)
    elif outcome.get("status") == "SKIP" and "already reserved or consumed" in outcome.get("reason", ""):
        outcome["status"] = "ALREADY_CONSUMED"
    return outcome

def dispatch(root: Path, key: str, now=None):
    if not isinstance(key, str) or not KEY_RE.fullmatch(key):
        raise ValueError("invalid ledger event key")
    return trigger.dispatch(root, key, now=now)

def reconcile(root: Path, key: str, decision: str, evidence: str, *, session_id=None, session_url=None, now=None):
    """Manual recovery only. Never calls the provider and never retries a reserved event."""
    if not isinstance(key, str) or not KEY_RE.fullmatch(key) or decision not in ("fired", "not_fired") or not isinstance(evidence, str) or len(evidence.strip()) < 12:
        raise ValueError("reconciliation requires a valid key, decision and evidence reference")
    path = root / trigger.STATE_NAME
    ledger = trigger.load_state(path)
    entry = ledger["entries"].get(key)
    if not isinstance(entry, dict) or entry.get("status") not in ("dispatching", "unknown"):
        raise ValueError("only ambiguous dispatching/unknown entries can be reconciled")
    stamp = time.time() if now is None else float(now)
    if decision == "fired":
        if not isinstance(session_id, str) or not trigger.SESSION_RE.fullmatch(session_id) or session_url != f"https://claude.ai/code/{session_id}":
            raise ValueError("confirmed fired reconciliation requires the exact provider session receipt")
        entry.update(status="fired", session_id=session_id, session_url=session_url, fired_at=stamp,
                     reconciled_at=stamp, reconciliation_evidence=evidence)
        ledger["last_success_at"] = stamp
    else:
        entry.update(status="reconciled_not_fired", reconciled_at=stamp, reconciliation_evidence=evidence)
    trigger.write_json(path, ledger)
    return {"status": entry["status"], "key": key}

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("consume", "reserve"):
        q = sub.add_parser(name); q.add_argument("--root", default="research/controller")
        q.add_argument("--batch", type=int, required=True); q.add_argument("--run-id", type=int, required=True)
        q.add_argument("--publication-sha", required=True)
    d = sub.add_parser("dispatch"); d.add_argument("--root", default="research/controller"); d.add_argument("--key", required=True)
    r = sub.add_parser("reconcile"); r.add_argument("--root", default="research/controller"); r.add_argument("--key", required=True)
    r.add_argument("--decision", choices=("fired", "not_fired"), required=True); r.add_argument("--evidence", required=True)
    r.add_argument("--session-id"); r.add_argument("--session-url")
    a = p.parse_args()
    try:
        if a.command == "consume": out = consume(Path(a.root), a.batch, a.run_id, a.publication_sha)
        elif a.command == "reserve": out = reserve(Path(a.root), a.batch, a.run_id, a.publication_sha)
        elif a.command == "dispatch": out = dispatch(Path(a.root), a.key)
        else: out = reconcile(Path(a.root), a.key, a.decision, a.evidence, session_id=a.session_id, session_url=a.session_url)
        print(json.dumps(out, sort_keys=True))
        if out.get("status") in ("UNKNOWN", "FAILED", "DELAYED"): raise SystemExit(1)
    except DelayedEvent as exc:
        print(json.dumps({"status": "DELAYED", "reason": str(exc)})); raise SystemExit(2)
    except SystemExit: raise
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "reason": type(exc).__name__ + ": " + str(exc)})); raise SystemExit(1)

if __name__ == "__main__": main()

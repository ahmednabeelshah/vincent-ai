"""CLI for the isolated Databricks coding proposal, CPU test, and receipt stages."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .client import (
    CodingEngineError, ConfigurationError, DatabricksClient, ProviderError,
    QuotaExceededError, AuthenticationError, assert_public_text,
)
from .pipeline import (
    ExternalCodingPipeline, make_fingerprint, safe_path, validate_context_paths, split_source_file, pack_context,
)
from .sandbox import run_isolated_tests, _validate_test_command, validate_python_source, validate_python_interfaces
from .diagnostics import classify_error, summarize_model_usage
from . import standing

def _read_json(path: Path, default: dict | None = None) -> dict:
    if not path.is_file():
        return {} if default is None else default
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CodingEngineError(f"Expected JSON object: {path}")
    return value

def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def _emit_output(**values) -> None:
    output = os.environ.get("GITHUB_OUTPUT")
    if not output:
        return
    with open(output, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            rendered = str(value).lower() if isinstance(value, bool) else str(value)
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", key) or "\n" in rendered or "\r" in rendered:
                raise CodingEngineError("Invalid single-line workflow output")
            handle.write(f"{key}={rendered}\n")

def _validate_task_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise CodingEngineError("task_id must be 1-64 safe ASCII letters, digits, dot, underscore or hyphen")
    return value

def _validate_target_branch(value: object) -> str:
    # Explicitly admit main and the owner-designated CPU inference FPOC branch.
    allowed = {"main", "research/cpu-inference-fpoc-20261224"}
    if not isinstance(value, str) or value not in allowed:
        raise CodingEngineError("target_branch is not in the owner-approved branch allowlist")
    return value

def _find_task(state_dir: Path, task_id: str | None = None) -> dict | None:
    if task_id is not None:
        task_id = _validate_task_id(task_id)
    queue = _read_json(state_dir / "queue.json", {"schema_version": 1, "tasks": []})
    tasks = queue.get("tasks")
    if not isinstance(tasks, list):
        raise CodingEngineError("Queue schema invalid")
    for task in tasks:
        if isinstance(task, dict) and (task_id is None or task.get("task_id") == task_id):
            return task
    return None

def _active_lease(state_dir: Path) -> dict:
    journal = _read_json(state_dir / "journal.json", {"schema_version": 1, "entries": {}, "active": None})
    active = journal.get("active")
    return active if isinstance(active, dict) else {}


PROVIDER_RETRY_MIN_SECONDS = 900
PROVIDER_RETRY_MAX_SECONDS = 86400


def _provider_retry_deadline(task: dict, failure: dict, now: float) -> tuple[int, int]:
    """Honor provider reset instructions; otherwise use capped, cadence-aligned backoff."""
    attempts = int(task.get("provider_retry_attempts", 0)) + 1
    task["provider_retry_attempts"] = attempts
    provider_at = failure.get("retry_at_epoch")
    delay = failure.get("retry_after_seconds")
    try:
        deadline = float(provider_at) if provider_at is not None else None
        if deadline is not None and not math.isfinite(deadline):
            deadline = None
    except (TypeError, ValueError, OverflowError):
        deadline = None
    if deadline is None:
        try:
            seconds = float(delay) if delay is not None else None
            if seconds is not None and not math.isfinite(seconds):
                seconds = None
        except (TypeError, ValueError, OverflowError):
            seconds = None
        if seconds is not None and seconds >= 0:
            deadline = now + seconds
    if deadline is None:
        seconds = min(PROVIDER_RETRY_MIN_SECONDS * (2 ** min(attempts - 1, 10)),
                      PROVIDER_RETRY_MAX_SECONDS)
        deadline = now + seconds
    deadline = max(deadline, now + PROVIDER_RETRY_MIN_SECONDS)
    return attempts, int(deadline)

def _load_repair_feedback(state_dir: Path, task: dict) -> tuple[str, str]:
    """Return prior patch/feedback only for a genuine CPU-test repair."""
    status = task.get("status", "QUEUED")
    if status == "QUEUED":
        # An initial proposal retry must not inherit stale or partial repair state.
        return "", ""
    if status != "REPAIR_PENDING":
        raise CodingEngineError("Task status is not eligible for proposal feedback")
    task_id = _validate_task_id(task.get("task_id"))
    feedback_path = state_dir / "pending" / f"{task_id}.json"
    patch_path = state_dir / "pending" / f"{task_id}.patch"
    if not feedback_path.is_file() or not patch_path.is_file():
        raise CodingEngineError("Repair task requires durable CPU-test feedback JSON and patch")
    prior = _read_json(feedback_path)
    feedback = prior.get("test_feedback")
    patch = patch_path.read_text(encoding="utf-8")
    if not isinstance(feedback, str) or not feedback.strip() or not patch.strip():
        raise CodingEngineError("Repair task requires non-empty CPU-test feedback and patch")
    expected = task.get("last_patch_sha256")
    if expected and (hashlib.sha256(patch.encode("utf-8")).hexdigest() != expected
                     or prior.get("last_patch_sha256") != expected):
        raise CodingEngineError("Durable correction patch checksum mismatch")
    assert_public_text(feedback, "durable CPU feedback")
    return patch, feedback


def _stage_checkpoint_paths(state_dir: Path, task_id: str) -> tuple[Path, Path]:
    tid = _validate_task_id(task_id)
    pending = state_dir / "pending"
    return pending / f"{tid}_stage.json", pending / f"{tid}_stage.patch"


def _clear_stage_checkpoint(state_dir: Path, task_id: str) -> None:
    meta_path, patch_path = _stage_checkpoint_paths(state_dir, task_id)
    for p in (meta_path, patch_path):
        try:
            if p.is_file():
                p.unlink()
        except OSError:
            pass


def load_validated_stage_checkpoint(
    state_dir: Path,
    task: dict,
    *,
    base_sha: str,
    policy: dict | None,
) -> dict | None:
    """Load and strictly revalidate a persisted generation- or review-stage checkpoint, or return None."""
    task_id = _validate_task_id(task.get("task_id"))
    meta_path, patch_path = _stage_checkpoint_paths(state_dir, task_id)
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    expected_policy = standing.policy_digest(policy) if policy else None
    stage = meta.get("stage")
    if (
        meta.get("schema_version") != 1
        or meta.get("task_id") != task_id
        or meta.get("base_sha") != base_sha
        or meta.get("policy_sha256") != expected_policy
        or stage not in ("generation", "review")
    ):
        return None
    analysis = meta.get("analysis")
    if not isinstance(analysis, str) or not analysis.strip():
        return None
    try:
        assert_public_text(analysis, "stage checkpoint analysis")
    except CodingEngineError:
        return None
    if stage == "generation":
        return {
            "stage": "generation",
            "analysis": analysis,
            "models": dict(meta.get("models") or {}),
            "usage": dict(meta.get("usage") or {}),
        }
    if meta.get("static_validation_passed") is not True or not patch_path.is_file():
        return None
    try:
        patch = patch_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    expected_sha = str(meta.get("patch_sha256") or "")
    if not patch.strip() or hashlib.sha256(patch.encode("utf-8")).hexdigest() != expected_sha:
        return None
    return {
        "stage": "review",
        "analysis": analysis,
        "patch": patch,
        "patch_sha256": expected_sha,
        "models": dict(meta.get("models") or {}),
        "usage": dict(meta.get("usage") or {}),
    }


def save_stage_checkpoint(
    out_dir: Path,
    *,
    task_id: str,
    base_sha: str | None,
    policy: dict | None,
    pipeline: Any,
) -> bool:
    """Persist verified analysis (stage='generation') or analysis+patch+static (stage='review')."""
    if not base_sha:
        return False
    analysis = str(getattr(pipeline, "last_analysis_text", "") or "")
    if not analysis.strip():
        return False
    patch = str(getattr(pipeline, "last_valid_patch", "") or "")
    patch_sha = str(getattr(pipeline, "last_valid_patch_sha256", "") or "")
    static_ok = bool(getattr(pipeline, "last_static_passed", False))
    out_dir.mkdir(parents=True, exist_ok=True)
    if static_ok and patch.strip():
        actual_sha = hashlib.sha256(patch.encode("utf-8")).hexdigest()
        if actual_sha != patch_sha:
            return False
        (out_dir / "stage_checkpoint.patch").write_text(patch, encoding="utf-8")
        _write_json(out_dir / "stage_checkpoint.json", {
            "schema_version": 1,
            "task_id": _validate_task_id(task_id),
            "base_sha": str(base_sha),
            "policy_sha256": standing.policy_digest(policy) if policy else None,
            "stage": "review",
            "static_validation_passed": True,
            "patch_sha256": actual_sha,
            "analysis": analysis,
            "models": dict(getattr(pipeline, "models", None) or {}),
            "usage": dict(getattr(pipeline, "usage", None) or {}),
            "saved_at": int(time.time()),
        })
        return True
    _write_json(out_dir / "stage_checkpoint.json", {
        "schema_version": 1,
        "task_id": _validate_task_id(task_id),
        "base_sha": str(base_sha),
        "policy_sha256": standing.policy_digest(policy) if policy else None,
        "stage": "generation",
        "static_validation_passed": False,
        "analysis": analysis,
        "models": dict(getattr(pipeline, "models", None) or {}),
        "usage": dict(getattr(pipeline, "usage", None) or {}),
        "saved_at": int(time.time()),
    })
    return True


def command_inspect(args) -> int:
    state = Path(args.state_dir)
    active = _active_lease(state)
    queue = _read_json(state / "queue.json", {"schema_version": 1, "tasks": []})
    now = time.time()
    task = None
    waiting_cooldown = None
    waiting_deadline = None
    items = queue.get("tasks", [])
    cooldowns = [item for item in items if isinstance(item, dict) and item.get("status") == "PROVIDER_COOLDOWN"]
    for item in (cooldowns if cooldowns else items):
        if not isinstance(item, dict):
            continue
        status = item.get("status", "QUEUED")
        if status in ("QUEUED", "REPAIR_PENDING"):
            task = item
            break
        if status == "PROVIDER_COOLDOWN":
            try:
                deadline = float(item.get("next_attempt_at"))
            except (TypeError, ValueError, OverflowError):
                deadline = float("inf")
            if deadline <= now:
                task = item
                waiting_deadline = deadline
                break
            if waiting_cooldown is None or deadline < waiting_deadline:
                waiting_cooldown = item
                waiting_deadline = deadline
    if task is None and waiting_cooldown is not None:
        task = waiting_cooldown
    ready = bool(task and (
        task.get("status", "QUEUED") in ("QUEUED", "REPAIR_PENDING")
        or (task.get("status") == "PROVIDER_COOLDOWN" and waiting_deadline is not None and waiting_deadline <= now)
    ))
    if active and active.get("expires_at", 0) > now:
        ready = False
    if task and task.get("status") == "PROVIDER_COOLDOWN":
        status = "PROVIDER_COOLDOWN_READY" if ready else "PROVIDER_COOLDOWN"
    else:
        status = task.get("status", "QUEUED") if task and ready else "IDLE"
    task_id = _validate_task_id(task.get("task_id")) if task else None
    try:
        retry_attempts = max(0, int(task.get("provider_retry_attempts", 0) or 0)) if task else 0
    except (TypeError, ValueError, OverflowError):
        retry_attempts = 0
    last_error = str(task.get("last_error_code", "")) if task else ""
    if not re.fullmatch(r"[A-Z0-9_]{1,64}", last_error):
        last_error = "OTHER" if last_error else None
    next_attempt_at = int(waiting_deadline) if (
        task and task.get("status") == "PROVIDER_COOLDOWN" and waiting_deadline is not None
        and math.isfinite(waiting_deadline)
    ) else None
    result = {
        "ready": ready,
        "task_id": task_id if ready else None,
        "status": status,
        "pending_task_id": task_id if task and not ready else None,
        "next_attempt_at": next_attempt_at,
        "provider_retry_attempts": retry_attempts,
        "last_error_code": last_error,
    }
    print(json.dumps(result, sort_keys=True))
    _emit_output(
        ready=ready, task_id=task_id if ready else "",
        pending_task_id=task_id if task and not ready else "",
        next_attempt_at=next_attempt_at or "",
        provider_retry_attempts=retry_attempts,
        last_error_code=last_error or "",
    )
    return 0


def _validate_task_authorization(task: dict) -> int:
    """Require explicit task-scoped owner consent; unverified pricing is one-cycle only."""
    auth = task.get("owner_authorization")
    if not isinstance(auth, dict) or auth.get("owner_authorized") is not True:
        raise CodingEngineError("Task lacks explicit owner authorization")
    if auth.get("authorized_task_id") != task.get("task_id"):
        raise CodingEngineError("Owner authorization does not match this task")
    billing = auth.get("billing_status")
    try:
        max_cycles = int(auth.get("maximum_live_cycles", 1))
    except (TypeError, ValueError):
        raise CodingEngineError("Invalid owner-authorized live-cycle limit") from None
    if not 1 <= max_cycles <= 3:
        raise CodingEngineError("Owner-authorized live-cycle limit is outside policy")
    if billing == "UNVERIFIED":
        if auth.get("cost_risk_accepted") is not True or max_cycles != 1:
            raise CodingEngineError("Unverified inference pricing requires explicit one-cycle cost-risk acceptance")
    elif billing != "VERIFIED_FREE":
        raise CodingEngineError("Inference billing status is not admitted")
    return max_cycles


def _classify_unclaimed_reason(
    *,
    items: list,
    policy: dict | None,
    policy_status: str | None,
    unresolved_quota: bool,
    now: float,
) -> str:
    """Return a precise, non-conflated claim rejection reason."""
    if unresolved_quota:
        return "QUOTA_EXHAUSTED"
    if policy and policy_status == "PENDING_LIVE_VALIDATION":
        val_id = policy.get("validation_task_id")
        val_task = next(
            (t for t in items if isinstance(t, dict) and t.get("task_id") == val_id),
            None,
        )
        if val_task is not None:
            v_status = str(val_task.get("status") or "")
            v_err = str(val_task.get("last_error_code") or "")
            if v_status == "PROVIDER_HOLD" or v_err in standing.HOLD_CODES:
                return "SECURITY_OR_PROVIDER_HOLD"
            if v_status == "REVIEW_HOLD" and (
                v_err.startswith("PATCH_")
                or v_err in ("CYCLE_DEADLINE", "ENGINE_FAILURE", "OWNER_LIVE_CYCLE_LIMIT")
            ):
                return "VALIDATION_TASK_FAILED"
        return "PENDING_LIVE_VALIDATION"
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("status") == "PROVIDER_COOLDOWN":
            try:
                if float(item.get("next_attempt_at")) > now:
                    return "PROVIDER_COOLDOWN"
            except (TypeError, ValueError, OverflowError):
                return "PROVIDER_COOLDOWN"
    if any(isinstance(t, dict) and t.get("status") in ("QUEUED", "REPAIR_PENDING") for t in items):
        return "NO_ELIGIBLE_TASK"
    return "QUEUE_EMPTY"


def command_claim(args) -> int:
    """Serialize admission across concurrent processes sharing the durable state directory.

    GitHub's workflow-level concurrency gate serializes hosted controller invocations;
    this advisory lock makes the journal/queue transaction exactly-once for concurrent
    local processes and any workers sharing the same mounted state directory.
    """
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    lock_path = state / ".claim-admission.lock"
    with lock_path.open("a+", encoding="ascii") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            return _command_claim_with_lock(args)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _command_claim_with_lock(args) -> int:
    state = Path(args.state_dir)
    journal_path = state / "journal.json"
    queue_path = state / "queue.json"
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,99}", str(args.run_id)):
        raise CodingEngineError("Invalid run identity")
    if (state / "receipts" / f"{args.run_id}.json").is_file():
        print(json.dumps({"claimed": False, "reason": "RUN_ALREADY_RECORDED"}))
        _emit_output(claimed=False, task_id="", target_branch="")
        return 0
    journal = _read_json(journal_path, {"schema_version": 1, "entries": {}, "active": None})
    now = time.time()
    current = journal.get("active")
    if isinstance(current, dict) and current.get("expires_at", 0) > now:
        if current.get("run_id") != args.run_id:
            raise CodingEngineError("Another external coding cycle holds the state lease")
        # A workflow rerun with the same run ID must not repeat inference.
        print(json.dumps({"claimed": False, "reason": "RUN_ALREADY_CLAIMED"}))
        _emit_output(claimed=False, task_id="", target_branch="")
        return 0
    queue = _read_json(queue_path, {"schema_version": 1, "tasks": []})
    if isinstance(current, dict):
        interrupted = next((item for item in queue.get("tasks", []) if item.get("task_id") == current.get("task_id")), None)
        old_run = str(current.get("run_id", ""))
        if re.fullmatch(r"[A-Za-z0-9._-]+", old_run) and (state / "inferaft-quota.json").is_file():
            try:
                from .quota import DailyTokenLedger
                DailyTokenLedger(state).record_uncertain_run(old_run)
            except (OSError, ValueError, TypeError, CodingEngineError):
                pass
        if interrupted is not None:
            interrupted["status"] = "HOLD_INCOMPLETE_RECEIPT"
            interrupted["last_error_code"] = "INTERRUPTED_LEASE"
            interrupted["owner_authorized_live_cycle_completed_at"] = int(now)
            if re.fullmatch(r"[A-Za-z0-9._-]+", old_run):
                receipt = state / "receipts" / f"{old_run}.json"
                if not receipt.exists():
                    _write_json(receipt, {"status": "HOLD_INCOMPLETE_RECEIPT", "failure_code": "INTERRUPTED_LEASE",
                                          "task_id": interrupted["task_id"], "run_id": old_run, "updated_at": int(now)})
            journal.setdefault("entries", {})[interrupted["task_id"]] = {
                "status": "HOLD_INCOMPLETE_RECEIPT", "error_code": "INTERRUPTED_LEASE",
                "task_id": interrupted["task_id"], "updated_at": int(now)}
            _write_json(queue_path, queue)
        journal["active"] = None
        _write_json(journal_path, journal)
    # Bounded automatic recovery (at most once per task) for VERIFIED_FREE tasks
    # interrupted by lease expiry, cancellation, or CYCLE_DEADLINE.
    # Never retries security, billing, auth, or quota holds, and never replays a run_id.
    recoverable_incomplete = {"INTERRUPTED_LEASE", "CYCLE_TIMEOUT_CANCELLED", None}
    recovered_any = False
    for item in queue.get("tasks", []):
        if not isinstance(item, dict):
            continue
        auth = item.get("owner_authorization") or {}
        if auth.get("billing_status") != "VERIFIED_FREE":
            continue
        if int(item.get("auto_recovery_attempts", 0) or 0) >= 1:
            continue
        if int(item.get("owner_authorized_live_cycles_started", 0) or 0) > 1:
            continue
        err = item.get("last_error_code")
        is_incomplete = (
            item.get("status") == "HOLD_INCOMPLETE_RECEIPT"
            and err in recoverable_incomplete
            and not item.get("last_patch_sha256")
        )
        is_deadline = (
            item.get("status") == "REVIEW_HOLD"
            and err == "CYCLE_DEADLINE"
        )
        if is_incomplete or is_deadline:
            item["status"] = "QUEUED"
            item["auto_recovery_attempts"] = int(item.get("auto_recovery_attempts", 0) or 0) + 1
            item["owner_authorized_live_cycles_started"] = 0
            item.pop("owner_authorized_live_cycle_completed_at", None)
            item["last_recovered_from"] = err or "INCOMPLETE_RECEIPT"
            recovered_any = True
    if recovered_any:
        _write_json(queue_path, queue)
    if (state / "inferaft-quota.json").is_file() or os.environ.get("INFERAFT_API_KEY"):
        from .quota import DailyTokenLedger
        try:
            DailyTokenLedger(state).ensure_safe_to_claim(min_tokens=1024)
        except CodingEngineError as exc:
            reason = getattr(exc, "code", "QUOTA_STATE_UNAVAILABLE")
            print(json.dumps({"claimed": False, "reason": reason}))
            _emit_output(claimed=False, task_id="", target_branch="", reason=reason)
            return 0
    # Enforce 15-minute DeepSeek research cadence while controller monitors every 5 minutes (0 tokens).
    min_interval = int(os.environ.get("VINCENT_DEEPSEEK_MIN_INTERVAL_SECONDS", "900") or "900")
    if min_interval > 0 and ((state / "inferaft-quota.json").is_file() or os.environ.get("INFERAFT_API_KEY")):
        last_claim = float(journal.get("last_deepseek_claim_at") or 0.0)
        if last_claim > 0 and (now - last_claim) < min_interval:
            remaining_s = int(min_interval - (now - last_claim))
            print(json.dumps({"claimed": False, "reason": "DEEPSEEK_CADENCE_COOLDOWN", "retry_in_seconds": remaining_s}))
            _emit_output(claimed=False, task_id="", target_branch="", reason="DEEPSEEK_CADENCE_COOLDOWN")
            return 0
    policy = standing.read_policy(state)
    policy_status = None
    if policy:
        policy_status = standing.standing_status(state, queue, journal, policy)
        if policy_status in ("OWNER_REVOKED", "PROVIDER_OR_SECURITY_HOLD"):
            (state / "DASHBOARD.md").write_text(standing.dashboard(state, queue, journal, policy))
            print(json.dumps({"claimed": False, "reason": policy_status, "standing_status": policy_status}))
            _emit_output(claimed=False, task_id="", target_branch="", reason=policy_status)
            return 0
        eligible = {"QUEUED", "REPAIR_PENDING", "PROVIDER_COOLDOWN"}
        if policy_status == "ACTIVE" and not any(t.get("status") in eligible for t in queue["tasks"]):
            standing.discover(Path(__file__).resolve().parents[2], queue, policy)
            _write_json(queue_path, queue)
        (state / "DASHBOARD.md").write_text(standing.dashboard(state, queue, journal, policy))
    task = None
    resume_from_cooldown = False
    queue_changed = False
    items = queue.get("tasks", [])
    if policy and policy_status == "PENDING_LIVE_VALIDATION":
        items = [t for t in items if t.get("task_id") == policy["validation_task_id"]]
    cooldowns = [item for item in items if isinstance(item, dict) and item.get("status") == "PROVIDER_COOLDOWN"]
    unresolved_quota = any(isinstance(item, dict) and item.get("status") == "PROVIDER_HOLD"
                           and item.get("last_error_code") == "QUOTA_OR_RATE_LIMIT" for item in items)
    for item in ([] if unresolved_quota else (cooldowns if cooldowns else items)):
        if not isinstance(item, dict):
            continue
        item_status = item.get("status", "QUEUED")
        if item_status in ("QUEUED", "REPAIR_PENDING"):
            task = item
            break
        if item_status == "PROVIDER_COOLDOWN":
            try:
                deadline = float(item.get("next_attempt_at"))
            except (TypeError, ValueError, OverflowError):
                deadline = float("inf")
            if not math.isfinite(deadline):
                item["status"] = "PROVIDER_HOLD"
                item["last_error_code"] = "INVALID_PROVIDER_RETRY_DEADLINE"
                queue_changed = True
                continue
            if deadline > now:
                continue
            resume = item.get("provider_resume_status", "QUEUED")
            if resume not in ("QUEUED", "REPAIR_PENDING"):
                raise CodingEngineError("Provider cooldown has an invalid resume status")
            item["status"] = resume
            item.pop("next_attempt_at", None)
            item.pop("provider_resume_status", None)
            item.pop("provider_retry_after_seconds", None)
            task = item
            resume_from_cooldown = True
            queue_changed = True
            break
    if task is not None:
        _validate_task_id(task.get("task_id"))
        try:
            max_cycles = _validate_task_authorization(task)
            if task.get("owner_authorization", {}).get("standing_policy_id"):
                if not policy or standing.standing_status(state, queue, journal, policy) != "ACTIVE":
                    raise CodingEngineError("Standing authorization unavailable")
                standing.validate_standing_task(task, policy)
        except CodingEngineError:
            task["status"] = "PROVIDER_HOLD"
            task["last_error_code"] = "OWNER_AUTHORIZATION_REQUIRED"
            _write_json(queue_path, queue)
            journal["active"] = None
            _write_json(journal_path, journal)
            print(json.dumps({"claimed": False, "reason": "OWNER_AUTHORIZATION_REQUIRED"}))
            _emit_output(claimed=False, task_id="", target_branch="", reason="OWNER_AUTHORIZATION_REQUIRED")
            return 0
        started = int(task.get("owner_authorized_live_cycles_started", 0) or 0)
        cpu_resume = (task.get("status") == "REPAIR_PENDING"
                      and task.get("owner_authorization", {}).get("allow_cpu_self_correction") is True
                      and started == 1 and int(task.get("cpu_corrections", 0)) in (1, 2))
        if cpu_resume:
            _load_repair_feedback(state, task)
        if resume_from_cooldown or cpu_resume:
            if started != 1 or max_cycles != 1:
                task["status"] = "PROVIDER_HOLD"
                task["last_error_code"] = "INVALID_COOLDOWN_RESUME"
                _write_json(queue_path, queue)
                journal["active"] = None
                _write_json(journal_path, journal)
                print(json.dumps({"claimed": False, "reason": "INVALID_COOLDOWN_RESUME"}))
                _emit_output(claimed=False, task_id="", target_branch="", reason="INVALID_COOLDOWN_RESUME")
                return 0
            if resume_from_cooldown:
                task["provider_resume_count"] = int(task.get("provider_resume_count", 0) or 0) + 1
            queue_changed = True
        else:
            if started >= max_cycles:
                task["status"] = "REVIEW_HOLD"
                task["last_error_code"] = "OWNER_LIVE_CYCLE_LIMIT"
                _write_json(queue_path, queue)
                journal["active"] = None
                _write_json(journal_path, journal)
                print(json.dumps({"claimed": False, "reason": "OWNER_LIVE_CYCLE_LIMIT"}))
                _emit_output(claimed=False, task_id="", target_branch="", reason="OWNER_LIVE_CYCLE_LIMIT")
                return 0
            task["owner_authorized_live_cycles_started"] = started + 1
            task["owner_authorized_live_cycle_started_at"] = int(now)
            queue_changed = True
    if task is None:
        journal["active"] = None
        if queue_changed:
            _write_json(queue_path, queue)
        _write_json(journal_path, journal)
        reason = _classify_unclaimed_reason(
            items=items,
            policy=policy,
            policy_status=policy_status,
            unresolved_quota=unresolved_quota,
            now=now,
        )
        payload: dict[str, Any] = {"claimed": False, "reason": reason}
        if policy_status:
            payload["standing_status"] = policy_status
        if policy and policy_status == "PENDING_LIVE_VALIDATION":
            payload["validation_task_id"] = policy["validation_task_id"]
        print(json.dumps(payload, sort_keys=True))
        _emit_output(claimed=False, task_id="", target_branch="", reason=reason)
        return 0
    if queue_changed or resume_from_cooldown:
        _write_json(queue_path, queue)
    target_branch = _validate_target_branch(task.get("target_branch", "main"))
    journal["active"] = {
        "task_id": str(task.get("task_id", "")),
        "run_id": str(args.run_id),
        "claimed_at": now,
        "expires_at": now + max(60, int(args.lease_seconds)),
    }
    if (state / "inferaft-quota.json").is_file() or os.environ.get("INFERAFT_API_KEY"):
        journal["last_deepseek_claim_at"] = now
    _write_json(queue_path, queue)
    _write_json(journal_path, journal)
    print(json.dumps({"claimed": True, "task_id": task.get("task_id"),
                      "target_branch": target_branch, "reused": False}))
    _emit_output(claimed=True, task_id=task.get("task_id", ""), target_branch=target_branch,
                 target_ref=task.get("logical_base_sha") or target_branch)
    return 0

def _git(root: Path, *args: str):
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=False)
    if result.returncode:
        raise CodingEngineError((result.stderr or result.stdout)[-2000:])
    return result.stdout.strip()

def _load_task_context(repo: Path, task: dict, max_batch_tokens: int = 48000):
    paths = task.get("context_paths", [])
    if not isinstance(paths, list) or not paths:
        raise CodingEngineError("Task must specify public context_paths")
    editable = task.get("editable_paths", [])
    if isinstance(editable, list) and editable:
        from .pipeline import validate_editable_paths
        paths = list(paths) + [p for p in validate_editable_paths(editable) if (repo / p).is_file()]
    paths = validate_context_paths(paths)
    chunks = []
    hashes = {}
    for rel in paths:
        rel = safe_path(rel)
        if rel.startswith(("data/", "datasets/", "frontier_state/", "checkpoints/", "weights/")):
            raise CodingEngineError(f"Private/protected context path refused: {rel}")
        source = repo / rel
        cursor = repo
        for part in Path(rel).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise CodingEngineError(f"Context path contains a symlink: {rel}")
        if not source.is_file() or not source.resolve().is_relative_to(repo.resolve()):
            raise CodingEngineError(f"Context file missing or unsafe: {rel}")
        raw = source.read_text(encoding="utf-8")
        assert_public_text(raw, field=f"repository context {rel}")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        hashes[rel] = digest
        chunks.extend(split_source_file(rel, raw, max_tokens=max_batch_tokens))
    batches = pack_context(chunks, max_tokens=max_batch_tokens)
    return batches, hashes

def _static_candidate(repo: Path, patch: str, editable_paths: list[str], restricted_function=None, scopes=None) -> None:
    """Apply only in a disposable local clone and parse, never import/execute."""
    from .pipeline import validate_patch
    changed = validate_patch(patch, editable_paths)
    with tempfile.TemporaryDirectory(prefix="vincent-static-") as tmp:
        clone = Path(tmp) / "checkout"
        proc = subprocess.run(["git", "clone", "--shared", "--no-checkout", str(repo), str(clone)],
                              capture_output=True, text=True)
        if proc.returncode:
            raise CodingEngineError("Static validation checkout failed")
        _git(clone, "checkout", "--detach", _git(repo, "rev-parse", "HEAD"))
        for relative in changed:
            path = clone / relative
            if not path.resolve().is_relative_to(clone) or any(
                    part.is_symlink() for part in [path, *path.parents] if part != clone):
                raise CodingEngineError("Static validation rejected symlink path")
        applied = subprocess.run(["git", "apply", "--check", "-"], cwd=clone, input=patch,
                                 text=True, capture_output=True)
        if applied.returncode:
            raise CodingEngineError("Static validation git apply check failed")
        applied = subprocess.run(["git", "apply", "-"], cwd=clone, input=patch,
                                 text=True, capture_output=True)
        if applied.returncode:
            raise CodingEngineError("Static validation git apply failed")
        _git(clone, "diff", "--check")
        for relative in changed:
            if relative.endswith(".py"):
                path = clone / relative
                if not path.is_file():
                    raise CodingEngineError(f"Required Python source removed: {relative}")
                source = path.read_text(encoding="utf-8")
                validate_python_source(source, relative)
                old = repo / relative
                if restricted_function:
                    standing.validate_function_scope(old.read_text(encoding="utf-8"), source, restricted_function)
                if scopes:
                    from .structured import validate_scope
                    validate_scope(old.read_text(encoding="utf-8"), source,
                                   [scope for scope in scopes if scope["path"] == relative])
                validate_python_interfaces(source, old.read_text(encoding="utf-8") if old.is_file() else None,
                                           relative, clone)


def command_propose(args) -> int:
    repo = Path(args.repo).resolve()
    state = Path(args.state_dir)
    task = _find_task(state, args.task_id)
    if not task:
        raise CodingEngineError("Claimed task is not present in queue")
    if task.get("status", "QUEUED") not in ("QUEUED", "REPAIR_PENDING"):
        raise CodingEngineError("Task status is not eligible")
    active = _active_lease(state)
    if (active.get("task_id") != task.get("task_id") or active.get("run_id") != os.environ.get("GITHUB_RUN_ID")
            or active.get("expires_at", 0) <= time.time()):
        raise CodingEngineError("This workflow does not own the task lease")
    _validate_task_authorization(task)
    policy = standing.read_policy(state)
    if task.get("owner_authorization", {}).get("standing_policy_id"):
        if not policy or standing.standing_status(state, _read_json(state / "queue.json"),
                                                  _read_json(state / "journal.json"), policy) != "ACTIVE":
            raise CodingEngineError("Standing authorization unavailable")
        standing.validate_standing_task(task, policy)
    if policy and not policy["enabled"]:
        error = CodingEngineError("Owner revoked external coding")
        error.code = "OWNER_REVOKED"
        raise error
    if int(task.get("owner_authorized_live_cycles_started", 0)) < 1:
        raise CodingEngineError("Claim did not persist authorization consumption")
    target_branch = _validate_target_branch(task.get("target_branch", "main"))
    checkout_branch = _git(repo, "branch", "--show-current")
    if checkout_branch != target_branch and not (checkout_branch == "" and task.get("logical_base_sha")):
        raise CodingEngineError("Source checkout does not match the task target_branch")
    base_sha = _git(repo, "rev-parse", "HEAD")
    args._proposal_base_sha = base_sha
    pinned = task.get("logical_base_sha")
    if pinned and pinned != base_sha:
        raise CodingEngineError("Logical-cycle base changed; hold rather than retry on a different checkout")
    if _git(repo, "status", "--porcelain"):
        raise CodingEngineError("Source checkout must be clean")
    test_command = task.get("test_command")
    if not isinstance(test_command, list) or not test_command:
        raise CodingEngineError("Task must supply an explicit Python test command")
    if not isinstance(task.get("task"), str) or not task.get("task").strip():
        raise CodingEngineError("Task objective must be a non-empty string")
    _validate_task_id(task.get("task_id"))
    editable = task.get("editable_paths")
    if not isinstance(editable, list):
        raise CodingEngineError("editable_paths must be a non-empty list")
    restricted = standing.restricted_function(task)
    experiment = task.get("experiment_spec")
    if experiment:
        from .discovery import verify_sources
        if verify_sources(repo, experiment) != editable:
            raise CodingEngineError("Experiment source authorization changed")
    if restricted and editable != ["vincent/benchmarks/metrics.py"]:
        raise CodingEngineError("Scoped task must retain the approved pure metric file")
    _validate_test_command(test_command, repo)
    benchmark_command = task.get("benchmark_command")
    if benchmark_command is not None:
        if not isinstance(benchmark_command, list) or not benchmark_command:
            raise CodingEngineError("benchmark_command must be a non-empty Python command list")
        _validate_test_command(benchmark_command, repo)
    cycle_started = time.monotonic()
    cycle_deadline = cycle_started + max(60, int(args.cycle_seconds))
    batches, context_hashes = _load_task_context(repo, task)
    fingerprint = make_fingerprint(str(task["task"]), base_sha, editable, context_hashes, test_command)
    journal = _read_json(state / "journal.json", {"entries": {}})
    duplicate = journal.get("entries", {}).get(fingerprint, {})
    if duplicate.get("status") in ("AWAITING_HUMAN_REVIEW", "TESTED_CANDIDATE_PUSHED", "COMPLETED", "ACCEPTED", "REJECTED"):
        raise CodingEngineError("Task fingerprint already has a terminal candidate/review receipt; duplicate execution refused")
    prior_patch, feedback = _load_repair_feedback(state, task)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    from .providers import build_default_coding_client
    use_router = bool(
        os.environ.get("INFERAFT_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("VINCENT_CODING_PROVIDER_ORDER")
        or os.environ.get("VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED", "").lower() == "true"
    )
    client_obj = (
        build_default_coding_client(
            state_dir=state,
            databricks_cls=DatabricksClient,
            run_id=os.environ.get("GITHUB_RUN_ID", ""),
            task_id=str(task["task_id"]),
            require_verified_free=True,
        )
        if use_router
        else DatabricksClient()
    )
    acceptance_test_source = ""
    acceptance_test_sha256 = None
    with client_obj as client:
        cycle_token_budget = None
        if (state / "inferaft-quota.json").is_file() or os.environ.get("INFERAFT_API_KEY"):
            from .quota import (
                DailyTokenLedger,
                INFERAFT_DAILY_FREE_ALLOWANCE,
                INFERAFT_DEFAULT_VINCENT_CAP,
                INFERAFT_PERSONAL_RESERVE,
            )

            wf_count = len(task.get("weakness_findings") or [])
            complexity = 1.0 + min(2.0, 0.25 * wf_count)
            if task.get("generate_independent_acceptance_test"):
                complexity += 0.5
            try:
                ledger = getattr(client, "ledger", None) or DailyTokenLedger(
                    state,
                    provider="inferaft",
                    daily_allowance=INFERAFT_DAILY_FREE_ALLOWANCE,
                    vincent_cap=INFERAFT_DEFAULT_VINCENT_CAP,
                    personal_reserve=INFERAFT_PERSONAL_RESERVE,
                )
                ledger.ensure_safe_to_claim(min_tokens=1)
                cycle_token_budget = ledger.adaptive_cycle_budget(complexity=complexity)
            except QuotaExceededError:
                raise
            except (OSError, ValueError, TypeError, CodingEngineError) as exc:
                raise QuotaExceededError(
                    f"Quota or adaptive budget initialization failed: {type(exc).__name__}",
                    status_code=None,
                    code="QUOTA_STATE_UNAVAILABLE",
                    retry_eligible=False,
                ) from exc
            if not isinstance(cycle_token_budget, int) or cycle_token_budget <= 0:
                raise QuotaExceededError(
                    "Adaptive cycle budget exhausted; deferring DeepSeek execution",
                    status_code=429,
                    code="QUOTA_OR_RATE_LIMIT",
                    retry_eligible=True,
                )
            client.cycle_token_budget = cycle_token_budget
            client.cycle_tokens_used = 0
            for prov in getattr(client, "providers", None) or ():
                if hasattr(prov, "cycle_token_budget") or hasattr(prov, "ledger"):
                    prov.cycle_token_budget = cycle_token_budget
                    prov.cycle_tokens_used = 0
        if experiment or restricted:
            route = standing.evidence_coding_route(_read_json(state / "queue.json"))
            if route:
                client.research_coding_model = route
        if policy:
            client.request_guard = lambda: standing.refresh_guard(
                state, policy, task["task_id"], os.environ["GITHUB_RUN_ID"])
        pipeline = ExternalCodingPipeline(client)
        args._diagnostic_client = client
        args._diagnostic_pipeline = pipeline

        def _flush_on_sigterm(_signum, _frame):
            failure_out = getattr(args, "failure_output", None)
            if failure_out:
                try:
                    fp = Path(failure_out)
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    reqs = list(getattr(client, "request_diagnostics", []))
                    _write_json(fp, {
                        "status": "FAILED",
                        "code": "CYCLE_TIMEOUT_CANCELLED",
                        "base_sha": getattr(args, "_proposal_base_sha", None),
                        "stage": getattr(client, "current_stage", "worker"),
                        "error_category": "TIMEOUT",
                        "requests": reqs,
                        "request_count": len(reqs),
                        "input_tokens": sum(int(x.get("input_tokens", 0) or 0) for x in reqs),
                        "output_tokens": sum(int(x.get("output_tokens", 0) or 0) for x in reqs),
                        "model_usage": summarize_model_usage(reqs),
                        "primary_provider": getattr(client, "active_provider", None) or getattr(client, "provider_name", None),
                        "fallback_events": list(getattr(client, "fallback_events", [])),
                        "quota_snapshot": client.quota_snapshot() if hasattr(client, "quota_snapshot") else None,
                    })
                except Exception:
                    pass
            try:
                qsrc = state / "inferaft-quota.json"
                if qsrc.is_file():
                    output_dir.mkdir(parents=True, exist_ok=True)
                    (output_dir / "inferaft-quota.json").write_text(qsrc.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass
            raise SystemExit(143)

        prev_sigterm = None
        if hasattr(signal, "SIGTERM"):
            try:
                prev_sigterm = signal.signal(signal.SIGTERM, _flush_on_sigterm)
            except (ValueError, OSError):
                prev_sigterm = None

        # Preserve exact public source text across batches. Native model window
        # admission may fail closed; lossy summaries must not replace source used
        # to generate and independently review a patch.
        context = "\n\n".join(batches)
        weakness_findings = task.get("weakness_findings") or []
        task_prompt = str(task["task"])
        if weakness_findings:
            task_prompt += "\nDiscovered AST weakness findings (prioritize real defects):\n" + json.dumps(
                weakness_findings[:10], sort_keys=True
            )
        args._proposal_policy = policy
        resume_stage = load_validated_stage_checkpoint(state, task, base_sha=base_sha, policy=policy)
        def _maybe_generate_acceptance_test(_analysis_text: str) -> None:
            nonlocal acceptance_test_source, acceptance_test_sha256
            if (
                resume_stage is not None
                or task.get("generate_independent_acceptance_test") is not True
                or os.environ.get("VINCENT_ENABLE_BLIND_ACCEPTANCE_TEST", "1") == "0"
                or not hasattr(client, "complete_role")
                or (cycle_token_budget is not None and cycle_token_budget < 48_000)
            ):
                return
            # Skip optional test generation if the primary provider already hit HTTP 429.
            if any(
                int(r.get("http_status") or 0) == 429 or int(r.get("status_code") or 0) == 429
                for r in (getattr(client, "request_diagnostics", None) or ())
                if isinstance(r, dict)
            ):
                return
            # Generate acceptance test BEFORE generating any patch so the test is
            # strictly blind to the candidate implementation. Use primary provider
            # directly so an optional test timeout never burns a fallback call.
            # Reserve >=80% of cycle_token_budget for analysis/generation/review.
            acc_client = client
            providers = getattr(client, "providers", None)
            if isinstance(providers, list) and providers and hasattr(providers[0], "complete_role"):
                acc_client = providers[0]
            prior_acc_budget = getattr(acc_client, "cycle_token_budget", None)
            try:
                from .automerge import validate_acceptance_test_source
                acc_prompt = (
                    "Keep reasoning very brief. Output ONLY a concise (<30 lines) standalone Python pytest file "
                    "(no markdown fences, no prose) testing a REAL edge-case bug or correctness defect in the "
                    "target module below. Import from the target module, define 1-2 test_* functions, use only "
                    "stdlib/numpy/torch/pytest/target module (NO network, subprocess, open(), file writes, eval, exec). "
                    "The test MUST fail on the current unmodified code if a real defect exists, and pass once fixed.\n"
                    f"Target editable paths: {editable}\n"
                    f"Weakness hints: {json.dumps(weakness_findings[:5], sort_keys=True)}\n"
                    f"Unmodified source context:\n{context[:24000]}"
                )
                acc_client.current_stage = "acceptance_test"
                client.current_stage = "acceptance_test"
                if cycle_token_budget is not None:
                    used_before = int(getattr(client, "cycle_tokens_used", 0) or 0)
                    acc_cap = min(16_384, max(4_096, int(cycle_token_budget * 0.20)))
                    acc_client.cycle_token_budget = min(cycle_token_budget, used_before + acc_cap)
                if policy and hasattr(acc_client, "request_guard"):
                    acc_client.request_guard = client.request_guard
                acc_resp = acc_client.complete_role(
                    "verification",
                    [{"role": "system", "content": "Output only valid, safe Python pytest code. No prose or fences."},
                     {"role": "user", "content": acc_prompt}],
                    deadline=min(time.monotonic() + 75.0, max(time.monotonic() + 15.0, cycle_deadline - 240.0)),
                    stream=False,
                    max_output_tokens=2048,
                    allow_continuations=False,
                )
                raw_acc = str(acc_resp.text or "").strip()
                raw_acc = re.sub(r"^```(?:python)?\s*", "", raw_acc)
                raw_acc = re.sub(r"\s*```$", "", raw_acc).strip()
                if raw_acc:
                    acceptance_test_source = raw_acc + "\n"
                    acceptance_test_sha256 = validate_acceptance_test_source(acceptance_test_source, editable)
            except Exception:
                # Non-fatal: missing/invalid independent test simply prevents auto-merge.
                acceptance_test_source = ""
                acceptance_test_sha256 = None
            finally:
                if cycle_token_budget is not None:
                    acc_client.cycle_token_budget = prior_acc_budget
                    client.cycle_token_budget = cycle_token_budget
                if acc_client is not client and hasattr(client, "_sync_from"):
                    try:
                        client._sync_from(acc_client)
                    except Exception:
                        pass
        try:
            candidate = pipeline.propose(
                task_id=str(task["task_id"]), task=task_prompt, context=context,
                base_sha=base_sha, editable_paths=editable, fingerprint=fingerprint,
                prior_patch=prior_patch, test_feedback=feedback,
                cycle_seconds=max(30.0, cycle_deadline-time.monotonic()),
                static_validate=lambda patch, allowed: _static_candidate(
                    repo, patch, allowed, restricted, experiment["scopes"] if experiment else None),
                regenerate_malformed=task.get("owner_authorization", {}).get("allow_cpu_self_correction") is True,
                function_replacement=({"path": editable[0], "function": restricted,
                                       "source": (repo / editable[0]).read_text(encoding="utf-8")}
                                      if restricted else None),
                structured_replacement=({"scopes": experiment["scopes"],
                                         "sources": {p: (repo / p).read_text(encoding="utf-8") for p in editable}}
                                        if experiment else None),
                resume_stage=resume_stage,
                after_analysis=_maybe_generate_acceptance_test,
            )
        finally:
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except (ValueError, OSError):
                    pass
    previous_sha = str(task.get("last_patch_sha256", ""))
    prior_failures = set(task.get("failed_patch_sha256s", []))
    if candidate.patch_sha256 in prior_failures or (previous_sha and previous_sha == candidate.patch_sha256):
        raise CodingEngineError("Identical patch to the last failed attempt; duplicate retry held")
    (output_dir / "candidate.patch").write_text(candidate.patch, encoding="utf-8")
    if acceptance_test_source and acceptance_test_sha256:
        (output_dir / "acceptance_test.py").write_text(acceptance_test_source, encoding="utf-8")
    quota_snap = client.quota_snapshot() if hasattr(client, "quota_snapshot") else None
    quota_file = state / "inferaft-quota.json"
    if quota_file.is_file():
        (output_dir / "inferaft-quota.json").write_text(quota_file.read_text(encoding="utf-8"), encoding="utf-8")
    metadata = candidate.metadata()
    metadata.update({
        "editable_paths": editable,
        "target_branch": target_branch,
        "test_command": test_command,
        "benchmark_command": task.get("benchmark_command"),
        "context_hashes": context_hashes,
        "context_batches": len(batches),
        "primary_provider": getattr(client, "active_provider", None) or getattr(client, "provider_name", "databricks"),
        "fallback_events": list(getattr(client, "fallback_events", [])),
        "quota_snapshot": quota_snap,
        "acceptance_test_sha256": acceptance_test_sha256,
        "acceptance_test_blind": bool(acceptance_test_sha256),
        "execution_diagnostics": {
            "requests": list(client.request_diagnostics),
            "request_count": len(client.request_diagnostics),
            "input_tokens": sum(x["input_tokens"] for x in client.request_diagnostics),
            "output_tokens": sum(x["output_tokens"] for x in client.request_diagnostics),
            "generation_completed": pipeline.stage_status["generation"],
            "review_completed": pipeline.stage_status["review"],
            "correction_completed": pipeline.stage_status["correction"],
            "patch_regeneration_attempts": getattr(pipeline, "patch_regeneration_attempts", 0),
            "patch_regeneration_rules": getattr(pipeline, "patch_regeneration_rules", []),
            "fallback_events": list(getattr(client, "fallback_events", [])),
        },
        "test_timeout_seconds": min(600, max(60, int(task.get("test_timeout_seconds", 360)))),
        "test_ram_mb": min(8192, max(512, int(task.get("test_ram_mb", 4096)))),
    })
    _write_json(output_dir / "candidate.json", metadata)
    _emit_output(candidate_ready=True, base_sha=base_sha, task_id=task["task_id"])
    print(json.dumps({"status": candidate.status, "task_id": task["task_id"],
                      "patch_sha256": candidate.patch_sha256, "changed_paths": candidate.changed_paths,
                      "provider": metadata["primary_provider"],
                      "acceptance_test_blind": bool(acceptance_test_sha256),
                      "models": candidate.models, "usage": candidate.usage}, sort_keys=True))
    return 0

def _candidate_digest(candidate_dir: Path) -> str:
    return hashlib.sha256((candidate_dir / "candidate.json").read_bytes() + b"\0" +
                          (candidate_dir / "candidate.patch").read_bytes()).hexdigest()


def _verify_candidate_exchange(candidate_dir: Path) -> None:
    expected = os.environ.get("EXPECTED_CANDIDATE_DIGEST")
    if expected is not None and _candidate_digest(candidate_dir) != expected:
        raise CodingEngineError("Candidate artifact differs from proposal job digest")


def _verify_test_exchange(path: Path) -> None:
    expected = os.environ.get("EXPECTED_TEST_DIGEST")
    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise CodingEngineError("Test receipt differs from CPU job digest")


def command_test(args) -> int:
    repo = Path(args.repo).resolve()
    candidate_dir = Path(args.candidate_dir)
    _verify_candidate_exchange(candidate_dir)
    candidate = _read_json(candidate_dir / "candidate.json")
    patch = (candidate_dir / "candidate.patch").read_text(encoding="utf-8")
    if candidate.get("status") != "AWAITING_ISOLATED_TEST" or candidate.get("review_verdict") != "PASS":
        raise CodingEngineError("Candidate lacks completed independent review")
    if hashlib.sha256(patch.encode("utf-8")).hexdigest() != candidate.get("patch_sha256"):
        raise CodingEngineError("Candidate patch checksum mismatch")
    state_task = _find_task(Path(args.state_dir), candidate.get("task_id"))
    if not state_task:
        raise CodingEngineError("Candidate task no longer exists in queue")
    try:
        expected_target_branch = _validate_target_branch(state_task.get("target_branch", "main"))
        if candidate.get("target_branch", "main") != expected_target_branch:
            raise CodingEngineError("Candidate target branch differs from the queued task")
        if candidate.get("test_command") != state_task.get("test_command"):
            raise CodingEngineError("Task test command changed after proposal")
        if candidate.get("benchmark_command") != state_task.get("benchmark_command"):
            raise CodingEngineError("Task benchmark command changed after proposal")
        if candidate.get("editable_paths") != state_task.get("editable_paths"):
            raise CodingEngineError("Task editable-path allowlist changed after proposal")
        _, current_context_hashes = _load_task_context(repo, state_task)
        if current_context_hashes != candidate.get("context_hashes"):
            raise CodingEngineError("Repository context changed after proposal")
        expected_fingerprint = make_fingerprint(
            str(state_task["task"]), candidate["base_sha"], candidate["editable_paths"],
            current_context_hashes, state_task["test_command"],
        )
        if expected_fingerprint != candidate.get("fingerprint"):
            raise CodingEngineError("Task fingerprint no longer matches the candidate")
        experiment = state_task.get("experiment_spec")
        if experiment:
            from .discovery import verify_sources
            if verify_sources(repo, experiment) != candidate["editable_paths"]:
                raise CodingEngineError("Independent experiment changed")
        if standing.restricted_function(state_task) or experiment:
            _static_candidate(repo, patch, candidate["editable_paths"], standing.restricted_function(state_task),
                              experiment["scopes"] if experiment else None)
        result = run_isolated_tests(
            repo, patch,
            editable_paths=candidate["editable_paths"],
            base_sha=candidate["base_sha"],
            test_command=state_task["test_command"],
            benchmark_command=state_task.get("benchmark_command"),
            timeout_seconds=min(600, max(60, int(candidate.get("test_timeout_seconds", 360)))),
            max_ram_mb=min(8192, max(512, int(candidate.get("test_ram_mb", 4096)))),
            research_experiment=bool(experiment),
        )
        if sorted(result.get("changed_paths", [])) != sorted(candidate.get("changed_paths", [])):
            raise CodingEngineError("Test runner changed-path receipt differs from proposal")
        # Run blind independent acceptance test (when present) against unmodified
        # baseline and patched candidate in disposable OS-isolated clones.
        acc_path = candidate_dir / "acceptance_test.py"
        if acc_path.is_file() and candidate.get("acceptance_test_blind") is True:
            from .automerge import validate_acceptance_test_source
            from .sandbox import _run_command
            acc_src = acc_path.read_text(encoding="utf-8")
            acc_sha = validate_acceptance_test_source(acc_src, candidate["editable_paths"])
            if acc_sha != candidate.get("acceptance_test_sha256"):
                raise CodingEngineError("Independent acceptance test checksum mismatch")
            acc_timeout = min(120, max(30, int(candidate.get("test_timeout_seconds", 120)) // 3))
            acc_ram = min(8192, max(512, int(candidate.get("test_ram_mb", 4096))))
            def _run_acc(apply_patch: bool) -> dict:
                with tempfile.TemporaryDirectory(prefix="vincent-acc-") as tmp:
                    os.chmod(tmp, 0o755)
                    clone = Path(tmp) / "checkout"
                    proc = subprocess.run(["git", "clone", "--shared", "--no-checkout", str(repo), str(clone)],
                                          capture_output=True, text=True, check=False)
                    if proc.returncode:
                        raise CodingEngineError("Acceptance test checkout failed")
                    _git(clone, "checkout", "--detach", candidate["base_sha"])
                    if apply_patch:
                        ap = subprocess.run(["git", "apply", "-"], cwd=clone, input=patch,
                                            text=True, capture_output=True, check=False)
                        if ap.returncode:
                            raise CodingEngineError("Acceptance test candidate patch apply failed")
                    test_target = clone / "tests" / "_vincent_independent_acceptance.py"
                    test_target.parent.mkdir(parents=True, exist_ok=True)
                    test_target.write_text(acc_src, encoding="utf-8")
                    os.chmod(clone, 0o755)
                    os.chmod(test_target.parent, 0o755)
                    os.chmod(test_target, 0o644)
                    return _run_command(
                        [sys.executable, "-m", "pytest", "-q", "tests/_vincent_independent_acceptance.py"],
                        clone, timeout_seconds=acc_timeout, max_ram_mb=acc_ram,
                    )
            base_acc = _run_acc(False)
            cand_acc = _run_acc(True)
            acc_receipt = {
                "acceptance_test_sha256": acc_sha,
                "blind_to_candidate": True,
                "baseline_passed": bool(base_acc.get("passed")),
                "baseline_returncode": base_acc.get("returncode"),
                "baseline_wall_seconds": base_acc.get("wall_seconds"),
                "candidate_passed": bool(cand_acc.get("passed")),
                "candidate_returncode": cand_acc.get("returncode"),
                "candidate_wall_seconds": cand_acc.get("wall_seconds"),
                "os_isolation": cand_acc.get("os_isolation"),
            }
            result["acceptance_test_receipt"] = acc_receipt
            # If the existing regression suite stayed green and the blind
            # acceptance test proves baseline FAIL -> candidate PASS, accept.
            if (
                not result.get("passed")
                and (result.get("test") or {}).get("passed") is True
                and (result.get("benchmark") is None or (result.get("benchmark") or {}).get("passed") is True)
                and acc_receipt["baseline_passed"] is False
                and isinstance(acc_receipt["baseline_returncode"], int)
                and acc_receipt["baseline_returncode"] not in (0, -1, -9)
                and acc_receipt["candidate_passed"] is True
                and acc_receipt["candidate_returncode"] == 0
                and acc_receipt["os_isolation"] == base_acc.get("os_isolation")
            ):
                result["passed"] = True
    except Exception as exc:
        result = {
            "passed": False,
            "test": {"returncode": -1, "timed_out": False, "stdout_tail": "",
                     "stderr_tail": type(exc).__name__,
                     "failure_code": getattr(exc, "code", "VALIDATION_ERROR")},
            "benchmark": None,
            "base_sha": candidate.get("base_sha"),
            "changed_paths": candidate.get("changed_paths", []),
        }
    result.update({
        "task_id": candidate["task_id"],
        "target_branch": candidate.get("target_branch", "main"),
        "fingerprint": candidate["fingerprint"],
        "patch_sha256": candidate["patch_sha256"],
    })
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "test-result.json", result)
    _emit_output(test_passed=bool(result["passed"]),
                 test_result_sha256=hashlib.sha256((output_dir / "test-result.json").read_bytes()).hexdigest())
    print(json.dumps(result, sort_keys=True))
    return 0

def command_commit(args) -> int:
    repo = Path(args.repo).resolve()
    candidate_dir = Path(args.candidate_dir)
    _verify_candidate_exchange(candidate_dir)
    candidate = _read_json(candidate_dir / "candidate.json")
    _verify_test_exchange(Path(args.test_result))
    result = _read_json(Path(args.test_result))
    patch = (candidate_dir / "candidate.patch").read_text(encoding="utf-8")
    if (result.get("passed") is not True
            or candidate.get("status") != "AWAITING_ISOLATED_TEST"
            or candidate.get("review_verdict") != "PASS"
            or result.get("target_branch", "main") != candidate.get("target_branch", "main")
            or result.get("patch_sha256") != candidate.get("patch_sha256")
            or result.get("task_id") != candidate.get("task_id")
            or result.get("fingerprint") != candidate.get("fingerprint")
            or result.get("base_sha") != candidate.get("base_sha")
            or sorted(result.get("changed_paths", [])) != sorted(candidate.get("changed_paths", []))):
        raise CodingEngineError("Only the independently tested exact candidate/base/task may be published")
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("VINCENT_REQUIRE_OS_SANDBOX") == "true":
        if result.get("test", {}).get("os_isolation") != "docker-network-none-read-only":
            raise CodingEngineError("Independent OS isolation receipt missing")
    if hashlib.sha256(patch.encode("utf-8")).hexdigest() != candidate.get("patch_sha256"):
        raise CodingEngineError("Candidate patch checksum mismatch")
    if _git(repo, "rev-parse", "HEAD") != candidate["base_sha"]:
        raise CodingEngineError("Publish checkout does not match the tested base SHA")
    if _git(repo, "status", "--porcelain"):
        raise CodingEngineError("Publish checkout must start clean")
    branch_slug = re.sub(r"[^a-z0-9]+", "-", candidate["task_id"].lower()).strip("-")[:32] or "task"
    branch = f"research/databricks-candidate-{branch_slug}-{candidate['fingerprint'][:10]}"
    remote = subprocess.run(["git", "ls-remote", "--heads", "origin", branch],
                            cwd=repo, text=True, capture_output=True, check=False)
    if remote.returncode:
        raise CodingEngineError("Cannot verify candidate branch uniqueness")
    if remote.stdout.strip():
        raise CodingEngineError("Candidate branch already exists; refusing duplicate publish")
    _git(repo, "switch", "-c", branch)
    from .pipeline import validate_patch
    validated_paths = validate_patch(patch, candidate["editable_paths"])
    if sorted(validated_paths) != sorted(candidate["changed_paths"]):
        raise CodingEngineError("Writer-side patch path set differs from tested candidate")
    preflight = subprocess.run(["git", "apply", "--check", "-"], cwd=repo, input=patch, text=True, capture_output=True)
    if preflight.returncode:
        raise CodingEngineError("Candidate patch failed writer-side apply check")
    apply = subprocess.run(["git", "apply", "-"], cwd=repo, input=patch, text=True, capture_output=True)
    if apply.returncode:
        raise CodingEngineError("Candidate patch failed writer-side apply")
    _git(repo, "diff", "--check")
    expected = set(candidate["changed_paths"])
    tracked = set(_git(repo, "diff", "--name-only").splitlines())
    untracked = set(_git(repo, "ls-files", "--others", "--exclude-standard").splitlines())
    unexpected_tracked = tracked - expected
    changed = sorted(tracked | (untracked & expected))
    if unexpected_tracked or set(changed) != expected:
        raise CodingEngineError("Writer-side changed path set differs from tested patch")
    _git(repo, "add", "--", *changed)
    staged = set(_git(repo, "diff", "--cached", "--name-only").splitlines())
    if staged != expected:
        raise CodingEngineError("Writer-side staging included missing or unexpected files")
    _git(repo, "-c", "user.name=Vincent External Coding Engine",
         "-c", "user.email=vincent-ai@users.noreply.github.com",
         "commit", "-m", f"Research candidate: {branch_slug}")
    commit_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "push", "-u", "origin", branch)
    published = {"branch": branch, "commit_sha": commit_sha, "base_sha": candidate["base_sha"],
                 "task_id": candidate["task_id"], "fingerprint": candidate["fingerprint"],
                 "patch_sha256": candidate["patch_sha256"], "status": "TESTED_CANDIDATE_PUSHED"}
    out = Path(args.output)
    _write_json(out, published)
    _emit_output(candidate_branch=branch, candidate_commit=commit_sha)
    print(json.dumps(published, sort_keys=True))
    return 0

def command_record(args) -> int:
    state = Path(args.state_dir)
    queue_path = state / "queue.json"
    journal_path = state / "journal.json"
    queue = _read_json(queue_path, {"schema_version": 1, "tasks": []})
    journal = _read_json(journal_path, {"schema_version": 1, "entries": {}, "active": None})
    entries = journal.setdefault("entries", {})
    lease = journal.get("active") or {}
    if lease.get("run_id") != args.run_id or lease.get("task_id") != args.task_id:
        raise CodingEngineError("Receipt writer does not own the active task lease")
    task_id = _validate_task_id(args.task_id)
    task = next((x for x in queue.get("tasks", []) if x.get("task_id") == task_id), None)
    if not task:
        journal["active"] = None
        _write_json(journal_path, journal)
        return 0
    try:
        if args.candidate_dir and (Path(args.candidate_dir) / "candidate.json").is_file():
            _verify_candidate_exchange(Path(args.candidate_dir))
        if args.test_result and Path(args.test_result).is_file():
            _verify_test_exchange(Path(args.test_result))
        candidate = _read_json(Path(args.candidate_dir) / "candidate.json", {}) if args.candidate_dir else {}
        test_result = _read_json(Path(args.test_result), {}) if args.test_result else {}
        published = _read_json(Path(args.published), {}) if args.published else {}
        failure = _read_json(Path(args.failure), {}) if args.failure else {}
    except (OSError, ValueError, CodingEngineError):
        candidate, test_result, published = {}, {}, {}
        failure = {"code": "CORRUPTED_ARTIFACT", "stage": "receipt_validation"}
    now = int(time.time())
    if test_result.get("research_experiment") is not None:
        task["research_outcome"] = test_result["research_experiment"]
    attempted_base = candidate.get("base_sha") or failure.get("base_sha")
    if isinstance(attempted_base, str) and re.fullmatch(r"[a-f0-9]{40}", attempted_base):
        if task.get("logical_base_sha") and task["logical_base_sha"] != attempted_base:
            candidate, test_result, published = {}, {}, {}
            failure = {"code": "BASE_MISMATCH", "stage": "receipt_validation"}
        else:
            task["logical_base_sha"] = attempted_base
    fingerprint = candidate.get("fingerprint") or task.get("last_fingerprint") or ""
    correction_count = failure.get("patch_format_corrections", 0)
    if isinstance(correction_count, bool) or not isinstance(correction_count, int) or correction_count < 0:
        correction_count = 0
    failure_diagnostics = {
        "stage": failure.get("stage"),
        "error_category": failure.get("error_category"),
        "validation_rule": failure.get("validation_rule"),
        "patch_sha256": failure.get("patch_sha256"),
        "patch_format_corrections": correction_count,
        "model_usage": failure.get("model_usage") or summarize_model_usage(failure.get("requests", [])),
    }
    failure_diagnostics = {
        key: value for key, value in failure_diagnostics.items()
        if value is not None
    }
    if (candidate and test_result.get("passed")
            and test_result.get("patch_sha256") == candidate.get("patch_sha256")
            and published.get("status") == "TESTED_CANDIDATE_PUSHED"
            and published.get("patch_sha256") == candidate.get("patch_sha256")
            and published.get("base_sha") == candidate.get("base_sha")
            and published.get("task_id") == candidate.get("task_id")
            and published.get("fingerprint") == candidate.get("fingerprint")
            and published.get("commit_sha")):
        task["status"] = "AWAITING_HUMAN_REVIEW"
        task["owner_authorized_live_cycle_completed_at"] = now
        task["provider_retry_attempts"] = 0
        task.pop("next_attempt_at", None)
        task.pop("provider_resume_status", None)
        task.pop("provider_retry_after_seconds", None)
        entries[fingerprint] = {
            "status": "AWAITING_HUMAN_REVIEW", "task_id": task_id,
            "patch_sha256": candidate.get("patch_sha256"),
            "candidate_branch": published.get("branch"), "candidate_commit": published.get("commit_sha"),
            "base_sha": candidate.get("base_sha"), "published_at": now,
            "models": candidate.get("models", {}), "usage": candidate.get("usage", {}),
            "test_metrics": {
                "wall_seconds": test_result.get("test", {}).get("wall_seconds"),
                "os_isolation": test_result.get("test", {}).get("os_isolation"),
                "cpu_seconds": test_result.get("test", {}).get("cpu_seconds"),
                "peak_child_rss_bytes": test_result.get("test", {}).get("peak_child_rss_bytes"),
                "benchmark_baseline_throughput_per_second": (((test_result.get("benchmark") or {}).get("baseline") or {}).get("measurement") or {}).get("throughput_per_second"),
                "benchmark_candidate_throughput_per_second": (((test_result.get("benchmark") or {}).get("candidate") or {}).get("measurement") or {}).get("throughput_per_second"),
                "benchmark_throughput_change_percent": ((test_result.get("benchmark") or {}).get("comparison") or {}).get("throughput_change_percent"),
            },
        }
        pending = state / "pending" / f"{task_id}.json"
        pending.unlink(missing_ok=True)
        (state / "pending" / f"{task_id}.patch").unlink(missing_ok=True)
    elif candidate and test_result and not test_result.get("passed"):
        auth = task.get("owner_authorization", {})
        max_cycles = int(auth.get("maximum_live_cycles", 0) or 0) if isinstance(auth, dict) else 0
        live_cycles = int(task.get("owner_authorized_live_cycles_started", 0) or 0)
        one_shot_complete = max_cycles == 1 and live_cycles >= 1
        correction_count = int(task.get("cpu_corrections", 0))
        exact_cpu_receipt = (test_result.get("task_id") == task_id
                             and test_result.get("fingerprint") == candidate.get("fingerprint")
                             and test_result.get("patch_sha256") == candidate.get("patch_sha256")
                             and test_result.get("base_sha") == candidate.get("base_sha")
                             and test_result.get("test", {}).get("returncode") not in (None, 0, -1))
        patch_file = Path(args.candidate_dir) / "candidate.patch"
        patch_matches = patch_file.is_file() and hashlib.sha256(patch_file.read_bytes()).hexdigest() == candidate.get("patch_sha256")
        correction_allowed = (auth.get("allow_cpu_self_correction") is True
                              and patch_matches
                              and exact_cpu_receipt and correction_count < 2
                              and candidate.get("patch_sha256") != task.get("last_patch_sha256"))
        if correction_allowed:
            task["cpu_corrections"] = correction_count + 1
        task["status"] = "REPAIR_PENDING" if correction_allowed or not one_shot_complete else "REVIEW_HOLD"
        if one_shot_complete and not correction_allowed:
            task["last_error_code"] = test_result.get("test", {}).get("failure_code") or "OWNER_LIVE_CYCLE_COMPLETED"
            task["owner_authorized_live_cycle_completed_at"] = now
        task["last_patch_sha256"] = candidate.get("patch_sha256")
        failed_digests = task.setdefault("failed_patch_sha256s", [])
        if candidate.get("patch_sha256") not in failed_digests:
            failed_digests.append(candidate.get("patch_sha256"))
        task["last_fingerprint"] = fingerprint
        task["failure_feedback"] = (
            "Test runner result:\n" + str(test_result.get("test", {})) +
            "\nBenchmark result:\n" + str(test_result.get("benchmark", {})) + "\nResearch experiment:\n" + str(test_result.get("research_experiment", {}))
        )[:12000]
        pending_dir = state / "pending"
        pending_dir.mkdir(parents=True, exist_ok=True)
        patch = patch_file.read_text(encoding="utf-8") if patch_file.is_file() else ""
        (pending_dir / f"{task_id}.patch").write_text(patch, encoding="utf-8")
        _write_json(pending_dir / f"{task_id}.json", {
            "test_feedback": task["failure_feedback"], "last_patch_sha256": candidate.get("patch_sha256"),
            "updated_at": now,
        })
        entries[fingerprint] = {"status": task["status"], "task_id": task_id,
                                "patch_sha256": candidate.get("patch_sha256"), "updated_at": now}
    elif failure:
        code = str(failure.get("code", "ENGINE_FAILURE"))
        prior_retries = int(task.get("provider_retry_attempts", 0) or 0)
        is_transient_429 = (
            code == "CYCLE_BUDGET_REACHED"
            or (code == "QUOTA_OR_RATE_LIMIT" and failure.get("retry_eligible") is True)
        )
        retry_eligible = (
            code == "TEMPORARY_UNAVAILABLE" or is_transient_429
        ) and prior_retries < 3
        if retry_eligible:
            resume = task.get("provider_resume_status", task.get("status", "QUEUED"))
            if resume not in ("QUEUED", "REPAIR_PENDING"):
                resume = "QUEUED"
            attempts, retry_at = _provider_retry_deadline(task, failure, now)
            task["status"] = "PROVIDER_COOLDOWN"
            task["provider_resume_status"] = resume
            task["next_attempt_at"] = retry_at
            task["provider_retry_after_seconds"] = failure.get("retry_after_seconds")
            task["last_error_code"] = code
            task["last_failure_diagnostics"] = failure_diagnostics
            entries[fingerprint or task_id] = {
                "status": "PROVIDER_COOLDOWN", "task_id": task_id,
                "error_code": code, "retry_at_epoch": retry_at,
                "retry_attempt": attempts, "failure_diagnostics": failure_diagnostics,
                "updated_at": now,
            }
        else:
            task["status"] = "PROVIDER_HOLD" if code in (
                "QUOTA_OR_RATE_LIMIT", "AUTH_OR_PERMISSION", "MODEL_NOT_FOUND",
                "TRANSPORT_ERROR", "HTTP_PROVIDER_ERROR"
            ) else "REVIEW_HOLD"
            task["last_error_code"] = code
            task["last_failure_diagnostics"] = failure_diagnostics
            entries[fingerprint or task_id] = {"status": task["status"], "task_id": task_id,
                                               "error_code": code, "failure_diagnostics": failure_diagnostics,
                                               "updated_at": now}
    else:
        task["status"] = "HOLD_INCOMPLETE_RECEIPT"
        entries[fingerprint or task_id] = {"status": task["status"], "task_id": task_id, "updated_at": now}
    diagnostics = candidate.get("execution_diagnostics") or failure
    cumulative = task.setdefault("logical_cycle_usage", {"request_count": 0, "input_tokens": 0, "output_tokens": 0})
    for field in ("request_count", "input_tokens", "output_tokens"):
        count = diagnostics.get(field, 0)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            cumulative[field] = int(cumulative.get(field, 0)) + count
    if task["status"] not in ("PROVIDER_COOLDOWN", "REPAIR_PENDING"):
        task["owner_authorized_live_cycle_completed_at"] = now
    if task["status"] == "PROVIDER_COOLDOWN" and getattr(args, "candidate_dir", None):
        cdir = Path(args.candidate_dir)
        sc_meta = cdir / "stage_checkpoint.json"
        sc_patch = cdir / "stage_checkpoint.patch"
        if sc_meta.is_file():
            try:
                meta_obj = json.loads(sc_meta.read_text(encoding="utf-8"))
                dst_meta, dst_patch = _stage_checkpoint_paths(state, task_id)
                if (
                    isinstance(meta_obj, dict)
                    and meta_obj.get("task_id") == task_id
                    and meta_obj.get("stage") == "review"
                    and meta_obj.get("static_validation_passed") is True
                    and sc_patch.is_file()
                ):
                    patch_text = sc_patch.read_text(encoding="utf-8")
                    if hashlib.sha256(patch_text.encode("utf-8")).hexdigest() == meta_obj.get("patch_sha256"):
                        dst_meta.parent.mkdir(parents=True, exist_ok=True)
                        dst_patch.write_text(patch_text, encoding="utf-8")
                        _write_json(dst_meta, meta_obj)
                        task["resumable_stage"] = "review"
                        task["resumable_patch_sha256"] = meta_obj.get("patch_sha256")
                elif (
                    isinstance(meta_obj, dict)
                    and meta_obj.get("task_id") == task_id
                    and meta_obj.get("stage") == "generation"
                    and isinstance(meta_obj.get("analysis"), str)
                    and meta_obj["analysis"].strip()
                ):
                    dst_meta.parent.mkdir(parents=True, exist_ok=True)
                    _write_json(dst_meta, meta_obj)
                    task["resumable_stage"] = "generation"
                    task.pop("resumable_patch_sha256", None)
            except (OSError, UnicodeError, ValueError):
                pass
    elif task["status"] in ("AWAITING_HUMAN_REVIEW", "AUTO_MERGED", "REVIEW_HOLD", "PROVIDER_HOLD"):
        _clear_stage_checkpoint(state, task_id)
        task.pop("resumable_stage", None)
        task.pop("resumable_patch_sha256", None)
    journal["active"] = None
    _write_json(queue_path, queue)
    _write_json(journal_path, journal)
    receipt_dir = state / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    exec_diag = candidate.get("execution_diagnostics") or {
        "requests": failure.get("requests", []),
        "request_count": failure.get("request_count", 0),
        "input_tokens": failure.get("input_tokens", 0),
        "output_tokens": failure.get("output_tokens", 0),
        "model_usage": failure_diagnostics.get("model_usage", {}),
        "generation_completed": failure.get("generation_completed", False),
        "review_completed": failure.get("review_completed", False),
        "correction_completed": failure.get("correction_completed", False),
        "patch_regeneration_attempts": failure.get("patch_regeneration_attempts", 0),
        "patch_regeneration_rules": failure.get("patch_regeneration_rules", []),
        "fallback_events": failure.get("fallback_events", []),
    }
    if candidate.get("quota_snapshot") or failure.get("quota_snapshot"):
        exec_diag["quota_snapshot"] = candidate.get("quota_snapshot") or failure.get("quota_snapshot")
    # Conservatively merge exported daily quota snapshot into durable state dir.
    # Fail closed if the exported snapshot or local ledger is corrupted.
    quota_merge_error = None
    quota_merged = False
    if args.candidate_dir:
        exported_quota = Path(args.candidate_dir) / "inferaft-quota.json"
        if exported_quota.is_file():
            try:
                from .quota import DailyTokenLedger
                snap = json.loads(exported_quota.read_text(encoding="utf-8"))
                DailyTokenLedger(state).merge_snapshot(snap)
                quota_merged = True
            except (OSError, ValueError, TypeError, CodingEngineError):
                quota_merge_error = "QUOTA_STATE_UNAVAILABLE"
                task["status"] = "PROVIDER_HOLD"
                task["last_error_code"] = quota_merge_error
                entries[fingerprint or task_id] = {
                    "status": "PROVIDER_HOLD",
                    "task_id": task_id,
                    "error_code": quota_merge_error,
                    "updated_at": now,
                }
                _write_json(queue_path, queue)
                _write_json(journal_path, journal)
    if (
        not quota_merged
        and not quota_merge_error
        and (state / "inferaft-quota.json").is_file()
        and (
            task.get("status") == "HOLD_INCOMPLETE_RECEIPT"
            or failure.get("code") in ("INTERRUPTED_LEASE", "CYCLE_TIMEOUT_CANCELLED")
        )
    ):
        try:
            from .quota import DailyTokenLedger
            DailyTokenLedger(state).record_uncertain_run(args.run_id)
        except (OSError, ValueError, TypeError, CodingEngineError):
            quota_merge_error = "QUOTA_STATE_UNAVAILABLE"
    auto_merge = _read_json(Path(args.auto_merge_result)) if getattr(args, "auto_merge_result", None) and Path(args.auto_merge_result).is_file() else {}
    if not quota_merge_error and auto_merge.get("status") == "AUTO_MERGED":
        task["status"] = "AUTO_MERGED"
        task["auto_merge_commit"] = auto_merge.get("merge_commit")
        task["auto_merge_parent_sha"] = auto_merge.get("parent_sha")
        task["auto_merge_evidence"] = auto_merge.get("improvement_evidence")
        if fingerprint in entries:
            entries[fingerprint]["status"] = "AUTO_MERGED"
            entries[fingerprint]["merge_commit"] = auto_merge.get("merge_commit")
            entries[fingerprint]["parent_sha"] = auto_merge.get("parent_sha")
            entries[fingerprint]["improvement_evidence"] = auto_merge.get("improvement_evidence")
        history = journal.setdefault("auto_merge_history", [])
        history.append({
            "task_id": task_id,
            "run_id": args.run_id,
            "merge_commit": auto_merge.get("merge_commit"),
            "parent_sha": auto_merge.get("parent_sha"),
            "candidate_commit": auto_merge.get("candidate_commit"),
            "patch_sha256": auto_merge.get("patch_sha256"),
            "changed_paths": auto_merge.get("changed_paths", []),
            "test_command": task.get("test_command"),
            "improvement_evidence": auto_merge.get("improvement_evidence"),
            "post_merge_verified": False,
            "rolled_back": False,
            "merged_at": now,
        })
        _write_json(queue_path, queue)
        _write_json(journal_path, journal)
    _write_json(receipt_dir / f"{args.run_id}.json", {
        "run_id": args.run_id, "task_id": task_id, "status": task.get("status"),
        "fingerprint": fingerprint,
        "patch_sha256": candidate.get("patch_sha256") or failure.get("patch_sha256"),
        "primary_provider": candidate.get("primary_provider") or failure.get("primary_provider"),
        "fallback_events": candidate.get("fallback_events") or failure.get("fallback_events", []),
        "quota_snapshot": candidate.get("quota_snapshot") or failure.get("quota_snapshot"),
        "quota_merge_error": quota_merge_error,
        "auto_merge": auto_merge or None,
        "models": candidate.get("models", {}) or failure.get("models", {}),
        "usage": candidate.get("usage", {}) or failure.get("usage", {}),
        "execution_diagnostics": exec_diag,
        "failure_code": quota_merge_error or failure.get("code"),
        "failure_stage": failure.get("stage"),
        "error_category": failure.get("error_category"),
        "validation_rule": failure.get("validation_rule"),
        "failure_diagnostics": failure_diagnostics,
        "test_passed": test_result.get("passed"), "candidate_branch": published.get("branch"),
        "research_experiment": test_result.get("research_experiment"),
        "acceptance_test_receipt": test_result.get("acceptance_test_receipt"),
        "test_metrics": {
            "wall_seconds": (test_result.get("test") or {}).get("wall_seconds"),
            "os_isolation": (test_result.get("test") or {}).get("os_isolation"),
            "cpu_seconds": (test_result.get("test") or {}).get("cpu_seconds"),
            "peak_child_rss_bytes": (test_result.get("test") or {}).get("peak_child_rss_bytes"),
            "benchmark_baseline_throughput_per_second": (((test_result.get("benchmark") or {}).get("baseline") or {}).get("measurement") or {}).get("throughput_per_second"),
            "benchmark_candidate_throughput_per_second": (((test_result.get("benchmark") or {}).get("candidate") or {}).get("measurement") or {}).get("throughput_per_second"),
            "benchmark_throughput_change_percent": ((test_result.get("benchmark") or {}).get("comparison") or {}).get("throughput_change_percent"),
        },
        "updated_at": now,
    })
    policy = standing.read_policy(state)
    if policy:
        (state / "DASHBOARD.md").write_text(standing.dashboard(state, queue, journal, policy))
    if quota_merge_error:
        print(json.dumps({"task_id": task_id, "status": "PROVIDER_HOLD", "code": quota_merge_error, "state_written": True}))
        return 1
    print(json.dumps({"task_id": task_id, "status": task.get("status"), "state_written": True}))
    return 0

def command_automerge(args) -> int:
    from .automerge import attempt_auto_merge
    from .quota import DailyTokenLedger
    state = Path(args.state_dir)
    repo = Path(args.repo).resolve()
    candidate_dir = Path(args.candidate_dir)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    candidate = _read_json(candidate_dir / "candidate.json") if (candidate_dir / "candidate.json").is_file() else {}
    test_result = _read_json(Path(args.test_result)) if Path(args.test_result).is_file() else {}
    published = _read_json(Path(args.published)) if Path(args.published).is_file() else {}
    patch_file = candidate_dir / "candidate.patch"
    patch_text = patch_file.read_text(encoding="utf-8") if patch_file.is_file() else None
    policy = standing.read_policy(state)
    journal = _read_json(state / "journal.json", {"entries": {}})
    blocked = list(journal.get("blocked_patches") or [])
    quota_snap = candidate.get("quota_snapshot")
    if (state / "inferaft-quota.json").is_file():
        try:
            quota_snap = DailyTokenLedger(state).snapshot()
        except CodingEngineError as exc:
            quota_snap = {"error_code": getattr(exc, "code", "QUOTA_STATE_UNAVAILABLE"), "billing_blocked": False}
    result = attempt_auto_merge(
        repo,
        candidate,
        test_result,
        published,
        policy,
        quota_snap,
        target_branch=_validate_target_branch(candidate.get("target_branch", "main")),
        patch_text=patch_text,
        blocked_patches=blocked,
        require_os_isolation=(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("VINCENT_REQUIRE_OS_SANDBOX") == "true"),
        push=not bool(getattr(args, "no_push", False)),
    )
    _write_json(out, result)
    print(json.dumps(result, sort_keys=True))
    return 0

def command_monitor(args) -> int:
    from .automerge import rollback_commit
    from .sandbox import _run_command, _validate_test_command
    state = Path(args.state_dir)
    repo = Path(args.repo).resolve()
    journal_path = state / "journal.json"
    journal = _read_json(journal_path, {"schema_version": 1, "entries": {}, "active": None})
    history = journal.get("auto_merge_history") or []
    pending = [h for h in history if isinstance(h, dict) and not h.get("post_merge_verified") and not h.get("rolled_back")]
    if not pending:
        print(json.dumps({"status": "NO_PENDING_VERIFICATION", "checked": 0}))
        return 0
    item = pending[-1]
    merge_commit = str(item.get("merge_commit") or "")
    test_cmd = item.get("test_command")
    if not isinstance(test_cmd, list) or not test_cmd:
        item["post_merge_verified"] = True
        _write_json(journal_path, journal)
        print(json.dumps({"status": "SKIPPED_NO_TEST_CMD", "merge_commit": merge_commit}))
        return 0
    run_res = _run_command(_validate_test_command(test_cmd, repo), repo, timeout_seconds=180, max_ram_mb=4096)
    if run_res.get("passed") is True:
        item["post_merge_verified"] = True
        item["verified_at"] = int(time.time())
        _write_json(journal_path, journal)
        print(json.dumps({"status": "POST_MERGE_VERIFIED", "merge_commit": merge_commit}))
        return 0
    rb = rollback_commit(
        repo,
        merge_commit,
        reason=f"Post-merge regression test failed (rc={run_res.get('returncode')})",
        push=not bool(getattr(args, "no_push", False)),
    )
    if rb.get("status") == "AUTO_ROLLED_BACK":
        item["rolled_back"] = True
        item["revert_commit"] = rb.get("revert_commit")
        item["rollback_reason"] = rb.get("reason")
        blocked = journal.setdefault("blocked_patches", [])
        if item.get("patch_sha256") and item["patch_sha256"] not in blocked:
            blocked.append(item["patch_sha256"])
        queue_path = state / "queue.json"
        queue = _read_json(queue_path, {"schema_version": 1, "tasks": []})
        for t in queue.get("tasks", []):
            if t.get("task_id") == item.get("task_id"):
                t["status"] = "AUTO_ROLLED_BACK"
                t["revert_commit"] = rb.get("revert_commit")
                t["last_error_code"] = "POST_MERGE_REGRESSION"
        _write_json(queue_path, queue)
        _write_json(journal_path, journal)
    print(json.dumps(rb, sort_keys=True))
    return 0

def command_quota_status(args) -> int:
    from .quota import DailyTokenLedger
    snap = DailyTokenLedger(Path(args.state_dir)).snapshot()
    print(json.dumps(snap, sort_keys=True))
    return 0

def command_failure(args) -> int:
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    message=str(args.message or "external coding proposal failed")
    code=str(args.code or "ENGINE_FAILURE")
    # Do not preserve exception traces, request bodies or provider response bodies.
    _write_json(out,{"status":"FAILED","code":code,"message":message[:500]})
    _emit_output(candidate_ready=False)
    print(json.dumps({"status":"FAILED","code":code}))
    return 0

def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description="Vincent external coding lane (Inferaft primary)")
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("inspect"); p.add_argument("--state-dir",required=True); p.set_defaults(func=command_inspect)
    p=sub.add_parser("quota-status"); p.add_argument("--state-dir",required=True); p.set_defaults(func=command_quota_status)
    p=sub.add_parser("claim"); p.add_argument("--state-dir",required=True); p.add_argument("--run-id",required=True)
    p.add_argument("--lease-seconds",type=int,default=900); p.set_defaults(func=command_claim)
    p=sub.add_parser("propose"); p.add_argument("--repo",default="."); p.add_argument("--state-dir",required=True)
    p.add_argument("--task-id",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--failure-output")
    p.add_argument("--cycle-seconds",type=int,default=510); p.set_defaults(func=command_propose)
    p=sub.add_parser("test"); p.add_argument("--repo",default="."); p.add_argument("--state-dir",required=True)
    p.add_argument("--candidate-dir",required=True); p.add_argument("--output-dir",required=True); p.set_defaults(func=command_test)
    p=sub.add_parser("commit"); p.add_argument("--repo",default="."); p.add_argument("--candidate-dir",required=True)
    p.add_argument("--test-result",required=True); p.add_argument("--output",required=True); p.set_defaults(func=command_commit)
    p=sub.add_parser("automerge"); p.add_argument("--repo",default="."); p.add_argument("--state-dir",required=True)
    p.add_argument("--candidate-dir",required=True); p.add_argument("--test-result",required=True)
    p.add_argument("--published",required=True); p.add_argument("--output",required=True)
    p.add_argument("--no-push",action="store_true"); p.set_defaults(func=command_automerge)
    p=sub.add_parser("monitor"); p.add_argument("--repo",default="."); p.add_argument("--state-dir",required=True)
    p.add_argument("--no-push",action="store_true"); p.set_defaults(func=command_monitor)
    p=sub.add_parser("record"); p.add_argument("--state-dir",required=True); p.add_argument("--task-id",required=True)
    p.add_argument("--run-id",required=True); p.add_argument("--candidate-dir"); p.add_argument("--test-result")
    p.add_argument("--published"); p.add_argument("--auto-merge-result"); p.add_argument("--failure"); p.set_defaults(func=command_record)
    p=sub.add_parser("failure"); p.add_argument("--output",required=True); p.add_argument("--code",default="ENGINE_FAILURE")
    p.add_argument("--message",default=""); p.set_defaults(func=command_failure)
    args=parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        safe_code=getattr(exc,"code","ENGINE_FAILURE")
        failure_output=getattr(args,"failure_output",None)
        if failure_output:
            client = getattr(args, "_diagnostic_client", None)
            pipeline = getattr(args, "_diagnostic_pipeline", None)
            requests = list(client.request_diagnostics) if client else []
            stage = (pipeline.failure_stage if pipeline and pipeline.failure_stage else
                     (client.current_stage if client else "worker"))
            category = (pipeline.failure_category if pipeline and pipeline.failure_category else
                        classify_error(exc, stage))
            quota_snap = client.quota_snapshot() if client and hasattr(client, "quota_snapshot") else None
            state_dir = getattr(args, "state_dir", None)
            out_dir = Path(failure_output).parent
            if state_dir:
                qpath = Path(state_dir) / "inferaft-quota.json"
                if qpath.is_file():
                    try:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / "inferaft-quota.json").write_text(qpath.read_text(encoding="utf-8"), encoding="utf-8")
                    except OSError:
                        pass
            if (
                pipeline is not None
                and safe_code in ("CYCLE_BUDGET_REACHED", "QUOTA_OR_RATE_LIMIT", "CYCLE_DEADLINE", "TEMPORARY_UNAVAILABLE")
                and getattr(args, "task_id", None)
            ):
                try:
                    save_stage_checkpoint(
                        out_dir,
                        task_id=str(args.task_id),
                        base_sha=getattr(args, "_proposal_base_sha", None),
                        policy=getattr(args, "_proposal_policy", None),
                        pipeline=pipeline,
                    )
                except (OSError, ValueError, CodingEngineError):
                    pass
            _write_json(Path(failure_output), {
                "status":"FAILED", "code":safe_code, "error_type":type(exc).__name__,
                "base_sha":getattr(args, "_proposal_base_sha", None),
                "stage":stage, "error_category":category, "requests":requests,
                "request_count":len(requests),
                "input_tokens":sum(x["input_tokens"] for x in requests),
                "output_tokens":sum(x["output_tokens"] for x in requests),
                "model_usage":summarize_model_usage(requests),
                "primary_provider":(getattr(client, "active_provider", None) or getattr(client, "provider_name", None)) if client else None,
                "fallback_events":list(getattr(client, "fallback_events", [])) if client else [],
                "quota_snapshot":quota_snap,
                "validation_rule":(
                    getattr(exc, "rule_id", None)
                    or (pipeline.validation_rule if pipeline else None)
                ),
                "patch_sha256":pipeline.patch_sha256 if pipeline else None,
                "patch_format_corrections":pipeline.patch_format_corrections if pipeline else 0,
                "patch_regeneration_attempts":getattr(pipeline, "patch_regeneration_attempts", 0),
                "patch_regeneration_rules":getattr(pipeline, "patch_regeneration_rules", []),
                "models":pipeline.models if pipeline else {},
                "usage":pipeline.usage if pipeline else {},
                "retry_after_seconds":getattr(exc, "retry_after_seconds", None),
                "retry_at_epoch":getattr(exc, "retry_at_epoch", None),
                "retry_eligible":bool(getattr(exc, "retry_eligible", False)),
                "generation_completed":bool(pipeline and pipeline.stage_status["generation"]),
                "review_completed":bool(pipeline and pipeline.stage_status["review"]),
                "correction_completed":bool(pipeline and pipeline.stage_status["correction"]),
            })
        # Never print an exception message that may contain request content or credentials.
        _emit_output(candidate_ready=False)
        print(json.dumps({"status":"FAILED","code":safe_code,"error_type":type(exc).__name__}))
        return 1

if __name__=="__main__":
    raise SystemExit(main())

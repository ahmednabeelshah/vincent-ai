"""Isolated durable queue and resource/promotion gates for offline controller tests."""
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


class DurableTaskQueue:
    """JSON-backed, file-locked queue with idempotent enqueue and expiring leases."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    @contextmanager
    def _locked(self):
        with open(self.lock_path, "a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _read(self):
        if not self.path.exists():
            return {"schema": 1, "tasks": {}}
        state = json.loads(self.path.read_text("utf-8"))
        if state.get("schema") != 1 or not isinstance(state.get("tasks"), dict):
            raise ValueError("invalid queue state")
        return state

    def _write(self, state):
        raw = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fd, temp = tempfile.mkstemp(prefix=self.path.name + ".", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def enqueue(self, task_id, payload, *, priority=0, now_ms=0):
        if not isinstance(task_id, str) or not 1 <= len(task_id) <= 128:
            raise ValueError("invalid task id")
        if type(priority) is not int or type(now_ms) is not int or now_ms < 0:
            raise ValueError("invalid queue metadata")
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with self._locked():
            state = self._read()
            existing = state["tasks"].get(task_id)
            if existing:
                if existing["payload_sha256"] != digest:
                    raise ValueError("task id collision with different payload")
                return {"inserted": False, "duplicate": True}
            state["tasks"][task_id] = {
                "payload": payload, "payload_sha256": digest, "priority": priority,
                "created_ms": now_ms, "status": "pending", "attempts": 0,
                "lease_until_ms": 0, "worker_id": None, "last_error": None,
            }
            self._write(state)
            return {"inserted": True, "duplicate": False}

    def claim(self, worker_id, *, now_ms, lease_ms, caps):
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("worker id required")
        if type(now_ms) is not int or type(lease_ms) is not int or lease_ms <= 0:
            raise ValueError("invalid lease")
        with self._locked():
            state = self._read()
            for task in state["tasks"].values():
                if task["status"] == "running" and task["lease_until_ms"] <= now_ms:
                    task.update(status="pending", worker_id=None, lease_until_ms=0)
            eligible = []
            for task_id, task in state["tasks"].items():
                if task["status"] == "pending" and resource_admitted(task["payload"].get("resources", {}), caps):
                    eligible.append((task_id, task))
            if not eligible:
                self._write(state)
                return None
            task_id, task = sorted(eligible, key=lambda item: (-item[1]["priority"], item[1]["created_ms"], item[0]))[0]
            task.update(status="running", worker_id=worker_id,
                        lease_until_ms=now_ms + lease_ms, attempts=task["attempts"] + 1)
            self._write(state)
            return {"task_id": task_id, **task}

    def complete(self, task_id, worker_id, result):
        return self._finish(task_id, worker_id, "completed", result, None)

    def fail(self, task_id, worker_id, error, *, retryable=False):
        status = "pending" if retryable else "failed"
        return self._finish(task_id, worker_id, status, None, str(error)[:512])

    def _finish(self, task_id, worker_id, status, result, error):
        with self._locked():
            state = self._read()
            task = state["tasks"].get(task_id)
            if not task or task["status"] != "running" or task["worker_id"] != worker_id:
                raise ValueError("task lease owner mismatch")
            task.update(status=status, worker_id=None, lease_until_ms=0,
                        result=result, last_error=error)
            self._write(state)
            return {"task_id": task_id, "status": status}

    def recover_expired(self, *, now_ms):
        with self._locked():
            state = self._read()
            recovered = []
            for task_id, task in state["tasks"].items():
                if task["status"] == "running" and task["lease_until_ms"] <= now_ms:
                    task.update(status="pending", worker_id=None, lease_until_ms=0)
                    recovered.append(task_id)
            self._write(state)
            return recovered

    def snapshot(self):
        with self._locked():
            return self._read()


def resource_admitted(request, caps):
    """Fail closed unless CPU-only, $0 and within explicitly supplied resource caps."""
    try:
        return (
            request.get("accelerator", "cpu") == "cpu"
            and float(request.get("cost_usd", 0)) == 0.0
            and 0 < int(request.get("cpu_cores", 1)) <= int(caps["cpu_cores"])
            and 0 < int(request.get("memory_mib", 1)) <= int(caps["memory_mib"])
            and request.get("network_class", "public_synthetic") in {"public_synthetic", "none"}
        )
    except (KeyError, TypeError, ValueError):
        return False


def promotion_gate(evidence, *, target):
    """Evidence gate; never authorizes production/native promotion in this module."""
    checks = {
        "ci": evidence.get("ci") == "success",
        "parity": evidence.get("parity") == "exact",
        "independent_review": evidence.get("independent_review") == "approved",
        "provenance": evidence.get("commit_sha") is not None,
    }
    eligible = all(checks.values())
    if target in {"production", "main", "native", "controller_activation"}:
        return {"status": "blocked", "checks": checks,
                "reason": "requires separate owner authorization and actual-model feasibility"}
    return {"status": "eligible_for_isolated_review" if eligible else "blocked",
            "checks": checks, "reason": None if eligible else "evidence gate incomplete"}


def cadence_estimate(*, prompt_bytes, decode_bytes_per_token, bandwidth_bytes_per_second,
                     output_tokens, deadline_minutes):
    values = (prompt_bytes, decode_bytes_per_token, bandwidth_bytes_per_second, output_tokens, deadline_minutes)
    if any(float(x) < 0 for x in values) or bandwidth_bytes_per_second <= 0:
        raise ValueError("invalid cadence inputs")
    total_bytes = int(prompt_bytes + decode_bytes_per_token * output_tokens)
    transfer_seconds = total_bytes / bandwidth_bytes_per_second
    deadline_seconds = deadline_minutes * 60
    return {
        "status": "blocked" if transfer_seconds > deadline_seconds else "numeric_transfer_fit_only",
        "total_bytes": total_bytes,
        "transfer_seconds": transfer_seconds,
        "deadline_seconds": deadline_seconds,
        "transfer_only": True,
        "actual_full_model_feasibility_proven": False,
        "controller_activation_authorized": False,
    }

"""Bounded autonomous debugging shared by the repository, batch and workspace editors.

After a failed trusted check the model receives structured but non-leaking feedback built
only from ``Check.diagnostic``: which case (ordinal index and operator-chosen category) or how
many hidden tests failed, the failure kind, the exception *type*, and line numbers inside the
candidate's own files. Expected values, inputs, exception messages, hidden test names and
hidden test source never reach a prompt (they never leave the sandbox checks either).

``DebugTracker`` scores each round, records whether the round's change addressed the previous
failure, and stops early on a repeated candidate or on rounds without progress. Its state is
JSON so durable editors (batch, workspace) persist it in their session files.
"""
from __future__ import annotations

import hashlib
import json

from ..code_checks import Check

MAX_DEBUG_ROUNDS = 6
DEFAULT_PATIENCE = 2
_KEEP_HISTORY = 8


MAX_EXPERIENCE_CHARS = 8000
_EXPERIENCE_KEYS = {"fingerprint": str, "task": str, "failure": dict, "fix": str}


def prompt_experience(entries, budget_chars: int = MAX_EXPERIENCE_CHARS) -> list[dict]:
    """Verified-experience entries for an editor prompt, within a character budget.

    Only the fixed retrieval view (fingerprint, task, failure signature, fix) is kept; whole
    entries that do not fit the budget are dropped, never truncated. Callers pass entries from
    ``ExperienceStore.retrieve`` (sandbox-verified, screened for hidden data); the editor marks
    them as data in the prompt."""
    out, used = [], 0
    budget = max(0, min(int(budget_chars), MAX_EXPERIENCE_CHARS))
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        view = {k: entry[k] for k, kind in _EXPERIENCE_KEYS.items() if isinstance(entry.get(k), kind)}
        if "fix" not in view:
            continue
        size = len(json.dumps(view, ensure_ascii=False, sort_keys=True))
        if used + size > budget:
            continue
        out.append(view)
        used += size
    return out


def candidate_digest(candidate) -> str:
    if isinstance(candidate, dict):
        candidate = repr(sorted(candidate.items()))
    return hashlib.sha256(str(candidate).encode()).hexdigest()


def structured_feedback(check: Check, path_map: dict[str, str] | None = None) -> dict:
    """Model-facing failure summary. Only fields copied from the sanitized diagnostic."""
    diagnostic = check.diagnostic or {}
    feedback = {"status": check.status, "summary": check.detail[:160]}
    if "case_index" in diagnostic:
        feedback.update(failing_case_index=diagnostic["case_index"], total_cases=diagnostic.get("cases"),
                        failure_category=diagnostic.get("category"), failure=diagnostic.get("failure"))
    if "failed" in diagnostic:
        feedback.update(failed_tests=diagnostic["failed"], total_tests=diagnostic["total"],
                        failing_test_indices=diagnostic.get("failing_indices", []))
    if diagnostic.get("exception"):
        feedback["exception_type"] = diagnostic["exception"]
    if diagnostic.get("exceptions"):
        feedback["exception_types"] = diagnostic["exceptions"]
    frames = diagnostic.get("frames") or []
    if frames:
        mapping = path_map or {}
        feedback["candidate_lines"] = [{"file": mapping.get(name, name), "line": line} for name, line in frames]
    return feedback


def progress_score(check: Check) -> int:
    """Higher is better: cases passed before the first failure, or hidden tests passing."""
    diagnostic = check.diagnostic or {}
    if check.status == "passed":
        return 10 ** 6
    if "case_index" in diagnostic:
        return int(diagnostic["case_index"])
    if "failed" in diagnostic:
        return int(diagnostic["total"]) - int(diagnostic["failed"])
    return -1


class DebugTracker:
    """Per-run debugging state: seen candidates, best score, stale rounds, compact history."""

    def __init__(self, patience: int = DEFAULT_PATIENCE, state: dict | None = None):
        if not 1 <= patience <= MAX_DEBUG_ROUNDS:
            raise ValueError("Debug patience out of range")
        state = state or {}
        self.patience = patience
        self.seen: list[str] = list(state.get("seen", []))[-32:]
        self.best: int | None = state.get("best")
        self.last: int | None = state.get("last")
        self.stale: int = int(state.get("stale", 0))
        self.history: list[dict] = list(state.get("history", []))[-_KEEP_HISTORY:]
        self.stop_reason: str = state.get("stop_reason", "")
        if any(not isinstance(h, str) for h in self.seen) or not isinstance(self.stop_reason, str):
            raise ValueError("Invalid debug state")

    def as_dict(self) -> dict:
        return {"seen": self.seen, "best": self.best, "last": self.last, "stale": self.stale,
                "history": self.history, "stop_reason": self.stop_reason}

    def repeated(self, candidate) -> bool:
        """True (and records the stop) if this exact candidate was already checked."""
        if candidate_digest(candidate) in self.seen:
            self.stop_reason = "repeated_candidate"
            return True
        return False

    def observe(self, candidate, check: Check) -> str:
        """Record a checked round. Returns "continue", "passed", "no_progress"."""
        self.seen.append(candidate_digest(candidate))
        score = progress_score(check)
        addressed = self.last is not None and score > self.last
        regressed = self.last is not None and score < self.last
        improved = self.best is None or score > self.best
        self.stale = 0 if improved else self.stale + 1
        self.best = score if improved else self.best
        self.last = score
        self.history = (self.history + [{
            "round": len(self.seen), "status": check.status, "progress": score,
            "addressed_previous_failure": addressed, "regressed": regressed}])[-_KEEP_HISTORY:]
        if check.status == "passed":
            return "passed"
        if self.stale >= self.patience:
            self.stop_reason = "no_progress"
            return "no_progress"
        return "continue"

    def prompt_view(self, feedback: dict | None) -> dict:
        """What the model sees about debugging: last failure facts and per-round outcomes."""
        return {"last_failure": feedback, "rounds": [
            {k: h[k] for k in ("round", "status", "addressed_previous_failure", "regressed")}
            for h in self.history]}

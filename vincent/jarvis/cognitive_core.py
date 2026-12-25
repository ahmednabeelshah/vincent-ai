"""Unified, provider-neutral cognitive core for Vincent AI (JARVIS roadmap).

Builds directly on ``JarvisKernel`` with native-first routing, verified
persistent JSONL memory, self-code correction contracts, bounded multimodal
perception interfaces, scope-gated device-control interfaces, and a monotonic
emergency shutdown controller that cannot be overridden by planners or tools.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from vincent.jarvis.kernel import (
    ActionStep,
    ExecutionPolicy,
    Evaluator,
    JarvisKernel,
    Plan,
    Planner,
    RunReceipt,
    ToolRegistry,
    ToolSpec,
    VerifiedMemory,
)

PROTECTED_CODE_PREFIXES: tuple[str, ...] = (
    ".github/",
    "vincent/external_coding/",
    "vincent/security/",
    "vincent/neural_fusion/",
    "vincent/checkpoint_sync.py",
    "vincent/native_expansion.py",
    "vincent/progressive_unfreeze.py",
    "scripts/vincent_native_v9b",
    "scripts/vercel_release_guard.py",
    "scripts/vincent_autonomy.py",
    "scripts/vincent_controller.py",
    "tests/",
    "configs/",
    "data/",
    "deploy/",
    "AGENTS.md",
    "CLAUDE.md",
    "HANDOFF.md",
    "vercel.json",
    "owner-policy.json",
    "inferaft-quota.json",
    "requirements",
)

ALLOWED_MODALITIES: frozenset[str] = frozenset({"voice", "vision", "environment", "text"})
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class EmergencyShutdownController:
    """Thread-safe monotonic kill switch. Only an explicit human token reset clears it."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._reason: str | None = None
        self._triggered_at: float | None = None
        self._triggered_by: str | None = None
        self._clock = clock

    @property
    def is_triggered(self) -> bool:
        with self._lock:
            return self._active

    def trigger(self, *, reason: str, triggered_by: str = "owner") -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            reason = "manual_emergency_shutdown"
        with self._lock:
            if not self._active:
                self._active = True
                self._reason = reason.strip()[:256]
                self._triggered_by = (triggered_by or "owner").strip()[:64]
                self._triggered_at = float(self._clock())
            return {
                "shutdown_active": True,
                "reason": self._reason,
                "triggered_by": self._triggered_by,
                "triggered_at": self._triggered_at,
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "shutdown_active": self._active,
                "reason": self._reason,
                "triggered_by": self._triggered_by,
                "triggered_at": self._triggered_at,
            }

    def reset_with_owner_authorization(self, *, owner_confirmed: bool, authorization_id: str) -> bool:
        """Reset only when explicit human authorization is supplied."""
        if owner_confirmed is not True or not isinstance(authorization_id, str) or not _SAFE_ID_RE.match(authorization_id):
            raise PermissionError("owner_authorization_required_to_reset_shutdown")
        with self._lock:
            self._active = False
            self._reason = None
            self._triggered_by = None
            self._triggered_at = None
        return True


class PersistentVerifiedMemory(VerifiedMemory):
    """Append-only hash-chained JSONL store for independently verified records only."""

    def __init__(self, path: str | Path, *, max_records: int = 10000) -> None:
        if max_records < 1:
            raise ValueError("invalid_max_records")
        self.path = Path(path)
        self.max_records = max_records
        self._lock = threading.Lock()

    def _read_lines(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
        return entries

    def append_verified(self, record: Mapping[str, Any]) -> None:
        if not isinstance(record, Mapping) or record.get("verified") is not True:
            raise ValueError("unverified_memory_write_rejected")
        sanitized = dict(record)
        for forbidden in ("raw_output", "secret", "token", "password", "api_key"):
            if forbidden in sanitized:
                raise ValueError(f"forbidden_memory_field:{forbidden}")
        with self._lock:
            existing = self._read_lines()
            if len(existing) >= self.max_records:
                raise RuntimeError("verified_memory_capacity_reached")
            prev_hash = existing[-1]["entry_sha256"] if existing else "0" * 64
            body = {"record": sanitized, "prev_sha256": prev_hash, "seq": len(existing)}
            entry_sha256 = _sha256_bytes(_canonical_json(body))
            envelope = {**body, "entry_sha256": entry_sha256}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical_json(envelope).decode("utf-8") + "\n")

    def verify_integrity(self) -> tuple[bool, int, str | None]:
        """Verify full hash chain of persisted memory records."""
        with self._lock:
            try:
                entries = self._read_lines()
            except (OSError, ValueError, TypeError):
                return False, 0, "memory_corrupt_or_unreadable"
            prev_hash = "0" * 64
            for idx, entry in enumerate(entries):
                if entry.get("seq") != idx or entry.get("prev_sha256") != prev_hash:
                    return False, idx, "memory_chain_mismatch"
                expected = _sha256_bytes(
                    _canonical_json({"record": entry.get("record"), "prev_sha256": prev_hash, "seq": idx})
                )
                if entry.get("entry_sha256") != expected:
                    return False, idx, "memory_entry_digest_mismatch"
                prev_hash = expected
            return True, len(entries), None

    def query_recent(self, limit: int = 20) -> tuple[dict[str, Any], ...]:
        if limit < 1:
            return ()
        with self._lock:
            entries = self._read_lines()
            return tuple(e["record"] for e in entries[-limit:])


class SpecialistModel(Protocol):
    name: str
    is_native: bool

    def plan(self, goal: str, context: Mapping[str, Any]) -> Plan: ...


@dataclass(frozen=True)
class PerceptionEvent:
    event_id: str
    modality: str
    summary_sha256: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0


class MultimodalPerceptionGate:
    """Validates and sanitizes perception metadata without storing raw audio/video payloads."""

    def __init__(self, *, max_metadata_bytes: int = 8192) -> None:
        self.max_metadata_bytes = max_metadata_bytes

    def accept(self, event: PerceptionEvent) -> tuple[bool, str | None]:
        if not isinstance(event, PerceptionEvent):
            return False, "invalid_perception_event"
        if not _SAFE_ID_RE.match(event.event_id):
            return False, "invalid_event_id"
        if event.modality not in ALLOWED_MODALITIES:
            return False, "unsupported_modality"
        if not _HASH_RE.match(event.summary_sha256):
            return False, "invalid_summary_digest"
        if not isinstance(event.metadata, Mapping):
            return False, "invalid_metadata"
        for forbidden in ("raw_audio", "raw_image", "raw_video", "raw_bytes", "transcript_secret"):
            if forbidden in event.metadata:
                return False, f"forbidden_raw_payload:{forbidden}"
        try:
            encoded = _canonical_json(event.metadata)
        except (TypeError, ValueError):
            return False, "non_json_metadata"
        if len(encoded) > self.max_metadata_bytes:
            return False, "metadata_too_large"
        return True, None


@dataclass(frozen=True)
class DeviceCommandRequest:
    device_id: str
    capability: str
    scope: str
    approval_id: str | None
    idempotency_key: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


class DeviceControlGate:
    """Scope- and approval-gated interface for authorized device actions (no live drivers)."""

    def __init__(self, *, allowed_devices: frozenset[str], granted_scopes: frozenset[str]) -> None:
        self.allowed_devices = allowed_devices
        self.granted_scopes = granted_scopes
        self._consumed_keys: set[str] = set()
        self._lock = threading.Lock()

    def authorize(
        self,
        request: DeviceCommandRequest,
        *,
        shutdown: EmergencyShutdownController,
        approved_ids: frozenset[str],
    ) -> tuple[bool, str | None]:
        if shutdown.is_triggered:
            return False, "emergency_shutdown_active"
        if request.device_id not in self.allowed_devices:
            return False, "device_not_allowlisted"
        if request.scope not in self.granted_scopes:
            return False, "device_scope_denied"
        if not request.approval_id or request.approval_id not in approved_ids:
            return False, "device_approval_required"
        if not isinstance(request.idempotency_key, str) or not _SAFE_ID_RE.match(request.idempotency_key):
            return False, "invalid_idempotency_key"
        with self._lock:
            if request.idempotency_key in self._consumed_keys:
                return False, "duplicate_device_command"
            self._consumed_keys.add(request.idempotency_key)
        return True, None


@dataclass(frozen=True)
class SelfCodeProposal:
    proposal_id: str
    target_paths: tuple[str, ...]
    patch_sha256: str
    baseline_passed: bool
    candidate_passed: bool
    rollback_commit: str
    isolated_sandbox: bool


class SelfCodeCorrectionGate:
    """Enforces protected paths, test-receipt gates, and rollback prerequisites on self-edits."""

    def evaluate(
        self,
        proposal: SelfCodeProposal,
        *,
        shutdown: EmergencyShutdownController,
        human_approved_protected: bool = False,
    ) -> tuple[bool, str]:
        if shutdown.is_triggered:
            return False, "emergency_shutdown_active"
        if not _SAFE_ID_RE.match(proposal.proposal_id):
            return False, "invalid_proposal_id"
        if not proposal.target_paths:
            return False, "empty_target_paths"
        if not _HASH_RE.match(proposal.patch_sha256):
            return False, "invalid_patch_sha256"
        if not proposal.isolated_sandbox:
            return False, "isolated_sandbox_required"
        if not proposal.rollback_commit or len(proposal.rollback_commit) < 7:
            return False, "rollback_commit_required"
        for path in proposal.target_paths:
            norm = path.replace("\\", "/").lstrip("./")
            if ".." in norm.split("/"):
                return False, "unsafe_path_traversal"
            if any(norm == p or norm.startswith(p) for p in PROTECTED_CODE_PREFIXES):
                if not human_approved_protected:
                    return False, "protected_path_requires_human_approval"
        if not proposal.candidate_passed:
            return False, "candidate_tests_failed"
        return True, "ELIGIBLE_FOR_REVIEW_OR_STANDING_GATE"


class NativeFirstPlannerRouter(Planner):
    """Routes planning to the native Vincent core first, with optional external specialist fallback."""

    def __init__(
        self,
        native_planner: SpecialistModel,
        specialists: Sequence[SpecialistModel] = (),
        *,
        allow_external_fallback: bool = True,
    ) -> None:
        if not native_planner.is_native:
            raise ValueError("primary_planner_must_be_native")
        self.native_planner = native_planner
        self.specialists = tuple(specialists)
        self.allow_external_fallback = allow_external_fallback
        self.last_route: dict[str, Any] = {}

    def plan(self, goal: str, context: Mapping[str, Any]) -> Plan:
        try:
            plan = self.native_planner.plan(goal, context)
            self.last_route = {"provider": self.native_planner.name, "is_native": True, "fallback": False}
            return plan
        except Exception as native_exc:
            if not self.allow_external_fallback or not self.specialists:
                self.last_route = {"provider": self.native_planner.name, "is_native": True, "error": type(native_exc).__name__}
                raise
            last_err: Exception = native_exc
            for spec in self.specialists:
                try:
                    plan = spec.plan(goal, context)
                    self.last_route = {"provider": spec.name, "is_native": spec.is_native, "fallback": True}
                    return plan
                except Exception as exc:
                    last_err = exc
            raise last_err


class _ShutdownAwarePolicy(ExecutionPolicy):
    """Wraps any ExecutionPolicy so emergency shutdown always fails closed first."""

    def __init__(self, inner: ExecutionPolicy, shutdown: EmergencyShutdownController) -> None:
        self._inner = inner
        self._shutdown = shutdown

    def authorize(self, plan: Plan, step: ActionStep, spec: ToolSpec) -> tuple[bool, str | None]:
        if self._shutdown.is_triggered:
            return False, "emergency_shutdown_active"
        return self._inner.authorize(plan, step, spec)


class UnifiedCognitiveCore:
    """Integrates kernel, memory, native-first routing, perception, devices, self-edit, and kill switch."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        policy: ExecutionPolicy,
        evaluator: Evaluator,
        planner_router: NativeFirstPlannerRouter,
        memory: PersistentVerifiedMemory | None = None,
        perception_gate: MultimodalPerceptionGate | None = None,
        device_gate: DeviceControlGate | None = None,
        self_code_gate: SelfCodeCorrectionGate | None = None,
        shutdown: EmergencyShutdownController | None = None,
        max_steps: int = 12,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.shutdown = shutdown or EmergencyShutdownController(clock=clock)
        self.planner_router = planner_router
        self.memory = memory
        self.perception_gate = perception_gate or MultimodalPerceptionGate()
        self.device_gate = device_gate
        self.self_code_gate = self_code_gate or SelfCodeCorrectionGate()
        self.kernel = JarvisKernel(
            registry=registry,
            policy=_ShutdownAwarePolicy(policy, self.shutdown),
            evaluator=evaluator,
            memory=memory,
            max_steps=max_steps,
            clock=clock,
        )
        self._clock = clock

    def emergency_stop(self, *, reason: str, triggered_by: str = "owner") -> dict[str, Any]:
        return self.shutdown.trigger(reason=reason, triggered_by=triggered_by)

    def execute_goal(
        self,
        goal: str,
        context: Mapping[str, Any] | None = None,
        *,
        perception_events: Sequence[PerceptionEvent] = (),
        run_id: str | None = None,
        result_sink: Callable[[ActionStep, Any], None] | None = None,
    ) -> RunReceipt:
        rid = run_id or uuid.uuid4().hex
        if self.shutdown.is_triggered:
            return RunReceipt(rid, "shutdown", "BLOCKED", False, "emergency_shutdown_active", (), self._clock())
        for ev in perception_events:
            ok, err = self.perception_gate.accept(ev)
            if not ok:
                return RunReceipt(rid, "perception", "BLOCKED", False, err, (), self._clock())
        enriched_context = dict(context or {})
        if perception_events:
            enriched_context["perception_digests"] = [
                {"event_id": ev.event_id, "modality": ev.modality, "summary_sha256": ev.summary_sha256}
                for ev in perception_events
            ]
        return self.kernel.run_goal(goal, self.planner_router, enriched_context, run_id=rid, result_sink=result_sink)

    def evaluate_self_code(self, proposal: SelfCodeProposal, *, human_approved_protected: bool = False) -> tuple[bool, str]:
        return self.self_code_gate.evaluate(
            proposal, shutdown=self.shutdown, human_approved_protected=human_approved_protected
        )

    def authorize_device_command(
        self, request: DeviceCommandRequest, *, approved_ids: frozenset[str] = frozenset()
    ) -> tuple[bool, str | None]:
        if self.device_gate is None:
            return False, "device_control_disabled"
        return self.device_gate.authorize(request, shutdown=self.shutdown, approved_ids=approved_ids)

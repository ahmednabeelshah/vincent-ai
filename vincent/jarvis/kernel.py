"""Bounded, policy-gated execution kernel for JARVIS.

The planner is untrusted: plans cannot grant scopes or approve their own steps.
Tools are injected explicitly, execution is sequential, retries are not automatic,
and only independently verified receipts can enter long-term memory.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Protocol


class Risk(str, Enum):
    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"
    PROTECTED = "protected"


@dataclass(frozen=True)
class ActionStep:
    step_id: str
    tool: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    purpose: str = ""
    idempotency_key: str | None = None


@dataclass(frozen=True)
class Plan:
    plan_id: str
    objective: str
    steps: tuple[ActionStep, ...]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[[Mapping[str, Any]], Any]
    required_scopes: frozenset[str] = frozenset()
    risk: Risk = Risk.READ
    max_result_bytes: int = 65536


@dataclass(frozen=True)
class StepReceipt:
    step_id: str
    tool: str
    status: str
    result_sha256: str | None = None
    result_bytes: int = 0
    result_type: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class RunReceipt:
    run_id: str
    plan_id: str
    status: str
    verified: bool
    reason: str | None
    steps: tuple[StepReceipt, ...]
    created_at: float


class Planner(Protocol):
    def plan(self, goal: str, context: Mapping[str, Any]) -> Plan: ...


class Evaluator(Protocol):
    def verify(self, plan: Plan, results: tuple[Mapping[str, Any], ...]) -> bool: ...


class VerifiedMemory(Protocol):
    def append_verified(self, record: Mapping[str, Any]) -> Any: ...


class ToolRegistry:
    """Explicit registry; no model-driven dynamic tool creation."""

    def __init__(self, tools: Iterable[ToolSpec] = ()):
        entries: dict[str, ToolSpec] = {}
        for spec in tools:
            if (not isinstance(spec, ToolSpec)
                    or not isinstance(spec.name, str)
                    or not isinstance(spec.required_scopes, frozenset)
                    or any(not isinstance(scope, str) for scope in spec.required_scopes)
                    or not isinstance(spec.risk, Risk)
                    or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", spec.name)
                    or not callable(spec.handler)):
                raise ValueError("invalid_tool_spec")
            if spec.name in entries or spec.max_result_bytes < 1:
                raise ValueError("duplicate_or_invalid_tool")
            entries[spec.name] = spec
        self._entries = entries

    def get(self, name: str) -> ToolSpec | None:
        return self._entries.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


@dataclass(frozen=True)
class ExecutionPolicy:
    """Trusted grants and exact per-step approvals, never sourced from a plan."""

    granted_scopes: frozenset[str] = frozenset()
    approved_step_ids: frozenset[str] = frozenset()
    allow_writes: bool = False
    allow_external: bool = False
    allow_protected: bool = False

    def authorize(self, step: ActionStep, tool: ToolSpec) -> tuple[bool, str | None]:
        if tool.required_scopes - self.granted_scopes:
            return False, "missing_scope"
        if tool.risk is Risk.READ:
            return True, None
        if not isinstance(step.idempotency_key, str) or not step.idempotency_key or len(step.idempotency_key) > 128:
            return False, "idempotency_key_required"
        if step.step_id not in self.approved_step_ids:
            return False, "exact_step_approval_required"
        if tool.risk is Risk.WRITE and not self.allow_writes:
            return False, "write_policy_disabled"
        if tool.risk is Risk.EXTERNAL and not self.allow_external:
            return False, "external_policy_disabled"
        if tool.risk is Risk.PROTECTED and not self.allow_protected:
            return False, "protected_policy_disabled"
        return True, None


class JarvisKernel:
    """Sequential planner/executor/evaluator boundary with hard resource limits."""

    def __init__(
        self,
        registry: ToolRegistry,
        policy: ExecutionPolicy,
        evaluator: Evaluator,
        memory: VerifiedMemory | None = None,
        *,
        max_steps: int = 12,
        max_argument_bytes: int = 32768,
        max_total_result_bytes: int = 262144,
        clock: Callable[[], float] = time.time,
    ):
        if max_steps < 1 or max_argument_bytes < 1 or max_total_result_bytes < 1:
            raise ValueError("invalid_execution_limits")
        self.registry, self.policy, self.evaluator, self.memory = registry, policy, evaluator, memory
        self.max_steps = max_steps
        self.max_argument_bytes = max_argument_bytes
        self.max_total_result_bytes = max_total_result_bytes
        self.clock = clock

    def run_goal(self, goal: str, planner: Planner, context: Mapping[str, Any] | None = None,
                 *, run_id: str | None = None) -> RunReceipt:
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 8000:
            return self._receipt(run_id, "invalid-plan", "BLOCKED", False, "invalid_goal", ())
        try:
            plan = planner.plan(goal, context or {})
        except Exception as exc:
            return self._receipt(run_id, "planner", "FAILED", False, type(exc).__name__, ())
        return self.run(plan, run_id=run_id)

    def run(self, plan: Plan, *, run_id: str | None = None) -> RunReceipt:
        if not isinstance(plan, Plan) or not isinstance(plan.plan_id, str) or not plan.plan_id or len(plan.plan_id) > 128:
            return self._receipt(run_id, "invalid-plan", "BLOCKED", False, "invalid_plan", ())
        if not isinstance(plan.objective, str) or not plan.objective.strip() or len(plan.objective) > 8000:
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_objective", ())
        if not isinstance(plan.steps, tuple) or not plan.steps or len(plan.steps) > self.max_steps:
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "step_budget_exceeded_or_empty", ())
        if any(not isinstance(s, ActionStep) or not isinstance(s.step_id, str) or not s.step_id
               for s in plan.steps):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_step_id", ())
        ids = [s.step_id for s in plan.steps]
        if len(set(ids)) != len(ids):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_or_duplicate_step_id", ())
        keys = [s.idempotency_key for s in plan.steps if s.idempotency_key is not None]
        if any(not isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "duplicate_or_invalid_idempotency_key", ())

        receipts: list[StepReceipt] = []
        results: list[Mapping[str, Any]] = []
        total_result_bytes = 0
        for step in plan.steps:
            if not isinstance(step.step_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", step.step_id):
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_step_id", tuple(receipts))
            if not isinstance(step.tool, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", step.tool):
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_tool_name", tuple(receipts))
            spec = self.registry.get(step.tool)
            if spec is None:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="unknown_tool"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "unknown_tool", tuple(receipts))
            try:
                if not isinstance(step.arguments, Mapping) or any(not isinstance(k, str) for k in step.arguments):
                    raise TypeError("arguments_not_string_key_mapping")
                encoded_args = json.dumps(dict(step.arguments), sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError):
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="invalid_arguments"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_arguments", tuple(receipts))
            if len(encoded_args) > self.max_argument_bytes:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="arguments_too_large"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "arguments_too_large", tuple(receipts))
            allowed, reason = self.policy.authorize(step, spec)
            if not allowed:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code=reason))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, reason, tuple(receipts))

            try:
                result = spec.handler(json.loads(encoded_args.decode("utf-8")))
                encoded_result = json.dumps(result, sort_keys=True, separators=(",", ":"),
                                            ensure_ascii=False, allow_nan=False).encode("utf-8")
            except Exception as exc:
                code = "invalid_result" if isinstance(exc, (TypeError, ValueError)) else "tool_error"
                receipts.append(StepReceipt(step.step_id, step.tool, "FAILED", error_code=code))
                return self._receipt(run_id, plan.plan_id, "FAILED", False, code, tuple(receipts))
            limit = min(spec.max_result_bytes, self.max_total_result_bytes - total_result_bytes)
            if len(encoded_result) > limit:
                receipts.append(StepReceipt(step.step_id, step.tool, "FAILED", error_code="result_size_limit"))
                return self._receipt(run_id, plan.plan_id, "FAILED", False, "result_size_limit", tuple(receipts))
            total_result_bytes += len(encoded_result)
            digest = hashlib.sha256(encoded_result).hexdigest()
            receipts.append(StepReceipt(step.step_id, step.tool, "COMPLETED", digest, len(encoded_result),
                                        type(result).__name__))
            results.append({"step_id": step.step_id, "tool": step.tool, "result": result})

        try:
            verified = self.evaluator.verify(plan, tuple(results)) is True
        except Exception:
            verified = False
        if not verified:
            return self._receipt(run_id, plan.plan_id, "UNVERIFIED", False, "independent_verification_failed",
                                 tuple(receipts))

        reason = None
        if self.memory is not None:
            record = {
                "plan_id": plan.plan_id,
                "objective": plan.objective,
                "created_at": self.clock(),
                "verified": True,
                "steps": [{"step_id": r.step_id, "tool": r.tool, "result_sha256": r.result_sha256}
                          for r in receipts],
            }
            try:
                self.memory.append_verified(record)
            except Exception:
                reason = "verified_memory_persist_failed"
        return self._receipt(run_id, plan.plan_id, "COMPLETED", True, reason, tuple(receipts))

    def _receipt(self, run_id: str | None, plan_id: str, status: str, verified: bool,
                 reason: str | None, steps: tuple[StepReceipt, ...]) -> RunReceipt:
        return RunReceipt(run_id or uuid.uuid4().hex, plan_id, status, verified, reason, steps, self.clock())

"""Bounded, policy-gated execution kernel for JARVIS; no provider or tool defaults."""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Protocol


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

    def __init__(self, tools=()):
        entries: dict[str, ToolSpec] = {}
        for spec in tools:
            if (
                not isinstance(spec, ToolSpec)
                or not isinstance(spec.name, str)
                or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", spec.name)
                or not isinstance(spec.required_scopes, frozenset)
                or any(not isinstance(x, str) or not x for x in spec.required_scopes)
                or not isinstance(spec.risk, Risk)
                or not callable(spec.handler)
                or not isinstance(spec.max_result_bytes, int)
                or isinstance(spec.max_result_bytes, bool)
                or spec.max_result_bytes < 1
            ):
                raise ValueError("invalid_tool_spec")
            if spec.name in entries:
                raise ValueError("duplicate_tool")
            entries[spec.name] = spec
        self._entries = entries

    def get(self, name: str) -> ToolSpec | None:
        return self._entries.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


@dataclass(frozen=True)
class ExecutionPolicy:
    granted_scopes: frozenset[str] = frozenset()
    # Exact approval is bound to both plan_id and step_id; it cannot transfer to another plan.
    approved_actions: frozenset[tuple[str, str]] = frozenset()
    allow_writes: bool = False
    allow_external: bool = False
    allow_protected: bool = False

    def __post_init__(self):
        if not isinstance(self.granted_scopes, frozenset) or any(not isinstance(x, str) for x in self.granted_scopes):
            raise ValueError("invalid_granted_scopes")
        if not isinstance(self.approved_actions, frozenset) or any(
            not isinstance(x, tuple) or len(x) != 2 or any(not isinstance(y, str) or not y for y in x)
            for x in self.approved_actions
        ):
            raise ValueError("invalid_exact_approvals")

    def authorize(self, plan: Plan, step: ActionStep, tool: ToolSpec) -> tuple[bool, str | None]:
        if tool.required_scopes - self.granted_scopes:
            return False, "missing_scope"
        if tool.risk is Risk.READ:
            return True, None
        if (plan.plan_id, step.step_id) not in self.approved_actions:
            return False, "exact_plan_step_approval_required"
        if tool.risk is Risk.WRITE and not self.allow_writes:
            return False, "write_policy_disabled"
        if tool.risk is Risk.EXTERNAL and not self.allow_external:
            return False, "external_policy_disabled"
        if tool.risk is Risk.PROTECTED and not self.allow_protected:
            return False, "protected_policy_disabled"
        if not isinstance(step.idempotency_key, str) or not step.idempotency_key or len(step.idempotency_key) > 128:
            return False, "idempotency_key_required"
        return True, None


class JarvisKernel:
    """Sequential planner/executor/evaluator boundary with bounded I/O and no implicit retries."""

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
        if min(max_steps, max_argument_bytes, max_total_result_bytes) < 1:
            raise ValueError("invalid_execution_limits")
        self.registry, self.policy, self.evaluator, self.memory = registry, policy, evaluator, memory
        self.max_steps, self.max_argument_bytes = max_steps, max_argument_bytes
        self.max_total_result_bytes, self.clock = max_total_result_bytes, clock

    def run_goal(
        self,
        goal: str,
        planner: Planner,
        context: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        result_sink: Callable[[ActionStep, Any], None] | None = None,
    ) -> RunReceipt:
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 8000:
            return self._receipt(run_id, "invalid-plan", "BLOCKED", False, "invalid_goal", ())
        try:
            plan = planner.plan(goal, context or {})
        except Exception as exc:
            return self._receipt(run_id, "planner", "FAILED", False, type(exc).__name__, ())
        return self.run(plan, run_id=run_id, result_sink=result_sink)

    def run(
        self,
        plan: Plan,
        *,
        run_id: str | None = None,
        result_sink: Callable[[ActionStep, Any], None] | None = None,
    ) -> RunReceipt:
        if not isinstance(plan, Plan) or not isinstance(plan.plan_id, str) or not plan.plan_id or len(plan.plan_id) > 128:
            return self._receipt(run_id, "invalid-plan", "BLOCKED", False, "invalid_plan", ())
        if not isinstance(plan.objective, str) or not plan.objective.strip() or len(plan.objective) > 8000:
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_objective", ())
        if not isinstance(plan.steps, tuple) or not plan.steps or len(plan.steps) > self.max_steps:
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "step_budget_exceeded_or_empty", ())
        if any(not isinstance(s, ActionStep) or not isinstance(s.step_id, str) or not s.step_id for s in plan.steps):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_step_id", ())
        ids = [s.step_id for s in plan.steps]
        if len(set(ids)) != len(ids):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "duplicate_step_id", ())
        keys = [s.idempotency_key for s in plan.steps if s.idempotency_key is not None]
        if any(not isinstance(k, str) or not k or len(k) > 128 for k in keys) or len(set(keys)) != len(keys):
            return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "duplicate_or_invalid_idempotency_key", ())

        receipts: list[StepReceipt] = []
        results: list[Mapping[str, Any]] = []
        total_bytes = 0
        for step in plan.steps:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", step.step_id):
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_step_id", tuple(receipts))
            if not isinstance(step.tool, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", step.tool):
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_tool_name", tuple(receipts))
            spec = self.registry.get(step.tool)
            if spec is None:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="unknown_tool"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "unknown_tool", tuple(receipts))
            if not isinstance(step.arguments, Mapping) or any(not isinstance(k, str) for k in step.arguments):
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="invalid_arguments"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_arguments", tuple(receipts))
            try:
                encoded_args = json.dumps(dict(step.arguments), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
            except (TypeError, ValueError):
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="invalid_arguments"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "invalid_arguments", tuple(receipts))
            if len(encoded_args) > self.max_argument_bytes:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code="arguments_too_large"))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, "arguments_too_large", tuple(receipts))
            allowed, reason = self.policy.authorize(plan, step, spec)
            if not allowed:
                receipts.append(StepReceipt(step.step_id, step.tool, "BLOCKED", error_code=reason))
                return self._receipt(run_id, plan.plan_id, "BLOCKED", False, reason, tuple(receipts))
            try:
                result = spec.handler(json.loads(encoded_args.decode()))
                encoded_result = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
            except Exception as exc:
                code = "invalid_result" if isinstance(exc, (TypeError, ValueError)) else "tool_error"
                receipts.append(StepReceipt(step.step_id, step.tool, "FAILED", error_code=code))
                return self._receipt(run_id, plan.plan_id, "FAILED", False, code, tuple(receipts))
            limit = min(spec.max_result_bytes, self.max_total_result_bytes - total_bytes)
            if len(encoded_result) > limit:
                receipts.append(StepReceipt(step.step_id, step.tool, "FAILED", error_code="result_size_limit"))
                return self._receipt(run_id, plan.plan_id, "FAILED", False, "result_size_limit", tuple(receipts))
            total_bytes += len(encoded_result)
            digest = hashlib.sha256(encoded_result).hexdigest()
            receipts.append(StepReceipt(step.step_id, step.tool, "COMPLETED", digest, len(encoded_result), type(result).__name__))
            if result_sink is not None:
                try:
                    result_sink(step, result)
                except Exception:
                    return self._receipt(run_id, plan.plan_id, "FAILED", False, "result_sink_error", tuple(receipts))
            results.append({"step_id": step.step_id, "tool": step.tool, "result": result})

        try:
            verified = self.evaluator.verify(plan, tuple(results)) is True
        except Exception:
            verified = False
        if not verified:
            return self._receipt(run_id, plan.plan_id, "UNVERIFIED", False, "independent_verification_failed", tuple(receipts))

        reason = None
        if self.memory is not None:
            record = {
                "plan_id": plan.plan_id,
                "objective": plan.objective,
                "created_at": self.clock(),
                "verified": True,
                "steps": [{"step_id": r.step_id, "tool": r.tool, "result_sha256": r.result_sha256} for r in receipts],
            }
            try:
                self.memory.append_verified(record)
            except Exception:
                reason = "verified_memory_persist_failed"
        return self._receipt(run_id, plan.plan_id, "COMPLETED", True, reason, tuple(receipts))

    def _receipt(self, run_id, plan_id, status, verified, reason, steps):
        return RunReceipt(run_id or uuid.uuid4().hex, plan_id, status, verified, reason, steps, self.clock())

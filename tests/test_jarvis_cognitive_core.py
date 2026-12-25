"""Offline unit tests for the unified JARVIS cognitive core."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from vincent.jarvis.cognitive_core import (
    DeviceCommandRequest,
    DeviceControlGate,
    EmergencyShutdownController,
    MultimodalPerceptionGate,
    NativeFirstPlannerRouter,
    PerceptionEvent,
    PersistentVerifiedMemory,
    SelfCodeCorrectionGate,
    SelfCodeProposal,
    UnifiedCognitiveCore,
)
from vincent.jarvis.kernel import ActionStep, ExecutionPolicy, Plan, ToolRegistry, ToolSpec


class _StubPlanner:
    def __init__(self, name: str, is_native: bool, *, fail: bool = False, plan: Plan | None = None) -> None:
        self.name = name
        self.is_native = is_native
        self.fail = fail
        self._plan = plan

    def plan(self, goal: str, context: dict) -> Plan:
        if self.fail:
            raise RuntimeError("planner_unavailable")
        assert self._plan is not None
        return self._plan


class _AlwaysPassEvaluator:
    def verify(self, plan: Plan, results: tuple) -> bool:
        return True


class _AllowReadPolicy(ExecutionPolicy):
    def __init__(self, allowed_scopes: frozenset[str] = frozenset({"read:status"})) -> None:
        super().__init__(granted_scopes=allowed_scopes)


class CognitiveCoreTests(unittest.TestCase):
    def _make_registry(self) -> ToolRegistry:
        return ToolRegistry([
            ToolSpec(
                "status_read",
                lambda args: {"ok": True, "echo": args.get("key", "v")},
                frozenset({"read:status"}),
            )
        ])

    def _sample_plan(self, plan_id: str = "plan-1") -> Plan:
        return Plan(
            plan_id=plan_id,
            objective="Check status",
            steps=(ActionStep(step_id="s1", tool="status_read", arguments={"key": "cpu"}),),
        )

    def test_native_first_routing_and_specialist_fallback(self) -> None:
        native = _StubPlanner("vincent-native", True, plan=self._sample_plan("p-native"))
        specialist = _StubPlanner("deepseek-specialist", False, plan=self._sample_plan("p-spec"))
        router = NativeFirstPlannerRouter(native, [specialist])
        self.assertEqual(router.plan("g", {}).plan_id, "p-native")
        self.assertTrue(router.last_route["is_native"])
        self.assertFalse(router.last_route["fallback"])

        native_down = _StubPlanner("vincent-native", True, fail=True)
        router2 = NativeFirstPlannerRouter(native_down, [specialist])
        self.assertEqual(router2.plan("g", {}).plan_id, "p-spec")
        self.assertTrue(router2.last_route["fallback"])

    def test_persistent_verified_memory_hash_chain_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = PersistentVerifiedMemory(Path(tmp) / "memory.jsonl")
            with self.assertRaises(ValueError):
                mem.append_verified({"verified": False, "note": "nope"})
            with self.assertRaises(ValueError):
                mem.append_verified({"verified": True, "raw_output": "secret"})
            mem.append_verified({"verified": True, "plan_id": "p1", "objective": "o1"})
            mem.append_verified({"verified": True, "plan_id": "p2", "objective": "o2"})
            ok, count, err = mem.verify_integrity()
            self.assertTrue(ok)
            self.assertEqual(count, 2)
            self.assertIsNone(err)
            # Tamper with line 1
            text = mem.path.read_text(encoding="utf-8").replace("o1", "XX")
            mem.path.write_text(text, encoding="utf-8")
            ok2, _, err2 = mem.verify_integrity()
            self.assertFalse(ok2)
            self.assertEqual(err2, "memory_entry_digest_mismatch")

    def test_emergency_shutdown_blocks_execution_and_requires_owner_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = PersistentVerifiedMemory(Path(tmp) / "mem.jsonl")
            core = UnifiedCognitiveCore(
                registry=self._make_registry(),
                policy=_AllowReadPolicy(),
                evaluator=_AlwaysPassEvaluator(),
                planner_router=NativeFirstPlannerRouter(_StubPlanner("vincent-native", True, plan=self._sample_plan())),
                memory=mem,
            )
            r1 = core.execute_goal("check status")
            self.assertEqual(r1.status, "COMPLETED")
            self.assertTrue(r1.verified)
            core.emergency_stop(reason="owner_halt", triggered_by="owner")
            r2 = core.execute_goal("check status again")
            self.assertEqual(r2.status, "BLOCKED")
            self.assertEqual(r2.reason, "emergency_shutdown_active")
            with self.assertRaises(PermissionError):
                core.shutdown.reset_with_owner_authorization(owner_confirmed=False, authorization_id="auth-1")
            self.assertTrue(core.shutdown.reset_with_owner_authorization(owner_confirmed=True, authorization_id="auth-1"))
            r3 = core.execute_goal("resume status")
            self.assertEqual(r3.status, "COMPLETED")

    def test_perception_gate_sanitizes_and_rejects_raw_payloads(self) -> None:
        gate = MultimodalPerceptionGate()
        digest = hashlib.sha256(b"audio-summary").hexdigest()
        ok, err = gate.accept(PerceptionEvent("ev-1", "voice", digest, {"duration_s": 1.2}))
        self.assertTrue(ok)
        self.assertIsNone(err)
        ok_bad, err_bad = gate.accept(PerceptionEvent("ev-2", "vision", digest, {"raw_image": "base64"}))
        self.assertFalse(ok_bad)
        self.assertIn("forbidden_raw_payload", err_bad or "")

    def test_device_control_gate_enforces_scope_approval_idempotency_and_shutdown(self) -> None:
        shutdown = EmergencyShutdownController()
        gate = DeviceControlGate(allowed_devices=frozenset({"phone-1"}), granted_scopes=frozenset({"device:notify"}))
        req = DeviceCommandRequest("phone-1", "notify", "device:notify", "app-1", "idem-1")
        self.assertEqual(gate.authorize(req, shutdown=shutdown, approved_ids=frozenset({"app-1"})), (True, None))
        # Replay blocked
        self.assertEqual(gate.authorize(req, shutdown=shutdown, approved_ids=frozenset({"app-1"})), (False, "duplicate_device_command"))
        # Missing approval blocked
        req2 = DeviceCommandRequest("phone-1", "notify", "device:notify", None, "idem-2")
        self.assertEqual(gate.authorize(req2, shutdown=shutdown, approved_ids=frozenset({"app-1"})), (False, "device_approval_required"))
        # Shutdown blocks all device commands
        shutdown.trigger(reason="halt")
        req3 = DeviceCommandRequest("phone-1", "notify", "device:notify", "app-1", "idem-3")
        self.assertEqual(gate.authorize(req3, shutdown=shutdown, approved_ids=frozenset({"app-1"})), (False, "emergency_shutdown_active"))

    def test_self_code_correction_gate_protects_sensitive_paths(self) -> None:
        shutdown = EmergencyShutdownController()
        gate = SelfCodeCorrectionGate()
        p_sha = hashlib.sha256(b"diff").hexdigest()
        protected = SelfCodeProposal("prop-1", ("vincent/security/auth.py",), p_sha, False, True, "abc1234", True)
        self.assertEqual(gate.evaluate(protected, shutdown=shutdown), (False, "protected_path_requires_human_approval"))
        self.assertEqual(
            gate.evaluate(protected, shutdown=shutdown, human_approved_protected=True),
            (True, "ELIGIBLE_FOR_REVIEW_OR_STANDING_GATE"),
        )
        normal = SelfCodeProposal("prop-2", ("vincent/reasoning/helper.py",), p_sha, False, True, "abc1234", True)
        self.assertEqual(gate.evaluate(normal, shutdown=shutdown), (True, "ELIGIBLE_FOR_REVIEW_OR_STANDING_GATE"))


if __name__ == "__main__":
    unittest.main()

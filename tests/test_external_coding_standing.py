"""Offline standing-owner activation, state restart, and fail-closed admission tests."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vincent.external_coding import standing
from vincent.external_coding.client import CodingEngineError, DatabricksClient
from vincent.external_coding.worker import command_claim, _read_json, _write_json

POLICY = {"schema_version": 2, "policy_id": standing.POLICY_ID, "enabled": True,
          "owner_authorized": True, "billing_status": "UNVERIFIED", "cost_risk_accepted": True,
          "validation_task_id": standing.VALIDATION_TASK,
          "discovery_scope": "public-research-python"}
FP = "a" * 64
DIGEST = "b" * 64
BASE = "c" * 40
BRANCH = "research/databricks-candidate-validation-aaaaaaaaaa"


class StandingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name)
        self.policy = dict(POLICY)
        self.queue = {"schema_version": 1, "tasks": [{
            "task_id": standing.VALIDATION_TASK, "status": "AWAITING_HUMAN_REVIEW",
            "logical_base_sha": BASE, "owner_authorized_live_cycles_started": 1,
            "owner_authorization": {"allow_cpu_self_correction": True}}]}
        self.journal = {"schema_version": 1, "active": None, "entries": {FP: {
            "status": "AWAITING_HUMAN_REVIEW", "task_id": standing.VALIDATION_TASK,
            "patch_sha256": DIGEST, "candidate_branch": BRANCH, "base_sha": BASE,
            "candidate_commit": "d" * 40}}}
        self.receipt = {"task_id": standing.VALIDATION_TASK, "status": "AWAITING_HUMAN_REVIEW",
                        "fingerprint": FP, "patch_sha256": DIGEST, "test_passed": True,
                        "candidate_branch": BRANCH, "test_metrics": {"wall_seconds": 0.5, "os_isolation": "docker-network-none-read-only"},
                        "execution_diagnostics": {"generation_completed": True, "review_completed": True,
                            "requests": [{"stage": stage, "model": "system.ai.test", "http_status": 200,
                                          "completion_status": "COMPLETED"}
                                         for stage in ("analysis", "generation", "review")]}}
        self.persist()

    def persist(self):
        _write_json(self.state / standing.POLICY_FILE, self.policy)
        _write_json(self.state / "queue.json", self.queue)
        _write_json(self.state / "journal.json", self.journal)
        _write_json(self.state / "receipts/validation-run.json", self.receipt)

    def claim(self, run):
        command_claim(SimpleNamespace(state_dir=str(self.state), run_id=run, lease_seconds=900))
        self.queue = _read_json(self.state / "queue.json")
        self.journal = _read_json(self.state / "journal.json")

    def test_real_baseline_discovery_then_restart_claim(self):
        self.claim("one")
        task = self.queue["tasks"][-1]
        self.assertTrue(task["task_id"].startswith("auto-research-"))
        self.assertIn("experiment_spec", task)
        self.assertGreater(self.queue["discovery_inventory"]["novel_experiments"], 2)
        self.assertEqual(task["owner_authorized_live_cycles_started"], 1)
        self.assertEqual(self.journal["active"]["task_id"], task["task_id"])
        self.claim("one")
        self.assertEqual(len(self.queue["tasks"]), 2)
        self.assertEqual(self.queue["tasks"][-1]["owner_authorized_live_cycles_started"], 1)
        with self.assertRaises(CodingEngineError):
            self.claim("other")
        # Restart after terminal result; a distinct unmet opportunity is selected.
        self.queue["tasks"][-1]["status"] = "REVIEW_HOLD"
        self.journal["active"] = None
        self.persist()
        self.claim("two")
        self.assertNotEqual(self.queue["tasks"][-1]["opportunity_evidence"], self.queue["tasks"][-2]["opportunity_evidence"])
        self.assertEqual(self.queue["tasks"][-2]["owner_authorized_live_cycles_started"], 1)
        self.assertEqual(self.queue["tasks"][-1]["owner_authorized_live_cycles_started"], 1)

    def test_no_activation_without_isolated_pass_and_exact_candidate(self):
        for value in (False, None):
            self.receipt["test_passed"] = value
            self.persist()
            self.claim("bad")
            self.assertIsNone(self.journal["active"])
            self.assertEqual(len(self.queue["tasks"]), 1)
        self.receipt["test_passed"] = True
        self.receipt["patch_sha256"] = "f" * 64
        self.persist()
        self.claim("mismatch")
        self.assertIsNone(self.journal["active"])

    def test_http_success_without_review_is_insufficient(self):
        self.receipt["execution_diagnostics"]["review_completed"] = False
        self.persist()
        self.claim("no-review")
        self.assertEqual(len(self.queue["tasks"]), 1)

    def test_owner_revocation_blocks_discovery_and_claim(self):
        self.policy["enabled"] = False
        self.persist()
        self.claim("revoked")
        self.assertIsNone(self.journal["active"])
        self.assertIn("OWNER_REVOKED", (self.state / "DASHBOARD.md").read_text())

    def test_billing_and_auth_holds_block_all_new_tasks(self):
        for code in ("BILLING_REQUIRED", "AUTH_OR_PERMISSION", "PATCH_PROTECTED_PATH_FORBIDDEN"):
            self.queue["tasks"][0]["status"] = "REVIEW_HOLD"
            self.queue["tasks"][0]["last_error_code"] = code
            self.persist()
            self.claim("hold-" + code)
            self.assertEqual(len(self.queue["tasks"]), 1)
            self.assertIn("PROVIDER_OR_SECURITY_HOLD", (self.state / "DASHBOARD.md").read_text())

    def test_quota_wait_resume_same_logical_cycle(self):
        self.claim("first")
        task = self.queue["tasks"][-1]
        task.update(status="PROVIDER_COOLDOWN", provider_resume_status="QUEUED",
                    next_attempt_at=100, last_error_code="QUOTA_OR_RATE_LIMIT")
        self.journal["active"] = None
        self.persist()
        with patch("vincent.external_coding.worker.time.time", return_value=50):
            self.claim("early")
        self.assertIsNone(self.journal["active"])
        with patch("vincent.external_coding.worker.time.time", return_value=101):
            self.claim("due")
        self.assertEqual(self.journal["active"]["task_id"], task["task_id"])
        self.assertEqual(self.queue["tasks"][-1]["owner_authorized_live_cycles_started"], 1)
        self.assertEqual(self.queue["tasks"][-1]["provider_resume_count"], 1)

    def test_interrupted_ambiguous_cycle_never_reused(self):
        self.claim("first")
        self.journal["active"]["expires_at"] = 1
        self.persist()
        self.claim("after-restart")
        self.assertEqual(self.queue["tasks"][-2]["status"], "HOLD_INCOMPLETE_RECEIPT")
        self.assertEqual(self.queue["tasks"][-2]["owner_authorized_live_cycles_started"], 1)
        self.assertTrue((self.state / "receipts/first.json").is_file())
        self.assertNotEqual(self.queue["tasks"][-1]["opportunity_evidence"], self.queue["tasks"][-2]["opportunity_evidence"])

    def test_tampered_task_never_claimed(self):
        self.claim("first")
        self.journal["active"] = None
        task = self.queue["tasks"][-1]
        task.update(status="QUEUED", owner_authorized_live_cycles_started=0,
                    editable_paths=["vincent/external_coding/worker.py"])
        self.persist()
        self.claim("tampered")
        self.assertIsNone(self.journal["active"])
        self.assertEqual(self.queue["tasks"][-1]["status"], "PROVIDER_HOLD")

    def test_function_scope_and_no_test_tampering(self):
        before = "def f(x): return x\ndef g(x): return x\n"
        standing.validate_function_scope(before, "def f(x): return x + 1\ndef g(x): return x\n", "f")
        for after in ("def f(x): return x + 1\ndef g(x): return 0\n",
                      "def f(x): import unittest; return x\ndef g(x): return x\n",
                      "def f(x): return globals()\ndef g(x): return x\n"):
            with self.assertRaises(CodingEngineError):
                standing.validate_function_scope(before, after, "f")

    def test_two_distinct_noop_tasks_route_to_registered_debugging_model(self):
        from vincent.external_coding.client import MODEL_REGISTRY
        failed = []
        for task_id in ("auto-research-one", "auto-research-two"):
            failed.append({
                "task_id": task_id,
                "last_error_code": "PATCH_EMPTY",
                "last_failure_diagnostics": {
                    "validation_rule": "PATCH_EMPTY",
                    "model_usage": {"by_model": {
                        "system.ai.gpt-oss-120b": {"requests": 3, "input_tokens": 10, "output_tokens": 10}
                    }},
                },
            })
        self.assertEqual(
            standing.evidence_coding_route({"tasks": failed}),
            MODEL_REGISTRY["debugging"],
        )
        # Multiple request rows for one task are not independent evidence.
        failed[1]["task_id"] = failed[0]["task_id"]
        self.assertIsNone(standing.evidence_coding_route({"tasks": failed}))
        failed[1]["task_id"] = "auto-research-two"
        # This third historical receipt has a reasoning model plus a distinct
        # generation model; stage-level request counts identify the latter.
        failed.append({
            "task_id": "auto-research-qwen-single",
            "last_error_code": "PATCH_EMPTY",
            "last_failure_diagnostics": {
                "validation_rule": "PATCH_EMPTY",
                "model_usage": {"by_model": {
                    "system.ai.gpt-oss-120b": {"requests": 1, "input_tokens": 1, "output_tokens": 1},
                    MODEL_REGISTRY["coding"]: {"requests": 3, "input_tokens": 3, "output_tokens": 3},
                }, "by_stage": {
                    "analysis": {"requests": 1, "input_tokens": 1, "output_tokens": 1},
                    "generation": {"requests": 1, "input_tokens": 1, "output_tokens": 1},
                    "correction": {"requests": 2, "input_tokens": 2, "output_tokens": 2},
                }},
            },
        })
        self.assertEqual(
            standing.evidence_coding_route({"tasks": failed}),
            MODEL_REGISTRY["debugging"],
        )

        # If the debugging route itself later has two independent no-op
        # failures, select the remaining approved coding model, not the old one.
        failed[1]["task_id"] = "auto-research-three"
        failed.extend([
            {"task_id": "auto-research-debug-one", "last_error_code": "PATCH_EMPTY",
             "last_failure_diagnostics": {"validation_rule": "PATCH_EMPTY",
               "model_usage": {"by_model": {MODEL_REGISTRY["debugging"]:
                 {"requests": 2, "input_tokens": 1, "output_tokens": 1}}}}},
            {"task_id": "auto-research-debug-two", "last_error_code": "PATCH_EMPTY",
             "last_failure_diagnostics": {"validation_rule": "PATCH_EMPTY",
               "model_usage": {"by_model": {MODEL_REGISTRY["debugging"]:
                 {"requests": 2, "input_tokens": 1, "output_tokens": 1}}}}},
        ])
        self.assertEqual(
            standing.evidence_coding_route({"tasks": failed}),
            MODEL_REGISTRY["coding"],
        )
        for role in ("coding", "reasoning"):
            for index in range(2):
                failed.append({
                    "task_id": f"auto-research-{role}-{index}",
                    "last_error_code": "PATCH_EMPTY",
                    "last_failure_diagnostics": {"validation_rule": "PATCH_EMPTY",
                        "model_usage": {"by_model": {MODEL_REGISTRY[role]:
                            {"requests": 2, "input_tokens": 1, "output_tokens": 1}}}},
                })
        self.assertTrue(standing.coding_route_exhausted({"tasks": failed}))

    def test_noop_aware_task_template_is_immutable_and_explicit(self):
        spec = {
            "scopes": [{"path": "vincent/sample.py", "kind": "class", "name": "Sample",
                        "nodes": 10, "loops": 1, "branches": 1}],
            "files": {"vincent/sample.py": "a" * 64},
            "test": "tests/test_sample.py",
            "test_sha256": "b" * 64,
            "experiment": "regression_or_efficiency",
        }
        task = standing.task_template(
            spec, "c" * 40, standing.discovery.digest(spec), self.policy,
            "hypothesis-noop-aware-v2",
        )
        standing.validate_standing_task(task, self.policy)
        self.assertEqual(task["response_strategy"], "hypothesis-noop-aware-v2")
        self.assertIn("VINCENT_NO_GO:", task["task"])
        self.assertIn("test-observable behavior", task["task"])

    def test_request_guard_precedes_network(self):
        client = DatabricksClient(token="test")
        client.request_guard = lambda: (_ for _ in ()).throw(CodingEngineError("revoked"))
        with patch("urllib.request.urlopen") as request:
            with self.assertRaises(CodingEngineError):
                client._post({}, 10)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()

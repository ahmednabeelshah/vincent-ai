"""Tests for interrupted cycle recovery, uncertain-token accounting, and anti-leakage guards."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from vincent.external_coding import worker
from vincent.external_coding.quota import (
    DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS,
    DailyTokenLedger,
)


class TestInterruptedRecoveryAndQuotaLeakage(unittest.TestCase):
    def test_record_uncertain_run_is_idempotent_and_sums_distinct_runs(self):
        fixed_now = 1798120000.0
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyTokenLedger(Path(tmp), clock=lambda: fixed_now)
            s1 = ledger.record_uncertain_run("run-cancel-1", tokens=50_000)
            self.assertEqual(s1["vincent_used_tokens"], 50_000)
            self.assertEqual(s1["expired_uncertain_tokens"], 50_000)

            # Re-recording same run_id must be idempotent (no double charge).
            s2 = ledger.record_uncertain_run("run-cancel-1", tokens=50_000)
            self.assertEqual(s2["vincent_used_tokens"], 50_000)

            # A distinct interrupted run adds accurately.
            s3 = ledger.record_uncertain_run("run-cancel-2", tokens=25_000)
            self.assertEqual(s3["vincent_used_tokens"], 75_000)

    def test_claim_recovers_interrupted_free_task_once_and_charges_expired_lease(self):
        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            ledger = DailyTokenLedger(state)
            r_seed = ledger.reserve(100, run_id="seed-init")
            ledger.reconcile(r_seed, failed_before_send=True)
            (state / "journal.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "entries": {},
                    "active": {
                        "task_id": "t-free-1",
                        "run_id": "run-old-dead",
                        "claimed_at": now - 4000,
                        "expires_at": now - 10,
                    },
                }),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "tasks": [
                        {
                            "task_id": "t-free-1",
                            "status": "QUEUED",
                            "target_branch": "main",
                            "owner_authorized_live_cycles_started": 1,
                            "owner_authorization": {
                                "owner_authorized": True,
                                "authorized_task_id": "t-free-1",
                                "billing_status": "VERIFIED_FREE",
                                "cost_risk_accepted": True,
                                "maximum_live_cycles": 1,
                            },
                        }
                    ],
                }),
                encoding="utf-8",
            )
            args = argparse.Namespace(state_dir=str(state), run_id="run-new-1", lease_seconds=900)
            with mock.patch.dict("os.environ", {"GITHUB_OUTPUT": ""}):
                rc = worker.command_claim(args)
            self.assertEqual(rc, 0)

            q = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            t = q["tasks"][0]
            self.assertEqual(t["auto_recovery_attempts"], 1)
            self.assertEqual(t["owner_authorized_live_cycles_started"], 1)

            j = json.loads((state / "journal.json").read_text(encoding="utf-8"))
            self.assertEqual(j["active"]["run_id"], "run-new-1")

            # Old interrupted run receipt persisted and conservatively charged.
            self.assertTrue((state / "receipts" / "run-old-dead.json").is_file())
            snap = ledger.snapshot()
            self.assertEqual(snap["expired_uncertain_tokens"], DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS)

            # Second expiry must NOT auto-recover a second time.
            j["active"]["expires_at"] = time.time() - 10
            (state / "journal.json").write_text(json.dumps(j), encoding="utf-8")
            args2 = argparse.Namespace(state_dir=str(state), run_id="run-new-2", lease_seconds=900)
            with mock.patch.dict("os.environ", {"GITHUB_OUTPUT": ""}):
                worker.command_claim(args2)
            q2 = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            self.assertEqual(q2["tasks"][0]["status"], "HOLD_INCOMPLETE_RECEIPT")
            self.assertEqual(q2["tasks"][0]["auto_recovery_attempts"], 1)

            # Replaying already-recorded run_id is strictly refused.
            args_dup = argparse.Namespace(state_dir=str(state), run_id="run-old-dead", lease_seconds=900)
            with mock.patch.dict("os.environ", {"GITHUB_OUTPUT": ""}):
                worker.command_claim(args_dup)
            j_after = json.loads((state / "journal.json").read_text(encoding="utf-8"))
            self.assertIsNone(j_after["active"])

    def test_record_charges_uncertain_tokens_when_cancelled_without_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            cand_dir = state / "empty-cand"
            cand_dir.mkdir()
            ledger = DailyTokenLedger(state)
            r_seed = ledger.reserve(100, run_id="seed-init")
            ledger.reconcile(r_seed, failed_before_send=True)
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "t1", "run_id": "run-killed"}}),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({"schema_version": 1, "tasks": [{"task_id": "t1", "status": "QUEUED"}]}),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                state_dir=str(state),
                task_id="t1",
                run_id="run-killed",
                candidate_dir=str(cand_dir),
                test_result=None,
                published=None,
                auto_merge_result=None,
                failure=None,
            )
            rc = worker.command_record(args)
            self.assertEqual(rc, 0)
            snap = ledger.snapshot()
            self.assertEqual(snap["expired_uncertain_tokens"], DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS)
            self.assertEqual(snap["vincent_used_tokens"], DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS)

    def test_claim_recovers_cycle_deadline_once_and_never_retries_security_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": None}),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "tasks": [
                        {
                            "task_id": "t-sec-hold",
                            "status": "REVIEW_HOLD",
                            "last_error_code": "SECURITY_VALIDATION",
                            "target_branch": "main",
                            "owner_authorized_live_cycles_started": 1,
                            "owner_authorization": {
                                "owner_authorized": True,
                                "authorized_task_id": "t-sec-hold",
                                "billing_status": "VERIFIED_FREE",
                                "cost_risk_accepted": True,
                                "maximum_live_cycles": 1,
                            },
                        },
                        {
                            "task_id": "t-deadline-1",
                            "status": "REVIEW_HOLD",
                            "last_error_code": "CYCLE_DEADLINE",
                            "last_patch_sha256": "a" * 64,
                            "target_branch": "main",
                            "owner_authorized_live_cycles_started": 1,
                            "owner_authorization": {
                                "owner_authorized": True,
                                "authorized_task_id": "t-deadline-1",
                                "billing_status": "VERIFIED_FREE",
                                "cost_risk_accepted": True,
                                "maximum_live_cycles": 1,
                            },
                        },
                    ],
                }),
                encoding="utf-8",
            )
            args = argparse.Namespace(state_dir=str(state), run_id="run-dl-1", lease_seconds=900)
            with mock.patch.dict("os.environ", {"GITHUB_OUTPUT": ""}):
                rc = worker.command_claim(args)
            self.assertEqual(rc, 0)
            q = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            by_id = {t["task_id"]: t for t in q["tasks"]}
            # Security hold must never auto-recover.
            self.assertEqual(by_id["t-sec-hold"]["status"], "REVIEW_HOLD")
            self.assertEqual(by_id["t-sec-hold"].get("auto_recovery_attempts", 0), 0)
            # CYCLE_DEADLINE recovers once.
            self.assertEqual(by_id["t-deadline-1"]["auto_recovery_attempts"], 1)
            self.assertEqual(by_id["t-deadline-1"]["last_recovered_from"], "CYCLE_DEADLINE")
            self.assertEqual(by_id["t-deadline-1"]["owner_authorized_live_cycles_started"], 1)

            # Second CYCLE_DEADLINE must NOT auto-recover again.
            q["tasks"][1]["status"] = "REVIEW_HOLD"
            q["tasks"][1]["last_error_code"] = "CYCLE_DEADLINE"
            (state / "queue.json").write_text(json.dumps(q), encoding="utf-8")
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": None}),
                encoding="utf-8",
            )
            args2 = argparse.Namespace(state_dir=str(state), run_id="run-dl-2", lease_seconds=900)
            with mock.patch.dict("os.environ", {"GITHUB_OUTPUT": ""}):
                worker.command_claim(args2)
            q2 = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            by_id2 = {t["task_id"]: t for t in q2["tasks"]}
            self.assertEqual(by_id2["t-deadline-1"]["status"], "REVIEW_HOLD")
            self.assertEqual(by_id2["t-deadline-1"]["auto_recovery_attempts"], 1)

    def test_classify_unclaimed_reason_separates_all_statuses(self):
        now = 1000.0
        self.assertEqual(
            worker._classify_unclaimed_reason(items=[], policy=None, policy_status=None, unresolved_quota=True, now=now),
            "QUOTA_EXHAUSTED",
        )
        self.assertEqual(
            worker._classify_unclaimed_reason(items=[], policy=None, policy_status=None, unresolved_quota=False, now=now),
            "QUEUE_EMPTY",
        )
        self.assertEqual(
            worker._classify_unclaimed_reason(
                items=[{"task_id": "t1", "status": "PROVIDER_COOLDOWN", "next_attempt_at": now + 600}],
                policy=None,
                policy_status=None,
                unresolved_quota=False,
                now=now,
            ),
            "PROVIDER_COOLDOWN",
        )
        pol = {"validation_task_id": "val-task-1"}
        self.assertEqual(
            worker._classify_unclaimed_reason(
                items=[{"task_id": "val-task-1", "status": "REVIEW_HOLD", "last_error_code": "CYCLE_DEADLINE"}],
                policy=pol,
                policy_status="PENDING_LIVE_VALIDATION",
                unresolved_quota=False,
                now=now,
            ),
            "VALIDATION_TASK_FAILED",
        )
        self.assertEqual(
            worker._classify_unclaimed_reason(
                items=[{"task_id": "val-task-1", "status": "REVIEW_HOLD", "last_error_code": "SECURITY_VALIDATION"}],
                policy=pol,
                policy_status="PENDING_LIVE_VALIDATION",
                unresolved_quota=False,
                now=now,
            ),
            "SECURITY_OR_PROVIDER_HOLD",
        )
        self.assertEqual(
            worker._classify_unclaimed_reason(
                items=[],
                policy=pol,
                policy_status="PENDING_LIVE_VALIDATION",
                unresolved_quota=False,
                now=now,
            ),
            "PENDING_LIVE_VALIDATION",
        )

    def test_standing_dashboard_reflects_verified_free_and_automerge(self):
        from vincent.external_coding import standing
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            policy = {
                "schema_version": 3,
                "policy_id": "vincent-external-research-20261224-v2-deepseek",
                "enabled": True,
                "owner_authorized": True,
                "billing_status": "VERIFIED_FREE",
                "cost_risk_accepted": True,
                "validation_task_id": "val-task-1",
                "discovery_scope": "public-research-python",
                "auto_merge_low_risk": True,
            }
            md = standing.dashboard(state, {"tasks": []}, {"entries": {}}, policy)
            self.assertIn("Billing: VERIFIED_FREE", md)
            self.assertIn("Low-risk auto-merge: enabled", md)

    def test_record_puts_cycle_budget_reached_in_bounded_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            cand_dir = state / "cand"
            cand_dir.mkdir()
            fail_file = state / "fail.json"
            fail_file.write_text(
                json.dumps({"code": "CYCLE_BUDGET_REACHED", "stage": "generation", "retry_after_seconds": 900}),
                encoding="utf-8",
            )
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "t-429", "run_id": "r1"}}),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({"schema_version": 1, "tasks": [{"task_id": "t-429", "status": "QUEUED"}]}),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                state_dir=str(state),
                task_id="t-429",
                run_id="r1",
                candidate_dir=str(cand_dir),
                test_result=None,
                published=None,
                auto_merge_result=None,
                failure=str(fail_file),
            )
            worker.command_record(args)
            q = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            self.assertEqual(q["tasks"][0]["status"], "PROVIDER_COOLDOWN")
            self.assertEqual(q["tasks"][0]["provider_retry_attempts"], 1)
            self.assertEqual(q["tasks"][0]["last_error_code"], "CYCLE_BUDGET_REACHED")

            # After 3 prior retries, must stop cooling down and hold for review.
            q["tasks"][0]["status"] = "QUEUED"
            q["tasks"][0]["provider_retry_attempts"] = 3
            (state / "queue.json").write_text(json.dumps(q), encoding="utf-8")
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "t-429", "run_id": "r2"}}),
                encoding="utf-8",
            )
            args.run_id = "r2"
            worker.command_record(args)
            q2 = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            self.assertEqual(q2["tasks"][0]["status"], "REVIEW_HOLD")
            self.assertEqual(q2["tasks"][0]["last_error_code"], "CYCLE_BUDGET_REACHED")

    def test_validate_python_source_allows_only_unshadowed_re_compile(self):
        from vincent.external_coding.sandbox import validate_python_source
        from vincent.external_coding.client import CodingEngineError

        # Safe stdlib re.compile passes.
        validate_python_source("import re\nPAT = re.compile(r'abc')\n", "vincent/safe.py")
        # Real logic.py and checks.py baselines pass.
        for p in ("vincent/knowledge/logic.py", "vincent/datafactory/generators/checks.py"):
            validate_python_source(Path(p).read_text(encoding="utf-8"), p)

        # Unsafe or shadowed forms MUST still be rejected.
        for bad in (
            "compile('1+1', 'x', 'eval')\n",
            "import builtins\nbuiltins.compile('1+1', 'x', 'eval')\n",
            "import re\nre = object()\nre.compile('abc')\n",
            "import re\ndef f(re):\n    return re.compile('abc')\n",
            "import re\ncompile('1+1', 'x', 'eval')\n",
            "eval('1+1')\n",
            "exec('x=1')\n",
        ):
            with self.assertRaises(CodingEngineError, msg=f"Should reject: {bad!r}"):
                validate_python_source(bad, "vincent/bad.py")

    def test_stage_checkpoint_save_validate_resume_and_reject_corrupt(self):
        import hashlib
        from vincent.external_coding import standing
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            policy = {
                "schema_version": 3,
                "policy_id": "vincent-external-research-20261224-v2-deepseek",
                "enabled": True,
                "owner_authorized": True,
                "billing_status": "VERIFIED_FREE",
                "cost_risk_accepted": True,
                "validation_task_id": "auto-research-test1",
                "discovery_scope": "public-research-python",
                "auto_merge_low_risk": True,
            }
            patch = "--- a/vincent/x.py\n+++ b/vincent/x.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
            patch_sha = hashlib.sha256(patch.encode("utf-8")).hexdigest()
            pipe = SimpleNamespace(
                last_static_passed=True,
                last_valid_patch=patch,
                last_analysis_text="Concise invariant analysis.",
                last_valid_patch_sha256=patch_sha,
                models={"reasoning": "deepseek-v4.1-flash", "coding": "deepseek-v4.1-flash"},
                usage={"reasoning": {"requests": 1, "prompt_tokens": 10, "completion_tokens": 5}},
            )
            out_dir = state / "cand"
            self.assertTrue(worker.save_stage_checkpoint(
                out_dir, task_id="task-stage-1", base_sha="a" * 40, policy=policy, pipeline=pipe
            ))
            # Persist via command_record on PROVIDER_COOLDOWN.
            fail_file = out_dir / "failure.json"
            fail_file.write_text(
                json.dumps({"code": "CYCLE_BUDGET_REACHED", "stage": "review", "retry_after_seconds": 900}),
                encoding="utf-8",
            )
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "task-stage-1", "run_id": "r1"}}),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({"schema_version": 1, "tasks": [{"task_id": "task-stage-1", "status": "QUEUED"}]}),
                encoding="utf-8",
            )
            worker.command_record(argparse.Namespace(
                state_dir=str(state), task_id="task-stage-1", run_id="r1",
                candidate_dir=str(out_dir), test_result=None, published=None,
                auto_merge_result=None, failure=str(fail_file),
            ))
            loaded = worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-stage-1"}, base_sha="a" * 40, policy=policy
            )
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["stage"], "review")
            self.assertEqual(loaded["patch_sha256"], patch_sha)

            # Base SHA mismatch MUST fail closed.
            self.assertIsNone(worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-stage-1"}, base_sha="b" * 40, policy=policy
            ))
            # Policy mismatch MUST fail closed.
            self.assertIsNone(worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-stage-1"}, base_sha="a" * 40, policy={**policy, "max_patch_lines": 50}
            ))
            # Tampered patch bytes MUST fail closed.
            _, p_path = worker._stage_checkpoint_paths(state, "task-stage-1")
            p_path.write_text(patch + "# tampered\n", encoding="utf-8")
            self.assertIsNone(worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-stage-1"}, base_sha="a" * 40, policy=policy
            ))

    def test_adaptive_request_pacing_widens_on_429_and_decays_on_200(self):
        from vincent.external_coding.inferaft import InferaftClient, ProviderTelemetry
        from vincent.external_coding.client import QuotaExceededError

        sleeps = []
        client = InferaftClient(
            api_key="test-key",
            min_request_interval_seconds=2.0,
            max_request_interval_seconds=20.0,
            max_rate_limit_retries=2,
            sleep_fn=sleeps.append,
        )
        calls = [0]

        def fake_http(*_args, **_kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise QuotaExceededError("429", status_code=429, code="QUOTA_OR_RATE_LIMIT", retry_eligible=True)
            return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}, ProviderTelemetry()

        client._http_request = fake_http
        data, _ = client._post_with_compat_and_backoff(
            {"model": "deepseek-v4.1-flash", "messages": []},
            timeout=10.0, stream=False, estimated_tokens=20, deadline=None,
        )
        self.assertIn("choices", data)
        # First retry widened interval from 2.0 to 4.0, then decayed by 0.8 on 200 to 3.2.
        self.assertAlmostEqual(client._adaptive_interval_seconds, 3.2, places=3)
        self.assertGreaterEqual(len(sleeps), 1)
        self.assertEqual(sleeps[0], 5.0)

    def test_generation_stage_checkpoint_persists_without_patch_and_resumes(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            policy = {
                "schema_version": 3,
                "policy_id": "vincent-external-research-20261224-v2-deepseek",
                "enabled": True,
                "owner_authorized": True,
                "billing_status": "VERIFIED_FREE",
                "cost_risk_accepted": True,
                "validation_task_id": "auto-research-test1",
                "discovery_scope": "public-research-python",
                "auto_merge_low_risk": True,
            }
            pipe = SimpleNamespace(
                last_static_passed=False,
                last_valid_patch="",
                last_analysis_text="Primary bottleneck: repeated tensor allocation in loop.",
                last_valid_patch_sha256=None,
                models={"reasoning": "deepseek-v4.1-flash"},
                usage={"reasoning": {"requests": 1, "prompt_tokens": 100, "completion_tokens": 40}},
            )
            out_dir = state / "cand"
            self.assertTrue(worker.save_stage_checkpoint(
                out_dir, task_id="task-gen-1", base_sha="c" * 40, policy=policy, pipeline=pipe
            ))
            self.assertTrue((out_dir / "stage_checkpoint.json").is_file())
            self.assertFalse((out_dir / "stage_checkpoint.patch").exists())

            fail_file = out_dir / "failure.json"
            fail_file.write_text(
                json.dumps({"code": "QUOTA_OR_RATE_LIMIT", "stage": "generation", "retry_eligible": True, "retry_after_seconds": 900}),
                encoding="utf-8",
            )
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "task-gen-1", "run_id": "r1"}}),
                encoding="utf-8",
            )
            (state / "queue.json").write_text(
                json.dumps({"schema_version": 1, "tasks": [{"task_id": "task-gen-1", "status": "QUEUED"}]}),
                encoding="utf-8",
            )
            worker.command_record(argparse.Namespace(
                state_dir=str(state), task_id="task-gen-1", run_id="r1",
                candidate_dir=str(out_dir), test_result=None, published=None,
                auto_merge_result=None, failure=str(fail_file),
            ))
            q = json.loads((state / "queue.json").read_text(encoding="utf-8"))
            self.assertEqual(q["tasks"][0]["status"], "PROVIDER_COOLDOWN")
            self.assertEqual(q["tasks"][0]["resumable_stage"], "generation")

            loaded = worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-gen-1"}, base_sha="c" * 40, policy=policy
            )
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["stage"], "generation")
            self.assertIn("repeated tensor allocation", loaded["analysis"])
            # Base SHA mismatch must fail closed.
            self.assertIsNone(worker.load_validated_stage_checkpoint(
                state, {"task_id": "task-gen-1"}, base_sha="d" * 40, policy=policy
            ))

    def test_pipeline_defers_after_analysis_and_skips_analysis_on_generation_resume(self):
        from types import SimpleNamespace
        from vincent.external_coding.pipeline import ExternalCodingPipeline

        calls = []

        class FakeClient:
            def complete_role(self, role, messages, deadline=None, **kwargs):
                calls.append(("llm", role))
                if role == "reasoning":
                    return SimpleNamespace(text="Bottleneck: O(n^2) loop.", model="deepseek-v4.1-flash", requests=1, prompt_tokens=10, completion_tokens=5)
                if role == "coding":
                    return SimpleNamespace(
                        text="diff --git a/vincent/x.py b/vincent/x.py\n--- a/vincent/x.py\n+++ b/vincent/x.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
                        model="deepseek-v4.1-flash", requests=1, prompt_tokens=10, completion_tokens=5,
                    )
                if role == "verification":
                    return SimpleNamespace(
                        text='{"verdict": "PASS", "summary": "safe"}',
                        model="deepseek-v4.1-flash", requests=1, prompt_tokens=10, completion_tokens=5,
                    )
                raise AssertionError(role)

        pipe = ExternalCodingPipeline(FakeClient())
        pipe.propose(
            task_id="t-defer",
            task="Optimize x",
            context="x = 1\n",
            base_sha="a" * 40,
            editable_paths=["vincent/x.py"],
            fingerprint="f" * 64,
            static_validate=lambda _p, _a: None,
            after_analysis=lambda txt: calls.append(("after_analysis", len(txt))),
        )
        self.assertEqual([c[0] for c in calls], ["llm", "after_analysis", "llm", "llm"])
        self.assertEqual(calls[0][1], "reasoning")

        # Now resume from stage='generation': reasoning MUST be skipped.
        calls.clear()
        pipe.propose(
            task_id="t-defer",
            task="Optimize x",
            context="x = 1\n",
            base_sha="a" * 40,
            editable_paths=["vincent/x.py"],
            fingerprint="f" * 64,
            static_validate=lambda _p, _a: None,
            resume_stage={"stage": "generation", "analysis": "Cached analysis.", "models": {}, "usage": {}},
            after_analysis=lambda txt: calls.append(("after_analysis", txt)),
        )
        self.assertEqual(calls, [("after_analysis", "Cached analysis."), ("llm", "coding"), ("llm", "verification")])

    def test_openrouter_fallback_disables_continuations_and_inferaft_default_pacing(self):
        from vincent.external_coding.inferaft import InferaftClient
        from vincent.external_coding.providers import FreeOpenAICompatClient

        with mock.patch.dict("os.environ", {}, clear=False):
            inf = InferaftClient(api_key="test-key")
            self.assertEqual(inf.min_request_interval_seconds, 12.0)

        fb = FreeOpenAICompatClient(
            provider_name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="test-key",
            model="qwen/qwen3-coder:free",
            context_window=64000,
            max_output_tokens=8192,
            verified_free=True,
        )
        self.assertEqual(fb.min_request_interval_seconds, 4.0)
        captured = {}
        with mock.patch.object(InferaftClient, "complete", lambda _self, _m, _msgs, **kw: captured.update(kw)):
            fb.complete("qwen/qwen3-coder:free", [{"role": "user", "content": "hi"}])
        self.assertIs(captured.get("allow_continuations"), False)


if __name__ == "__main__":
    unittest.main()

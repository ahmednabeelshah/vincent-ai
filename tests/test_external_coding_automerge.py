"""Tests for controlled auto-merge, rollback, hardened quota ledger, and weakness discovery."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vincent.external_coding import automerge, discovery, standing
from vincent.external_coding.client import CodingEngineError, ConfigurationError, QuotaExceededError
from vincent.external_coding.providers import build_default_coding_client
from vincent.external_coding.quota import DailyTokenLedger


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=True)
    return proc.stdout.strip()


class TestVerifiedFreeProviders(unittest.TestCase):
    def test_disables_unverified_fallbacks_by_default(self):
        client = build_default_coding_client(
            environ={
                "INFERAFT_API_KEY": "inf-test",
                "GEMINI_API_KEY": "gem-test",
                "GROQ_API_KEY": "grq-test",
                "DATABRICKS_TOKEN": "dapi-test",
                "OPENROUTER_API_KEY": "or-test",
                "VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED": "false",
            },
        )
        names = [getattr(p, "provider_name", "databricks") for p in client.providers]
        self.assertEqual(names, ["inferaft", "openrouter"])

    def test_refuses_when_only_unverified_providers_present(self):
        with self.assertRaises(ConfigurationError):
            build_default_coding_client(
                environ={
                    "GEMINI_API_KEY": "gem-test",
                    "GROQ_API_KEY": "grq-test",
                    "DATABRICKS_TOKEN": "dapi-test",
                    "VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED": "False",
                },
            )


class TestHardenedQuotaLedger(unittest.TestCase):
    def test_concurrent_cross_run_merge_sums_distinct_runs_and_is_idempotent(self):
        fixed_now = 1798120000.0  # 2026-12-24 UTC
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            run_a = Path(tmp) / "run_a"
            run_b = Path(tmp) / "run_b"

            l_base = DailyTokenLedger(base, clock=lambda: fixed_now)
            r0 = l_base.reserve(1000, run_id="seed")
            l_base.reconcile(r0, prompt_tokens=600, completion_tokens=400)
            seed_data = (base / "inferaft-quota.json").read_text(encoding="utf-8")

            run_a.mkdir(); run_b.mkdir()
            (run_a / "inferaft-quota.json").write_text(seed_data, encoding="utf-8")
            (run_b / "inferaft-quota.json").write_text(seed_data, encoding="utf-8")

            la = DailyTokenLedger(run_a, clock=lambda: fixed_now)
            ra = la.reserve(500, run_id="run-A")
            la.reconcile(ra, prompt_tokens=300, completion_tokens=200)

            lb = DailyTokenLedger(run_b, clock=lambda: fixed_now)
            rb = lb.reserve(600, run_id="run-B")
            lb.reconcile(rb, prompt_tokens=400, completion_tokens=200)

            # Merge run A then run B into base: exact sum must be 1000 + 500 + 600 = 2100.
            snap_a = json.loads((run_a / "inferaft-quota.json").read_text(encoding="utf-8"))
            snap_b = json.loads((run_b / "inferaft-quota.json").read_text(encoding="utf-8"))
            l_base.merge_snapshot(snap_a)
            res = l_base.merge_snapshot(snap_b)
            self.assertEqual(res["vincent_used_tokens"], 2100)
            self.assertEqual(res["request_count"], 3)

            # Re-merging run B must be idempotent (still 2100).
            res2 = l_base.merge_snapshot(snap_b)
            self.assertEqual(res2["vincent_used_tokens"], 2100)
            self.assertEqual(res2["request_count"], 3)

    def test_v1_schema_upgrades_cleanly_to_v2(self):
        fixed_now = 1798120000.0
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "inferaft-quota.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "provider": "inferaft",
                    "date_utc": "2026-12-24",
                    "reset_at_epoch": 1798156800,
                    "vincent_used_tokens": 1234,
                    "vincent_prompt_tokens": 1000,
                    "vincent_completion_tokens": 234,
                    "external_used_tokens": 0,
                    "expired_uncertain_tokens": 0,
                    "request_count": 2,
                    "billing_blocked": False,
                    "telemetry": None,
                    "reservations": {},
                }),
                encoding="utf-8",
            )
            ledger = DailyTokenLedger(state, clock=lambda: fixed_now)
            r = ledger.reserve(200, run_id="run-v2")
            snap = ledger.reconcile(r, prompt_tokens=100, completion_tokens=100)
            self.assertEqual(snap["vincent_used_tokens"], 1434)
            persisted = json.loads((state / "inferaft-quota.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["schema_version"], 2)
            self.assertEqual(persisted["base_used_tokens"], 1234)

    def test_ensure_safe_to_claim_fails_closed_on_corrupt_and_billing_block(self):
        fixed_now = 1798120000.0
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "inferaft-quota.json").write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(QuotaExceededError) as ctx:
                DailyTokenLedger(state, clock=lambda: fixed_now).ensure_safe_to_claim()
            self.assertEqual(ctx.exception.code, "QUOTA_STATE_UNAVAILABLE")

        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyTokenLedger(Path(tmp), clock=lambda: fixed_now)
            ledger.record_billing_block()
            with self.assertRaises(QuotaExceededError) as ctx:
                ledger.ensure_safe_to_claim()
            self.assertEqual(ctx.exception.code, "BILLING_REQUIRED")


class TestAutomergeGuardsAndRollback(unittest.TestCase):
    def test_protected_and_low_risk_paths(self):
        for p in (
            ".github/workflows/vincent-autonomous-controller.yml",
            "vincent/external_coding/automerge.py",
            "vincent/external_coding/quota.py",
            "vincent/security/guards.py",
            "vincent/checkpoint_sync.py",
            "vincent/native_expansion.py",
            "vincent/progressive_unfreeze.py",
            "vincent/neural_fusion/bridge_fold.py",
            "tests/test_x.py",
            "AGENTS.md",
            "vercel.json",
            "owner-policy.json",
            "weights/model.safetensors",
            "weights/native.pt",
        ):
            self.assertTrue(automerge.is_protected_path(p), f"Expected protected: {p}")
            self.assertFalse(automerge.is_low_risk_path(p), f"Expected not low-risk: {p}")
        self.assertTrue(automerge.is_low_risk_path("vincent/benchmarks/metrics.py"))
        self.assertTrue(automerge.is_low_risk_path("vincent/routing/routers.py"))

    def test_acceptance_test_validator(self):
        good = "from vincent.benchmarks.metrics import logsumexp\ndef test_inf():\n    assert logsumexp([1.0]) == 1.0\n"
        sha = automerge.validate_acceptance_test_source(good, ["vincent/benchmarks/metrics.py"])
        self.assertEqual(len(sha), 64)

        for bad in (
            "import subprocess\nfrom vincent.benchmarks.metrics import logsumexp\ndef test_x(): pass\n",
            "from vincent.benchmarks.metrics import logsumexp\ndef test_x(): eval('1')\n",
            "def test_no_import(): assert True\n",
            "from vincent.benchmarks.metrics import logsumexp\nx = 1\n",
        ):
            with self.assertRaises(CodingEngineError):
                automerge.validate_acceptance_test_source(bad, ["vincent/benchmarks/metrics.py"])

    def test_evaluate_automerge_eligibility_fail_closed(self):
        base_cand = {
            "task_id": "t1",
            "fingerprint": "a" * 64,
            "patch_sha256": "b" * 64,
            "base_sha": "c" * 40,
            "status": "AWAITING_ISOLATED_TEST",
            "review_verdict": "PASS",
            "changed_paths": ["vincent/benchmarks/metrics.py"],
        }
        base_res = {
            "task_id": "t1",
            "fingerprint": "a" * 64,
            "patch_sha256": "b" * 64,
            "base_sha": "c" * 40,
            "passed": True,
            "changed_paths": ["vincent/benchmarks/metrics.py"],
            "test": {"returncode": 0, "os_isolation": "docker-network-none-read-only"},
            "acceptance_test_receipt": {
                "acceptance_test_sha256": "d" * 64,
                "blind_to_candidate": True,
                "baseline_passed": False,
                "baseline_returncode": 1,
                "candidate_passed": True,
                "candidate_returncode": 0,
                "os_isolation": "docker-network-none-read-only",
            },
        }
        policy = {"enabled": True, "owner_authorized": True, "auto_merge_low_risk": True, "max_patch_lines": 50}
        quota = {"billing_blocked": False, "quota_basis": "LOCAL_ACCOUNTING"}

        ok = automerge.evaluate_automerge_eligibility(
            base_cand, base_res, policy, quota, patch_text="--- a\n+++ b\n+x = 1\n"
        )
        self.assertTrue(ok["eligible"])
        self.assertTrue(str(ok["improvement_evidence"]).startswith("INDEPENDENT_ACCEPTANCE_FIXED:"))

        # Deny protected path even when all tests pass.
        prot = dict(base_cand, changed_paths=["vincent/external_coding/quota.py"])
        prot_res = dict(base_res, changed_paths=["vincent/external_coding/quota.py"])
        self.assertFalse(automerge.evaluate_automerge_eligibility(prot, prot_res, policy, quota)["eligible"])

        # Deny missing OS isolation.
        no_iso = json.loads(json.dumps(base_res))
        no_iso["test"]["os_isolation"] = "local-subprocess"
        self.assertFalse(automerge.evaluate_automerge_eligibility(base_cand, no_iso, policy, quota)["eligible"])

        # Deny billing block.
        self.assertFalse(
            automerge.evaluate_automerge_eligibility(
                base_cand, base_res, policy, {"billing_blocked": True, "quota_basis": "BILLING_BLOCKED"}
            )["eligible"]
        )

    def test_auto_merge_and_rollback_in_git_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "user.email", "test@example.com")
            target = repo / "vincent" / "pkg" / "mod.py"
            target.parent.mkdir(parents=True)
            target.write_text("def f(x):\n    return x\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")
            base_sha = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "-b", "cand-branch")
            target.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "cand")
            cand_sha = _git(repo, "rev-parse", "HEAD")
            _git(repo, "checkout", "main")

            cand = {
                "task_id": "t-merge",
                "fingerprint": "a" * 64,
                "patch_sha256": "b" * 64,
                "base_sha": base_sha,
                "status": "AWAITING_ISOLATED_TEST",
                "review_verdict": "PASS",
                "changed_paths": ["vincent/pkg/mod.py"],
                "primary_provider": "inferaft",
            }
            res = {
                "task_id": "t-merge",
                "fingerprint": "a" * 64,
                "patch_sha256": "b" * 64,
                "base_sha": base_sha,
                "passed": True,
                "changed_paths": ["vincent/pkg/mod.py"],
                "test": {"returncode": 0, "os_isolation": "docker-network-none-read-only"},
                "research_experiment": {"passed": True, "verdict": "REPRODUCIBLE_REGRESSION_FIXED"},
            }
            pub = {"status": "TESTED_CANDIDATE_PUSHED", "branch": "cand-branch", "commit_sha": cand_sha}
            policy = {"enabled": True, "owner_authorized": True, "auto_merge_low_risk": True}
            quota = {"billing_blocked": False, "quota_basis": "LOCAL_ACCOUNTING"}

            merged = automerge.attempt_auto_merge(
                repo, cand, res, pub, policy, quota, push=False, require_os_isolation=True
            )
            self.assertEqual(merged["status"], "AUTO_MERGED")
            self.assertIn("return x + 1", target.read_text(encoding="utf-8"))

            # Previously rolled back patch is refused.
            blocked = automerge.attempt_auto_merge(
                repo, cand, res, pub, policy, quota, blocked_patches=["b" * 64], push=False
            )
            self.assertEqual(blocked["status"], "NOT_ELIGIBLE")

            rb = automerge.rollback_commit(repo, merged["merge_commit"], reason="regression", push=False)
            self.assertEqual(rb["status"], "AUTO_ROLLED_BACK")
            self.assertEqual(target.read_text(encoding="utf-8"), "def f(x):\n    return x\n")


class TestWeaknessDiscoveryAndStandingV3(unittest.TestCase):
    def test_scan_weaknesses_detects_real_defects(self):
        src = (
            "def f(a=[]):\n"
            "    try:\n"
            "        if a == float('nan'):\n"
            "            assert a\n"
            "    except:\n"
            "        pass\n"
        )
        findings = discovery.scan_weaknesses(src, ast.parse(src), "vincent/demo.py")
        kinds = {f["kind"] for f in findings}
        self.assertTrue({"mutable_default_arg", "bare_except", "except_pass", "nan_equality", "assert_in_prod"}.issubset(kinds))

    def test_standing_v3_ignores_legacy_databricks_holds_and_rejects_unverified_models(self):
        self.assertFalse(standing._is_admitted_model("gemini-2.5-flash"))
        self.assertFalse(standing._is_admitted_model("llama-3.3-70b-versatile"))
        self.assertTrue(standing._is_admitted_model("deepseek-v4.1-flash"))
        self.assertTrue(standing._is_admitted_model("qwen/qwen3-coder:free"))

        policy = standing.validate_policy({
            "schema_version": 3,
            "policy_id": "vincent-external-research-20261224-v2-deepseek",
            "enabled": True,
            "owner_authorized": True,
            "billing_status": "VERIFIED_FREE",
            "cost_risk_accepted": True,
            "validation_task_id": "inferaft-live-clamp-001",
            "discovery_scope": "public-research-python",
            "auto_merge_low_risk": True,
            "max_patch_lines": 200,
            "ignore_legacy_databricks_holds": True,
        })
        queue = {
            "tasks": [
                {
                    "task_id": "auto-research-old",
                    "status": "PROVIDER_HOLD",
                    "last_error_code": "TRANSPORT_ERROR",
                    "owner_authorization": {
                        "standing_policy_id": standing.POLICY_ID,
                        "billing_status": "UNVERIFIED",
                    },
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            status = standing.standing_status(Path(tmp), queue, {"entries": {}}, policy)
            self.assertEqual(status, "PENDING_LIVE_VALIDATION")

            # A new VERIFIED_FREE hold MUST still block immediately.
            queue["tasks"].append({
                "task_id": "auto-research-new",
                "status": "PROVIDER_HOLD",
                "last_error_code": "QUOTA_STATE_UNAVAILABLE",
                "owner_authorization": {
                    "standing_policy_id": policy["policy_id"],
                    "billing_status": "VERIFIED_FREE",
                },
            })
            self.assertEqual(
                standing.standing_status(Path(tmp), queue, {"entries": {}}, policy),
                "PROVIDER_OR_SECURITY_HOLD",
            )


if __name__ == "__main__":
    unittest.main()

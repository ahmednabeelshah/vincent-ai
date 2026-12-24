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


if __name__ == "__main__":
    unittest.main()

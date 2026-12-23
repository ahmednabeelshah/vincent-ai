import json, subprocess, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from research.controller.consumer import consumer_bridge as m

def result(batch=1, unit_class=0):
    r = {"batch": batch, "units_run": 1, "records_total": 4, "halted": 0,
         "blocked_chain": 0, "blocked_noise": 0, "noise_verdict": 1,
         "fold_verdict": 0, "work_remaining": 1,
         "u0_kind": 2, "u0_seed": 0, "u0_control": 1, "u0_class": unit_class,
         "u0_attempts": 1, "u0_step": 250, "u0_step_seconds": 7.2, "u0_elapsed_s": 2000.0}
    return {"status": "RESEARCH_CONTROLLER_CPU_V1_COMPLETE", "execution_device": "cpu",
            "quality_claim_allowed": False, "promotion_allowed": False,
            "quality_gate": {"status": "RESEARCH_CONTROLLER_CPU_V1_COMPLETE", "result": r}}

class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "research" / "controller"
        (self.root / "results").mkdir(parents=True)
        self.cfg = {"schema": 1, "batch": 1, "run_id": 715219516282053, "job_id": 791539388474967,
                    "task_run_id": 886977148969384, "source_commit": "a" * 40}
        self.watcher = {"schema": 1, "run_id": self.cfg["run_id"], "job_id": self.cfg["job_id"],
                        "task_run_id": self.cfg["task_run_id"], "source_commit": self.cfg["source_commit"],
                        "status": "PUBLISHED", "life_cycle_state": "TERMINATED", "result_state": "SUCCESS",
                        "result_path": "research/controller/results/1_715219516282053.json"}
        (self.root / "ACTIVE_RUN.json").write_text(json.dumps(self.cfg))
        (self.root / "WATCHER_STATE.json").write_text(json.dumps(self.watcher))
        (self.root / "results" / "1_715219516282053.json").write_text(json.dumps(result()))
        self.git = lambda args: "blob-sha" if args[0] == "rev-parse" else ""

    def tearDown(self): self.tmp.cleanup()


    def test_stale_event_rejected_when_newer_batch_is_present(self):
        newer = result(batch=2)
        (self.root / "results" / "2_715219516282054.json").write_text(json.dumps(newer))
        with self.assertRaises(ValueError):
            m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)


    def test_publication_must_bind_watcher_and_active_run_blobs(self):
        def mismatch(args):
            if args[0] == "rev-parse" and args[1].startswith("HEAD:research/controller/WATCHER_STATE.json"):
                return "different-blob"
            return "blob-sha" if args[0] == "rev-parse" else ""
        with self.assertRaises(ValueError):
            m.validate_publication("b" * 40, ["research/controller/results/1_715219516282053.json",
                "research/controller/WATCHER_STATE.json", "research/controller/ACTIVE_RUN.json"], mismatch)


    def test_schema_two_future_run_receipt_is_accepted(self):
        self.cfg.update(schema=2, task_key="vincent", source_branch="research/cpu-bridge-folding-20261223",
                        monitor_future_runs=True)
        self.watcher.update(schema=2, batch=1, task_key="vincent",
                            source_branch="research/cpu-bridge-folding-20261223")
        (self.root / "ACTIVE_RUN.json").write_text(json.dumps(self.cfg))
        (self.root / "WATCHER_STATE.json").write_text(json.dumps(self.watcher))
        ev = m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)
        self.assertEqual(ev["task_key"], "vincent")
        self.assertEqual(ev["source_branch"], "research/cpu-bridge-folding-20261223")

    def test_schema_two_future_run_receipt_rejects_task_or_branch_mismatch(self):
        self.cfg.update(schema=2, task_key="vincent", source_branch="research/cpu-bridge-folding-20261223",
                        monitor_future_runs=True)
        self.watcher.update(schema=2, batch=1, task_key="other",
                            source_branch="research/cpu-bridge-folding-20261223")
        (self.root / "ACTIVE_RUN.json").write_text(json.dumps(self.cfg))
        (self.root / "WATCHER_STATE.json").write_text(json.dumps(self.watcher))
        with self.assertRaises(ValueError):
            m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)

    def test_schema_two_requires_future_monitor_policy(self):
        self.cfg.update(schema=2, task_key="vincent", source_branch="research/cpu-bridge-folding-20261223",
                        monitor_future_runs=False)
        self.watcher.update(schema=2, batch=1, task_key="vincent",
                            source_branch="research/cpu-bridge-folding-20261223")
        (self.root / "ACTIVE_RUN.json").write_text(json.dumps(self.cfg))
        (self.root / "WATCHER_STATE.json").write_text(json.dumps(self.watcher))
        with self.assertRaises(ValueError):
            m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)

    def test_valid_event_binds_run_and_published_blob(self):
        ev = m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)
        self.assertEqual(ev["key"], "1_715219516282053")
        self.assertEqual(ev["source_commit"], "a" * 40)

    def test_duplicate_reservation_is_consumed_once(self):
        m.write_report(self.root, m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git))
        calls = []
        def prep(*args, **kwargs):
            calls.append(1)
            ledger_path = self.root / "CLAUDE_TRIGGER_STATE.json"
            if ledger_path.exists():
                return {"status": "SKIP", "reason": "event already reserved or consumed", "key": "batch:1_715219516282053"}
            ledger = {"schema": 1, "last_success_at": 0, "entries": {"batch:1_715219516282053": {"status": "dispatching"}}}
            ledger_path.write_text(json.dumps(ledger))
            return {"status": "RESERVED", "key": "batch:1_715219516282053"}
        with patch.object(m.trigger, "prepare", side_effect=prep):
            first = m.reserve(self.root, 1, self.cfg["run_id"], "b" * 40, git=self.git)
            second = m.reserve(self.root, 1, self.cfg["run_id"], "b" * 40, git=self.git)
        self.assertEqual(first["status"], "RESERVED")
        self.assertEqual(second["status"], "ALREADY_CONSUMED")
        self.assertEqual(len(calls), 2)

    def test_delayed_publication_is_replayable_and_does_not_write_state(self):
        def delayed(args): raise subprocess.CalledProcessError(1, args)
        with self.assertRaises(m.DelayedEvent):
            m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, delayed)
        self.assertFalse((self.root / "STATE.json").exists())

    def test_malformed_result_fails_closed(self):
        (self.root / "results" / "1_715219516282053.json").write_text('{"status":"COMPLETE"}')
        with self.assertRaises(ValueError): m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)
        self.assertFalse((self.root / "CLAUDE_TRIGGER_STATE.json").exists())

    def test_failed_databricks_run_never_reserves(self):
        self.watcher.update(status="FAILED", result_state="FAILED")
        (self.root / "WATCHER_STATE.json").write_text(json.dumps(self.watcher))
        with self.assertRaises(ValueError): m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)

    def test_checkpoint_integrity_class_must_be_ok(self):
        (self.root / "results" / "1_715219516282053.json").write_text(json.dumps(result(unit_class=4)))
        with self.assertRaises(ValueError): m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git)

    def test_already_consumed_ledger_entry_never_retriggers(self):
        m.write_report(self.root, m.validate_event(self.root, 1, self.cfg["run_id"], "b" * 40, self.git))
        (self.root / "CLAUDE_TRIGGER_STATE.json").write_text(json.dumps({"schema": 1, "last_success_at": 0,
            "entries": {"batch:1_715219516282053": {"status": "fired"}}}))
        with patch.object(m.trigger, "prepare", return_value={"status": "SKIP", "reason": "event already reserved or consumed"}):
            out = m.reserve(self.root, 1, self.cfg["run_id"], "b" * 40, git=self.git)
        self.assertEqual(out["status"], "ALREADY_CONSUMED")

    def test_partial_failure_reconciles_confirmed_session_without_api_retry(self):
        (self.root / "CLAUDE_TRIGGER_STATE.json").write_text(json.dumps({"schema": 1, "last_success_at": 0,
            "entries": {"batch:1_715219516282053": {"status": "dispatching"}}}))
        out = m.reconcile(self.root, "batch:1_715219516282053", "fired", "provider receipt ticket 12345",
                          session_id="session_abc123", session_url="https://claude.ai/code/session_abc123", now=1000)
        self.assertEqual(out["status"], "fired")
        ledger = json.loads((self.root / "CLAUDE_TRIGGER_STATE.json").read_text())
        self.assertEqual(ledger["entries"]["batch:1_715219516282053"]["session_id"], "session_abc123")
        self.assertEqual(ledger["last_success_at"], 1000)

    def test_partial_failure_not_fired_is_terminal_and_requires_new_approval(self):
        (self.root / "CLAUDE_TRIGGER_STATE.json").write_text(json.dumps({"schema": 1, "last_success_at": 0,
            "entries": {"batch:1_715219516282053": {"status": "unknown"}}}))
        out = m.reconcile(self.root, "batch:1_715219516282053", "not_fired", "provider audit confirms no session", now=1000)
        self.assertEqual(out["status"], "reconciled_not_fired")

if __name__ == "__main__": unittest.main()

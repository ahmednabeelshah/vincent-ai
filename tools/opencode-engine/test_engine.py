import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import benchmark
from models import CANDIDATES

from experiment import adjudicate, continuation, register
from notebook import render
from runner import check_patch, git, parse_events, public_context, work
from state import State
from vincent_profile import profile


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = State(self.root / "journal.sqlite")

    def test_dependency_priority_recovery_and_stale_finish(self):
        spec = {"tasks": [
            {"id": "plan", "role": "plan", "prompt": "Plan"},
            {"id": "review", "role": "verify", "needs": ["plan"], "priority": 9, "prompt": "Review"},
            {"id": "research", "role": "research", "priority": 4, "prompt": "Research"},
            {"id": "debug", "role": "debug", "prompt": "Debug"},
        ]}
        plan = self.state.add("a" * 40, spec)
        self.assertEqual(plan, self.state.add("a" * 40, spec))
        old = self.state.claim()
        with self.state.transaction():
            self.assertEqual(old["id"], "research")
            self.state.db.execute("UPDATE tasks SET deadline=? WHERE token=?", (int(time.time()), old["token"]))
        reopened = State(self.root / "journal.sqlite")
        task = reopened.claim()
        self.assertEqual((task["id"], task["attempts"]), ("research", 2))
        self.assertEqual(reopened.history(task)[0]["status"], "interrupted")
        self.assertFalse(self.state.finish(old, "done", {}))
        task2 = self.state.claim()
        self.assertEqual(task2["id"], "plan")
        self.assertIsNone(reopened.claim())
        self.assertTrue(self.state.finish(task2, "done", {"summary": "complete"}))
        self.assertEqual(reopened.claim()["id"], "review")

    def test_planner_expands_bounded_scoped_graph_atomically(self):
        self.state.add("a" * 40, {"tasks": [
            {"id": "plan", "role": "plan", "prompt": "Decompose", "paths": ["a.py"], "expand": True},
        ]})
        task = self.state.claim()
        children = [
            {"id": "inspect", "role": "research", "prompt": "Inspect", "paths": ["a.py"]},
            {"id": "review", "role": "verify", "prompt": "Check", "needs": ["inspect"]},
        ]
        with self.assertRaises(ValueError):
            self.state.finish(task, "done", {}, children=[children[0] | {"paths": ["b.py"]}])
        self.assertEqual(len(self.state.handoff()), 1)
        self.assertTrue(self.state.finish(task, "done", {}, children=children))
        self.assertEqual(self.state.claim()["id"], "plan-inspect")
        self.assertIsNone(self.state.claim())

    def test_failure_blocks_dependents_and_leaves_other_work(self):
        self.state.add("a" * 40, {"tasks": [
            {"id": "a", "role": "plan", "prompt": "plan"},
            {"id": "b", "role": "code", "prompt": "implement", "needs": ["a"]},
            {"id": "c", "role": "verify", "prompt": "check", "needs": ["b"]},
            {"id": "d", "role": "research", "prompt": "independent"},
        ]})
        for _ in range(3):
            self.state.finish(self.state.claim(), "retry", {"error": "bounded"})
        self.assertEqual(self.state.claim()["id"], "d")
        self.assertEqual([r["status"] for r in self.state.handoff()],
                         ["failed", "blocked", "blocked", "running"])

    def test_provider_budget_hold_preserves_queued_attempts(self):
        self.state.add("a" * 40, {"tasks": [{"id": "a", "role": "plan", "prompt": "plan"}]})
        self.state.cooldown("*", 120)
        self.assertIsNone(self.state.claim())
        self.assertEqual(self.state.handoff()[0]["attempts"], 0)

    def test_worker_rotates_after_shared_cooldown_and_preserves_429_receipt(self):
        self.state.add("a" * 40, {"tasks": [{"id": "a", "role": "plan", "prompt": "plan"}]})
        limited = {"error": "rate_limit", "retry_after_s": 240, "session": "ses_429"}
        result = '{"summary":"verified","findings":[],"patches":[]}'
        with patch("runner.discover", return_value=CANDIDATES), patch("state.time.time", return_value=1000):
            with patch("runner.invoke", return_value=("", limited.copy())) as invoke:
                self.assertTrue(work(self.state, self.root, "opencode", self.root / "runs"))
                self.assertEqual(invoke.call_args.args[2], CANDIDATES[0])
                self.assertFalse(work(self.state, self.root, "opencode", self.root / "runs"))
                self.assertEqual(invoke.call_count, 1)
        reopened = State(self.root / "journal.sqlite")
        with patch("runner.discover", return_value=CANDIDATES), patch("state.time.time", return_value=1240):
            with patch("runner.invoke", return_value=(result, {"error": None, "session": "ses_ok"})) as invoke:
                self.assertTrue(work(reopened, self.root, "opencode", self.root / "runs"))
                self.assertEqual(invoke.call_args.args[2], CANDIDATES[1])
        self.assertEqual(reopened.handoff()[0]["status"], "done")
        self.assertEqual(reopened.db.execute("SELECT model FROM attempts ORDER BY number").fetchall()[0][0], CANDIDATES[0])

    def test_benchmark_restarts_429_pair_on_same_free_alternate(self):
        waits = []
        calls = []

        def invoke(_binary, _directory, model, _prompt, _role, *, baseline, timeout):
            calls.append((model, baseline))
            error = "rate_limit" if calls == [(model, True), (model, False)] else None
            return "a.py b.py api.py STORE", {"error": error, "retry_after_s": 180}

        with patch.object(benchmark, "CASES", benchmark.CASES[:1]), patch.object(benchmark, "discover", return_value=CANDIDATES):
            with patch.object(benchmark, "invoke", side_effect=invoke):
                result = benchmark.compare("opencode", clock=lambda: sum(waits), sleep=waits.append)
        self.assertEqual(waits, [180])
        self.assertEqual(calls, [(model, flag) for model in CANDIDATES[:2] for flag in (True, False)])
        self.assertEqual(result["pairs"], [{"case": "repository_change", "model": CANDIDATES[1],
                                            "standard": 2, "enhanced": 3}])

    def test_benchmark_hard_quota_holds_without_switching(self):
        with patch.object(benchmark, "discover", return_value=CANDIDATES), patch.object(benchmark, "invoke",
                   return_value=("", {"error": "free_quota_exhausted"})) as invoke:
            result = benchmark.compare("opencode", sleep=self.fail)
        self.assertEqual(result["status"], "HOLD_FREE_QUOTA_EXHAUSTED")
        self.assertEqual(result["pairs"], [])
        self.assertEqual(invoke.call_count, 1)

    def test_recall_preserves_negative_evidence(self):
        receipt = {"source": "https://github.com/org/repo/actions/runs/1",
                   "outcome": "rejected", "finding": "Routing control matched candidate"}
        self.state.remember("a" * 40, "routing gradient", receipt)
        result = self.state.recall("a" * 40, "review routing")
        self.assertEqual(json.loads(result[0]["receipt"]), receipt)
        self.assertEqual(self.state.recall("a" * 40, "review tokenizer"), [])

    def test_patch_isolation_and_path_enforcement(self):
        repo = self.root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / "a.py").write_text("a = 1\n")
        (repo / "b.py").write_text("b = 1\n")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.test", "commit", "-qm", "fixture"], check=True)
        good = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
        self.assertEqual(check_patch(repo, "HEAD", good, ["a.py"])["paths"], ["a.py"])
        self.assertEqual(public_context(repo, "HEAD", ["a.py"]), {"a.py": "a = 1\n"})
        self.assertEqual((repo / "a.py").read_text(), "a = 1\n")
        self.assertEqual(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"]), b"")
        with self.assertRaises(ValueError):
            check_patch(repo, "HEAD", good, ["b.py"])
        commit = git(repo, "rev-parse", "HEAD").decode().strip()
        spec = {"driver": "a.py", "protocol": "c" * 64, "parent_path": "/Volumes/c/s/parent/base",
                "parent_manifest": "b" * 64, "output_checkpoint": "/Volumes/c/s/output/next",
                "start_step": 0, "end_step": 4, "deadline_seconds": 30}
        source = render(repo, commit, spec)
        self.assertTrue(source.startswith("# Databricks notebook source\n"))
        compile(source, "<notebook fixture>", "exec")
        with self.assertRaises(ValueError):
            render(repo, commit, spec | {"output_checkpoint": "/Volumes/c/s/parent/other"})

    def test_profile_and_cli_usage_events(self):
        config = profile(automated=True)
        self.assertFalse(config["automations"])
        self.assertEqual(config["permissions"], [{"action": "*", "resource": "*", "effect": "deny"}])
        events = [
            {"type": "text", "sessionID": "ses_test", "part": {"text": "result"}},
            {"type": "step_finish", "part": {"tokens": {"input": 2, "output": 1, "cache": {"read": 4}}}},
        ]
        result = parse_events("\n".join(map(json.dumps, events)))
        self.assertEqual((result[0], result[2]["cache_read"], result[3]), ("result", 4, "ses_test"))
        with self.assertRaises(ValueError):
            parse_events('{"type":"step_finish","part":{"cost":0.01}}')

    def test_matched_preregistration_and_continuation(self):
        spec = {"topic": "routing", "hypothesis": "Routing improves held-out outcomes",
                "literature": ["https://example.test/source"], "commit": "a" * 40,
                "protocol": "Matched fixture", "seeds": [1, 2, 3], "budget": 10,
                "minimum_gain": 0.05, "maximum_regression": 0.02,
                "metric": "exact match", "retention_metric": "old panel"}
        identifier = register(self.state, spec)
        rows = [
            {"seed": seed, "arm": arm, "budget": 10, "integrity": True,
             "primary": 0.5 if arm == "control" else 0.6, "retention": 0.8,
             "source": "https://github.com/org/repo/actions/runs/1"}
            for seed in (1, 2, 3) for arm in ("control", "candidate")
        ]
        self.assertEqual(adjudicate(self.state, identifier, spec, rows[:2])["decision"], "incomplete")
        self.assertEqual(adjudicate(self.state, identifier, spec, rows)["decision"],
                         "criteria_met_pending_independent_evidence_review")
        with self.assertRaises(ValueError):
            adjudicate(self.state, identifier, spec | {"budget": 2}, rows)
        previous = {"terminal": "SUCCESS", "validation": "PASS", "output_manifest": "a" * 64,
                    "end_step": 10, "protocol": "p", "output_namespace": "old"}
        proposal = {"parent_manifest": "a" * 64, "start_step": 10, "end_step": 20, "step_budget": 10,
                    "protocol": "p", "output_namespace": "new"}
        self.assertEqual(continuation(previous, proposal), "REVIEW_EXACT_CONTINUATION")
        self.assertEqual(continuation(previous, proposal | {"output_namespace": "old"}), "HOLD")


if __name__ == "__main__":
    unittest.main()

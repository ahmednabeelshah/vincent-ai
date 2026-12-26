import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vincent.optimization_engine import c_eval
from vincent.optimization_engine import native_frontier as n


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.p = Path(self.t.name)
        self.q = n.NativeQueue(self.p / "state.db", "identity")
        self.c = dict(lr=0.0001, steps=8, scope="head", seed=1)

    def test_duplicate_and_persistence(self):
        k = self.q.submit(self.c, "external")
        self.assertEqual(k, self.q.submit(self.c, "other AI"))
        self.assertEqual(self.q.claim()[0], k)
        self.assertIsNone(self.q.claim())
        self.q.finish(k, {"status": "REJECTED"})
        self.assertEqual(n.NativeQueue(self.p / "state.db", "identity").summary(), {"REJECTED": 1})

    def test_replenishment(self):
        self.assertEqual(self.q.replenish(7), 7)
        self.assertEqual(self.q.replenish(5), 5)
        self.assertEqual(self.q.summary(), {"PENDING": 12})

    def test_no_double_claim(self):
        self.q.submit(self.c, "external")
        q2 = n.NativeQueue(self.p / "state.db", "identity")
        self.assertIsNotNone(self.q.claim())
        self.assertIsNone(q2.claim())

    def test_missing_model_holds(self):
        self.q.submit(self.c, "external")
        with patch.object(n, "native_trial", side_effect=FileNotFoundError):
            out = n.cycle(self.q, self.p, "missing", {}, seconds=1)
        self.assertEqual(out["completed"], 0)
        self.assertEqual(out["summary"], {"HOLD": 1})

    def test_bad_config(self):
        for c in (
            dict(self.c, steps=0),
            dict(self.c, scope="arbitrary"),
            dict(self.c, lr=float("nan")),
            dict(self.c, seed=True),
            dict(self.c, method="unknown_method"),
            dict(self.c, track="unknown_track"),
        ):
            with self.assertRaises(ValueError):
                self.q.submit(c, "external")

    def test_panel_pin_and_overlap(self):
        path = self.p / "panels.json"
        path.write_text(json.dumps(dict(train=[[1, 2]], development=[[2, 3]], retention=[[3, 4]], independent=[[4, 5]])))
        self.assertEqual(len(n.load_panels(path, n.file_digest(path))), 4)
        with self.assertRaises(ValueError):
            n.load_panels(path, "wrong")
        path.write_text(json.dumps(dict(train=[[1, 2]], development=[[1, 2]], retention=[[3, 4]], independent=[[4, 5]])))
        with self.assertRaises(ValueError):
            n.load_panels(path, n.file_digest(path))

    def test_readiness_requires_replicated_native_evidence(self):
        for seed in range(5):
            cfg = dict(self.c, seed=seed)
            k = self.q.submit(cfg, "external")
            self.assertEqual(self.q.claim()[0], k)
            self.q.finish(k, {
                "status": "PASS",
                "actual_model": True,
                "completed_updates": 8,
                "forgetting_count": 0,
                "dev_accuracy_delta": 0.05 + seed * 0.005,
            })
        rd = self.q.readiness(self.c, require_positive_ci=True)
        self.assertEqual(rd["status"], "READY_FOR_INDEPENDENT_VALIDATION")
        self.assertGreater(rd["ci95_low"], 0.0)
        self.assertFalse(rd["promotion_allowed"])

        # Free compute unavailable must hold readiness.
        self.assertEqual(self.q.readiness(self.c, free_cpu_available=False)["status"], "HOLD")

        k = self.q.submit(dict(self.c, seed=99), "external")
        self.q.claim()
        self.q.finish(k, {"status": "REJECTED", "actual_model": True, "completed_updates": 8, "forgetting_count": 1})
        self.assertEqual(self.q.readiness(self.c)["status"], "HOLD")

    def test_million_scale_space_and_uniqueness(self):
        self.assertGreaterEqual(n.MILLION_SCALE_SPACE_SIZE, 1_000_000)
        sample_indices = [0, 1, 61, 1024, 500_000, 1_000_000, n.MILLION_SCALE_SPACE_SIZE - 1]
        decoded = [json.dumps(n.decode_hypothesis_index(i), sort_keys=True) for i in sample_indices]
        self.assertEqual(len(set(decoded)), len(sample_indices))
        for i in sample_indices:
            n.validate_config(n.decode_hypothesis_index(i))

    def test_bulk_submission_and_dedup(self):
        items = [
            {"config": dict(self.c, seed=10, method="nullspace", track="reasoning"), "source": "claude"},
            {"config": dict(self.c, seed=10, method="nullspace", track="reasoning"), "source": "chatgpt"},
            {"config": dict(self.c, seed=11, method="combo", track="adaptive_fusion"), "source": "gemini"},
            {"config": dict(self.c, lr=-1.0), "source": "bad-ai"},
        ]
        res = self.q.submit_bulk(items)
        self.assertEqual(res["submitted"], 4)
        self.assertEqual(res["inserted"], 2)
        self.assertEqual(res["duplicates"], 1)
        self.assertEqual(res["rejected"], 1)

    def test_lease_recovery(self):
        k = self.q.submit(self.c, "external")
        claimed = self.q.claim(worker_id="dead-worker", lease_seconds=0.01)
        self.assertEqual(claimed[0], k)
        self.assertIsNone(self.q.claim())
        recovered = self.q.recover_expired_leases(now=10**12)
        self.assertEqual(recovered, 1)
        reclaimed = self.q.claim(worker_id="live-worker", lease_seconds=60.0)
        self.assertEqual(reclaimed[0], k)

    def test_feedback_replenishment_and_memory_separation(self):
        k_pass = self.q.submit(dict(self.c, seed=1, method="baseline"), "seed")
        self.q.claim()
        self.q.finish(k_pass, {"status": "PASS", "actual_model": True, "completed_updates": 8, "forgetting_count": 0})

        k_rej = self.q.submit(dict(self.c, seed=2, method="baseline", steps=16), "seed")
        self.q.claim()
        self.q.finish(k_rej, {"status": "REJECTED", "actual_model": True, "completed_updates": 16, "forgetting_count": 2})

        k_inc = self.q.submit(dict(self.c, seed=3, method="symmetry_ssl", steps=16), "seed")
        self.q.claim()
        self.q.finish(k_inc, {"status": "INCONCLUSIVE", "actual_model": True, "completed_updates": 16, "forgetting_count": 0})

        mem = self.q.memory_summary()
        self.assertEqual(mem["learning_type"], "research_memory")
        self.assertFalse(mem["is_neural_learning"])
        self.assertEqual(mem["separate_neural_training_runs"], 0)
        self.assertEqual(mem["memory_outcomes"], {"INCONCLUSIVE": 1, "PASS": 1, "REJECTED": 1})

        added = self.q.replenish(10)
        self.assertEqual(added, 10)
        sources = {
            r[0]
            for r in self.q.db.execute("SELECT source FROM trials WHERE status='PENDING'").fetchall()
        }
        self.assertIn("internal-exploit-pass", sources)
        self.assertIn("internal-repair-forgetting", sources)
        self.assertIn("internal-resolve-inconclusive", sources)

    def test_databricks_job_spec_is_declarative(self):
        spec = n.build_databricks_job_spec(
            manifest_sha="a" * 64,
            panels_path="/Volumes/workspace/default/panels/eval.json",
            panels_sha="b" * 64,
            state_volume_path="/Volumes/workspace/default/frontier_state",
        )
        self.assertFalse(spec["executed_by_antigravity"])
        self.assertFalse(spec["gpu_enabled"])
        self.assertFalse(spec["promotion_allowed"])
        self.assertEqual(spec["candidate_volume_path"], n.FOUR_SOURCE_CANDIDATE_VOLUME_PATH)
        self.assertEqual(spec["execution_authority"], "CHATGPT_MCP_AUTHORIZED_WORKFLOW_ONLY")
        with self.assertRaises(ValueError):
            n.build_databricks_job_spec(
                manifest_sha="a" * 64,
                panels_path="/Volumes/workspace/default/panels/eval.json",
                panels_sha="b" * 64,
                state_volume_path=n.FOUR_SOURCE_CANDIDATE_VOLUME_PATH,
            )


class CResidentKernelParityTests(unittest.TestCase):
    def test_nullspace_projection_parity(self):
        rng = random.Random(42)
        d, r = 16, 4
        # Build orthonormal basis via Gram-Schmidt in Python.
        U = []
        for _ in range(r):
            v = [rng.gauss(0.0, 1.0) for _ in range(d)]
            for u in U:
                dot = sum(a * b for a, b in zip(u, v))
                v = [vj - dot * uj for vj, uj in zip(v, u)]
            norm = math.sqrt(sum(x * x for x in v))
            U.append([x / norm for x in v])
        g = [rng.gauss(0.0, 1.0) for _ in range(d)]
        gp_py, leak_py = c_eval.py_nullspace_project(U, g)
        gp_c, leak_c = c_eval.c_nullspace_project(U, g)
        max_diff = max(abs(a - b) for a, b in zip(gp_py, gp_c))
        self.assertLess(max_diff, 1e-12)
        self.assertLess(leak_py, 1e-12)
        self.assertLess(leak_c, 1e-12)

    def test_null_bypass_exact_parity(self):
        rng = random.Random(7)
        d = 24
        w = [rng.uniform(-1.0, 1.0) for _ in range(d)]
        x = [rng.uniform(-1.0, 1.0) for _ in range(d)]
        gate = [0.0 if i % 3 == 0 else rng.uniform(-1.0, 1.0) for i in range(d)]
        v_py, s_py = c_eval.py_null_bypass_dot(w, x, gate, eps=0.0)
        v_c, s_c = c_eval.c_null_bypass_dot(w, x, gate, eps=0.0)
        self.assertAlmostEqual(v_py, v_c, places=12)
        self.assertEqual(s_py, s_c)
        self.assertEqual(s_c, 8)

    def test_symmetry_ssl_parity(self):
        rng = random.Random(9)
        d = 16
        w = [rng.uniform(-1.0, 1.0) for _ in range(d)]
        x1 = [rng.uniform(-1.0, 1.0) for _ in range(d)]
        x2 = x1[1:] + x1[:1]
        loss_py, g_py = c_eval.py_symmetry_ssl_loss_grad(w, x1, x2)
        loss_c, g_c = c_eval.c_symmetry_ssl_loss_grad(w, x1, x2)
        self.assertAlmostEqual(loss_py, loss_c, places=12)
        self.assertLess(max(abs(a - b) for a, b in zip(g_py, g_c)), 1e-12)

    def test_c_resident_experiment_modes_and_constraints(self):
        for mode in ("baseline", "nullspace", "symmetry_ssl", "null_bypass", "combo"):
            res = c_eval.run_c_experiment(d=32, steps=16, lr=0.01, mode=mode, seed=3)
            self.assertFalse(res["actual_model"])
            self.assertFalse(res["promotion_allowed"])
            self.assertEqual(res["completed_updates"], 16)
            self.assertEqual(res["workload_class"], "c_resident_screening_kernel")
            if mode in ("nullspace", "combo"):
                self.assertLess(res["null_leakage"], 1e-10)
            if mode in ("null_bypass", "combo"):
                self.assertGreater(res["skip_ratio"], 0.0)
                self.assertLess(res["max_parity_err"], 1e-12)


if __name__ == "__main__":
    unittest.main()

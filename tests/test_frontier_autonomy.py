"""Contract, safety, deduplication, self-repair, recovery, and end-to-end tests for frontier autonomy."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

from vincent.frontier_autonomy import dedup, hypotheses, literature, runner, safety, self_repair
from vincent.frontier_autonomy import benchmarks as B
from vincent.frontier_autonomy import dashboard as D
from vincent.frontier_autonomy.store import GitHubStateStore, LocalStateStore, _blob_sha1


class FrontierAutonomyContractsTest(unittest.TestCase):
    def test_vercel_isolation_and_cpu_env(self) -> None:
        safety.assert_deployment_isolated(Path("."))
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            safety.assert_cpu_only_public_env()
        finally:
            if old is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old

    def test_sandbox_ast_and_secret_scrubbing(self) -> None:
        ok, issues = safety.validate_sandbox_python("import torch\ndef f(t, r):\n    return t + torch.tanh(r)\n")
        self.assertTrue(ok, issues)
        for bad in (
            "import subprocess\nsubprocess.run(['ls'])\n",
            "eval('1+1')\n",
            "open('/etc/passwd').read()\n",
            "x = ().__class__.__bases__\n",
        ):
            ok_bad, _ = safety.validate_sandbox_python(bad)
            self.assertFalse(ok_bad, bad)
        old_tok = os.environ.get("GITHUB_TOKEN")
        try:
            os.environ["GITHUB_TOKEN"] = "super_secret_standin"
            os.environ["API_KEY_TEST"] = "another_secret"
            clean = safety.scrubbed_env()
            self.assertNotIn("GITHUB_TOKEN", clean)
            self.assertNotIn("API_KEY_TEST", clean)
            self.assertEqual(clean["CUDA_VISIBLE_DEVICES"], "")
        finally:
            if old_tok is None:
                os.environ.pop("GITHUB_TOKEN", None)
            else:
                os.environ["GITHUB_TOKEN"] = old_tok
            os.environ.pop("API_KEY_TEST", None)
        res = safety.run_in_sandbox("while True:\n    pass\n", cwd=Path("."), timeout_s=1.0, max_cpu_s=2)
        self.assertFalse(res["ok"])
        self.assertIn(res["error"], ("TIMEOUT", "NONZERO_EXIT"))
        # Private path tokens are blocked while plain English 'databricks: 0' is allowed.
        safety.assert_no_private_references({"note": "databricks: 0"})
        with self.assertRaises(safety.SafetyViolation):
            safety.assert_no_private_references({"path": "/Volumes/private/model"})

    def test_github_store_reads_raw_json_when_contents_api_omits_large_file(self) -> None:
        raw = (json.dumps({"payload": "x" * (1024 * 1024 + 32)})).encode("utf-8")
        blob_sha = _blob_sha1(raw)
        store = GitHubStateStore("test-token", repo="owner/repo", branch="state")

        class RawResponse:
            def __init__(self, data: bytes):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, limit: int = -1) -> bytes:
                return self.data if limit < 0 else self.data[:limit]

        with patch.object(
            store,
            "_req",
            return_value={"content": "", "encoding": "none", "sha": blob_sha},
        ), patch(
            "vincent.frontier_autonomy.store.urllib.request.urlopen",
            return_value=RawResponse(raw),
        ) as urlopen:
            result = store.read_json("memory.json")

        self.assertEqual(len(result["payload"]), 1024 * 1024 + 32)
        self.assertEqual(store._shas["frontier_state/memory.json"], blob_sha)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Accept"), "application/vnd.github.raw+json")
        self.assertIn("/contents/frontier_state/memory.json?ref=state", request.full_url)

    def test_github_store_rejects_raw_state_blob_hash_mismatch(self) -> None:
        store = GitHubStateStore("test-token", repo="owner/repo", branch="state")

        class RawResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _limit: int = -1) -> bytes:
                return b'{"safe": true}'

        with patch.object(
            store,
            "_req",
            return_value={"content": "", "encoding": "none", "sha": "0" * 40},
        ), patch(
            "vincent.frontier_autonomy.store.urllib.request.urlopen",
            return_value=RawResponse(),
        ):
            with self.assertRaisesRegex(ValueError, "blob SHA mismatch"):
                store.read_json("memory.json")

        self.assertNotIn("frontier_state/memory.json", store._shas)

    def test_dedup_history_exact_semantic_and_leases(self) -> None:
        reg = dedup.new_registry()
        imp = dedup.seed_historical_entries(reg)
        self.assertEqual(imp["added"], 10)
        # Re-seed is idempotent.
        self.assertEqual(dedup.seed_historical_entries(reg)["added"], 0)

        spec = {
            "id": "T-1",
            "track": "adaptive_fusion",
            "mechanism": "null_bypass_sparse_top1_routing",
            "tier": "tier1_modular",
            "optimizer": "adamw",
            "params": {"tau": 0.5, "lr": 0.008},
            "seeds": [1, 2, 3],
            "steps": 100,
            "statement": "Null bypass sparse top1 routing improves retention on modular tasks",
            "kind": "novel",
        }
        r1 = dedup.reserve_atomic(reg, spec, run_id="r1", ttl_s=60.0, now=1000.0)
        self.assertTrue(r1["allowed"])
        # Active reservation collision blocked.
        r_col = dedup.reserve_atomic(reg, {**spec, "id": "T-1-dup"}, run_id="r2", ttl_s=60.0, now=1010.0)
        self.assertFalse(r_col["allowed"])
        self.assertEqual(r_col["reason"], "ACTIVE_RESERVATION_COLLISION")
        # Expired lease reclaimed cleanly.
        reclaimed = dedup.reclaim_expired_reservations(reg, now=1070.0)
        self.assertEqual(reclaimed, ["T-1"])
        self.assertEqual(reg["counters"]["reclaimed_interrupted"], 1)

        # Complete and block exact + semantic duplicates.
        dedup.complete_reservation(reg, spec, status="REJECTED", run_id="r1", do_not_repeat=True, now=1080.0)
        exact_dup = dedup.check_duplicate(reg, {**spec, "id": "T-1-again"}, now=1090.0)
        self.assertFalse(exact_dup["allowed"])
        self.assertEqual(exact_dup["reason"], "DUPLICATE_FINGERPRINT")

        near_dup = {
            **spec,
            "id": "T-1-near",
            "steps": 101,
            "statement": "Null bypass sparse top1 routing improves retention on modular benchmarks",
        }
        sem_dup = dedup.check_duplicate(reg, near_dup, now=1090.0)
        self.assertFalse(sem_dup["allowed"])
        self.assertIn(sem_dup["reason"], ("DO_NOT_REPEAT_REJECTED_MECHANISM", "DUPLICATE_SEMANTIC"))

        # Justified replication / ablation / followup are allowed.
        rep = {**near_dup, "id": "T-1-rep", "kind": "replication", "parent_hypothesis_id": "T-1"}
        rep_chk = dedup.check_duplicate(reg, rep, now=1090.0)
        self.assertTrue(rep_chk["allowed"])
        self.assertEqual(reg["counters"]["replications_allowed"], 1)

    def test_hypotheses_unique_followups_and_no_stall(self) -> None:
        reg = dedup.new_registry()
        dedup.seed_historical_entries(reg)
        mem = hypotheses.new_memory()
        seeds = hypotheses.seed_frontier_hypotheses()
        self.assertGreaterEqual(len(seeds), 15)
        for h in seeds:
            ok, info = hypotheses.enqueue_if_unique(mem, reg, h)
            self.assertTrue(ok, f"{h['id']} collided: {info}")
        # Duplicate enqueue prevented and counted.
        ok_dup, _ = hypotheses.enqueue_if_unique(mem, reg, seeds[0])
        self.assertFalse(ok_dup)
        self.assertGreaterEqual(reg["counters"]["duplicates_prevented"], 1)

        # Follow-up synthesis for ACCEPTED, INCONCLUSIVE, and retention-failed REJECTED.
        h0 = mem["hypotheses"][seeds[0]["id"]]
        f_acc = hypotheses.generate_followups(mem, reg, h0, {"status": "ACCEPTED", "mean_delta_pp": 5.0, "checks": {}})
        self.assertTrue(any("REP-OOD" in x for x in f_acc))
        mem["verdicts"][h0["id"]] = {"status": "ACCEPTED", "track": h0["track"], "tier": h0["tier"]}

        h1 = mem["hypotheses"][seeds[1]["id"]]
        f_inc = hypotheses.generate_followups(mem, reg, h1, {"status": "INCONCLUSIVE", "mean_delta_pp": 1.2, "checks": {}})
        self.assertTrue(any(x.endswith("-CONF") for x in f_inc))

        h2 = mem["hypotheses"][seeds[3]["id"]]
        f_rej = hypotheses.generate_followups(
            mem, reg, h2, {"status": "REJECTED", "mean_delta_pp": 4.0, "checks": {"retention_ge_95pct_ctrl": False}}
        )
        self.assertTrue(any(x.endswith("-RETFIX") for x in f_rej))

        # Regression: follow-ups/replications/confirmations/repairs must never spawn recursive chains.
        rep_h = mem["hypotheses"][f_acc[0]]
        self.assertEqual(hypotheses.generate_followups(mem, reg, rep_h, {"status": "ACCEPTED", "mean_delta_pp": 5.0, "checks": {}}), [])
        self.assertEqual(hypotheses.generate_followups(mem, reg, rep_h, {"status": "INCONCLUSIVE", "mean_delta_pp": 1.0, "checks": {}}), [])
        conf_h = mem["hypotheses"][f_inc[0]]
        self.assertEqual(hypotheses.generate_followups(mem, reg, conf_h, {"status": "ACCEPTED", "mean_delta_pp": 4.0, "checks": {}}), [])

        # Drained queue automatically replenishes across multiple cycles without false semantic collisions.
        mem["verdicts"]["AUTO-GAIN-LOW"] = {
            "id": "AUTO-GAIN-LOW",
            "track": "dynamic_growth",
            "mechanism": "net2net_progressive_rank_growth",
            "status": "REJECTED",
            "mean_delta_pp": 1.61,
            "retention_ratio": 1.026,
            "checks": {"gain_ge_2_5pp": False, "t_ci_lower_gt_0": True, "retention_ge_95pct_ctrl": True},
        }
        mem["hypotheses"]["AUTO-GAIN-LOW"] = {
            **seeds[11],
            "id": "AUTO-GAIN-LOW",
        }
        tax = hypotheses.update_rejection_taxonomy(mem)
        self.assertEqual(tax["counts"].get("INSUFFICIENT_EFFECT_SIZE"), 1)
        self.assertEqual(hypotheses.classify_rejection({
            "status": "REJECTED", "mean_delta_pp": -2.0, "retention_ratio": 0.90,
            "checks": {"retention_ge_95pct_ctrl": False},
        }), "RETENTION_REGRESSION")
        self.assertEqual(hypotheses.classify_rejection({
            "status": "REJECTED", "mean_delta_pp": -3.0, "retention_ratio": 1.0,
            "checks": {"retention_ge_95pct_ctrl": True, "exact_reg_le_1_5pp": True},
        }), "NEGATIVE_DELTA")
        sem_before = reg["counters"]["semantic_duplicates_prevented"]
        for c in range(5):
            mem["cycles_completed"] = mem.get("cycles_completed", 0) + 1
            mem["queue"].clear()
            repl = hypotheses.replenish_frontier_queue(mem, reg)
            self.assertEqual(len(repl), 3, f"Cycle {c} failed to replenish 3 experiments")
            self.assertGreaterEqual(len(mem.get("backlog") or []), 1)
            for hid in repl:
                dedup.complete_reservation(reg, mem["hypotheses"][hid], status="INCONCLUSIVE", run_id=f"test-{c}")
        self.assertEqual(reg["counters"]["semantic_duplicates_prevented"], sem_before)

    def test_self_repair_deterministic_and_sandboxed(self) -> None:
        mem = hypotheses.new_memory()
        hyp = hypotheses.seed_frontier_hypotheses()[0]
        patched, corr = self_repair.attempt_self_repair(hyp, "FloatingPointError", "Nonfinite loss at step 3", cwd=Path("."), memory=mem)
        self.assertIsNotNone(patched)
        self.assertTrue(corr["verified"])
        self.assertEqual(corr["kind"], "deterministic_rule")
        self.assertFalse(corr["external_ai_used"])
        self.assertLess(patched["params"]["lr"], hyp["params"]["lr"])
        self.assertEqual(len(mem["error_corrections"]), 1)

    def test_literature_priors_cover_tracks(self) -> None:
        from vincent.frontier_autonomy import FRONTIER_TRACKS
        for trk in FRONTIER_TRACKS:
            priors = literature.get_priors(trk)
            self.assertGreaterEqual(len(priors), 1, trk)

    def test_benchmarks_disjoint_ood_and_tier3(self) -> None:
        tr, dv, te = B.make_group_disjoint_splits()
        # No unordered pair overlap across splits.
        def _pair_set(codes):
            return set(B.group_keys(codes).tolist())
        self.assertFalse(_pair_set(tr) & _pair_set(dv))
        self.assertFalse(_pair_set(tr) & _pair_set(te))
        self.assertFalse(_pair_set(dv) & _pair_set(te))

        otr, odv, ote = B.make_ood_range_splits()
        self.assertTrue(all(max(int(c) // 16, int(c) % 16) <= 10 for c in otr.tolist()))
        self.assertTrue(all(max(int(c) // 16, int(c) % 16) == 11 for c in odv.tolist()))
        self.assertTrue(all(max(int(c) // 16, int(c) % 16) >= 12 for c in ote.tolist()))

        tasks = B.generate_tier3_programs(7, 32)
        self.assertTrue(B.verify_tier3_tasks(tasks))

    def test_torch_engine_optimizers_and_dashboard_recovery(self) -> None:
        import torch
        from vincent.frontier_autonomy import cpu_engine as CE

        hw = CE.probe_hardware()
        self.assertGreaterEqual(hw["visible_cpus"], 1)
        self.assertFalse(hw["cuda_available"])
        cfg = CE.adaptive_config(hw, target_params=73_586_059)
        self.assertIn("micro_bs", cfg)

        # Int8AdamW compresses optimizer state to <= 0.35x FP32 AdamW and reduces quadratic loss.
        w_i8 = torch.nn.Parameter(torch.randn(128, 32))
        w_fp = torch.nn.Parameter(w_i8.detach().clone())
        opt_i8 = CE.Int8AdamW([w_i8], lr=0.05, block_size=256)
        opt_fp = torch.optim.AdamW([w_fp], lr=0.05)
        l0 = float(w_i8.pow(2).sum().item())
        for _ in range(5):
            w_i8.pow(2).sum().backward()
            opt_i8.step()
            opt_i8.zero_grad()
            w_fp.pow(2).sum().backward()
            opt_fp.step()
            opt_fp.zero_grad()
        fp_bytes = sum(v.numel() * v.element_size() for st in opt_fp.state.values() for v in st.values() if isinstance(v, torch.Tensor))
        self.assertLessEqual(opt_i8.state_bytes() / fp_bytes, 0.35)
        self.assertLess(float(w_i8.pow(2).sum().item()), l0)

        # FactoredAdamW compresses optimizer state below 0.25x FP32 AdamW.
        w_fa = torch.nn.Parameter(torch.randn(128, 64))
        opt_fa = CE.FactoredAdamW([w_fa], lr=0.02)
        w_fa.pow(2).sum().backward()
        opt_fa.step()
        self.assertLess(opt_fa.state_bytes() / (128 * 64 * 8), 0.10)

        # MuonLite orthogonalizes 2D updates cleanly.
        u = CE.newton_schulz_orthogonalize(torch.randn(16, 16), steps=3)
        self.assertTrue(torch.isfinite(u).all())

        # NullBypassPeerBank routes <= 1.0 active block at eval.
        base = torch.nn.Linear(8, 8, bias=False)
        blocks = [torch.nn.Linear(8, 8, bias=False) for _ in range(3)]
        bank = CE.NullBypassPeerBank(base, blocks, width=8, mode="null_sparse_top1")
        bank.eval()
        out = bank(torch.randn(2, 5, 8))
        self.assertEqual(out.shape, (2, 5, 8))
        self.assertLessEqual(bank.last_active_blocks, 1.0)

        # Interruption recovery + expired-lease reclamation + dashboard schema completeness.
        with tempfile.TemporaryDirectory() as tmp:
            st = LocalStateStore(Path(tmp) / "state")
            ck = Path(tmp) / "ckpt"
            reg, mem = runner._load_or_init(st)
            # Simulate expired reservation from a crashed prior cycle.
            h0 = mem["hypotheses"][mem["queue"][0]]
            old_fp = dedup.canonical_fingerprint(h0)
            reg["reservations"][old_fp] = {
                "exp_id": h0["id"], "fingerprint": old_fp, "run_id": "crashed", "owner": "old",
                "reserved_at": 1.0, "lease_expires_at": 2.0,
            }
            st.write_json("registry.json", reg)
            st.write_json("memory.json", mem)
            # Run with budget_seconds=0 so cycle reclaims lease and exits cleanly without wasting time.
            out_sum = runner.run_cycle(st, ckpt_dir=ck, budget_seconds=0.0, max_experiments=1, run_id="rec-test", commit_sha="abc")
            self.assertIn(h0["id"], out_sum["reclaimed_interrupted"])
            dash = st.read_json("dashboard.json")
            for key in (
                "hypotheses_generated", "experiments_queued", "experiments_running",
                "experiments_completed", "hypotheses_accepted", "hypotheses_rejected",
                "frontier_candidates", "actual_benchmark_results", "native_intelligence_improvements",
                "resources", "deduplication", "autonomous_error_corrections",
                "workflow_run_id", "commit_sha", "current_blockers", "next_research_directions",
            ):
                self.assertIn(key, dash)
            # Verify FAILED verdict with None numeric fields formats cleanly.
            mem_fail = hypotheses.new_memory()
            mem_fail["verdicts"]["FAIL-1"] = {"id": "FAIL-1", "track": "adaptive_fusion", "tier": "tier1_modular", "status": "FAILED", "mean_delta_pp": None, "retention_ratio": None, "cpu_s": None}
            _, md_fail = D.build_dashboard(mem_fail, dedup.new_registry(), hw=hw, run_id="t", commit_sha="c", status="IDLE")
            self.assertIn("FAIL-1", md_fail)
            self.assertTrue((Path(tmp) / "state" / "DASHBOARD.md").is_file())


if __name__ == "__main__":
    unittest.main()

"""Public, invented fixtures only; no private artifacts, network, or model calls."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from experiments.vincent_unified.a0_a4_manifests import (
    ADMISSION_FIELDS, build_experiment_manifest, STAGE_DESIGNS,
)
from experiments.vincent_unified.v31_custody import CheckpointCAS
from experiments.vincent_unified import v31_completion as completion

NOW = 2000000000
SOURCE = "a" * 40
H = lambda s: hashlib.sha256(s.encode()).hexdigest()
ROOT = Path(__file__).resolve().parents[1]


def held_manifest(stage):
    return build_experiment_manifest(
        stage=stage, source_commit=SOURCE, parent_checkpoint_sha256=H("parent"),
        candidate_checkpoint_sha256=H("candidate") if stage != "A0" else None,
        dataset_manifest_sha256=H("dataset"), task_inventory_sha256=H("tasks"),
        tokenizer_sha256=H("tokenizer"), runner_image_sha256=H("runner"),
        admission_evidence_sha256=completion.digest({kind: H(kind) for kind in completion.ROLES}), evaluator_id="independent-fixture",
        baseline_evaluator_id="baseline-fixture" if stage == "A4" else None,
        seeds=[1, 2, 3], limits={"max_train_steps": 1, "max_cpu_ms": 1000,
            "max_memory_bytes": 1024, "max_tokens": 100, "max_storage_bytes": 1024,
            "compute_tolerance_bp": 100},
        admission={field: False for field in ADMISSION_FIELDS},
        created_at=NOW-100, expires_at=NOW+100, mechanism="lm_head" if stage == "A1" else None,
    )


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root / "data").mkdir()
        (self.root / "data" / "train.jsonl").write_bytes(b"fixture\n")
        self.inventory = [{"path": "data/train.jsonl", "bytes": 8,
                           "sha256": H("fixture\n")}]

    def run_check(self, **kw):
        args = dict(repository="fixture/dataset", revision=SOURCE, split="train",
                    inventory=self.inventory, max_bytes=1000)
        args.update(kw)
        return completion.verify_snapshot(self.root, **args)

    def test_snapshot_stable_and_not_admitted(self):
        first = self.run_check()
        self.assertEqual(first, self.run_check())
        self.assertEqual(first["bytes"], 8)
        self.assertFalse(first["admitted"])
        self.assertFalse(first["training_allowed"])

    def test_mutation_detected(self):
        (self.root / "data/train.jsonl").write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "HASH_MISMATCH"):
            self.run_check()

    def test_moving_revision_and_budget_rejected(self):
        with self.assertRaisesRegex(ValueError, "MOVING_REVISION"):
            self.run_check(revision="main")
        with self.assertRaisesRegex(ValueError, "BUDGET"):
            self.run_check(max_bytes=7)

    def test_traversal_duplicates_and_symlinks_rejected(self):
        with self.assertRaisesRegex(ValueError, "PATH_INVALID"):
            self.run_check(inventory=[{**self.inventory[0], "path": "../train.jsonl"}])
        with self.assertRaisesRegex(ValueError, "INVENTORY"):
            self.run_check(inventory=self.inventory * 2)
        p = self.root / "data/train.jsonl"
        p.unlink()
        p.symlink_to("/dev/null")
        with self.assertRaises(OSError):
            self.run_check()

    def test_directory_symlink_and_hardlink_rejected(self):
        (self.root / "alias").symlink_to(self.root / "data", target_is_directory=True)
        with self.assertRaises(OSError):
            self.run_check(inventory=[{**self.inventory[0], "path": "alias/train.jsonl"}])
        os.link(self.root / "data/train.jsonl", self.root / "other")
        with self.assertRaisesRegex(ValueError, "TYPE_SIZE"):
            self.run_check()

    def test_actual_registry_workpack_audit(self):
        workpack = json.loads((ROOT / "docs/research_intelligence/DATASET_ADMISSION_WORKPACK_29.json").read_text())
        registry = json.loads((ROOT / "vincent/neural_fusion/frontier_dataset_registry.json").read_text())
        audit = completion.audit_workpack(workpack, registry)
        self.assertEqual(audit["registered"], 29)
        self.assertEqual(audit["admitted_by_audit"], 0)
        self.assertTrue(all(item["missing"] for item in audit["datasets"]))
        with self.assertRaisesRegex(ValueError, "REGISTRY_DRIFT"):
            completion.audit_workpack(workpack, {"datasets": registry["datasets"][:-1]})
        print("V3.1 workpack audit: 29 registered, zero admissions issued")


class CaseScoreTests(unittest.TestCase):
    def setUp(self):
        self.spec = [{"case_id": "case-1", "input_sha256": H("input1"), "expected_sha256": completion.digest(42)},
                     {"case_id": "case-2", "input_sha256": H("input2"), "expected_sha256": completion.digest("ok")}]
        self.args = dict(campaign_sha256=H("campaign"), task_id="task", task_type="coding",
                         split="acceptance", checkpoint_sha256=H("parent"),
                         runner_image_sha256=H("runner"), seed=1,
                         spec_sha256=completion.digest(self.spec), spec=self.spec)
        self.rows = [{"payload": {
            "campaign_sha256": self.args["campaign_sha256"], "task_id": "task",
            "task_type": "coding", "split": "acceptance", "input_sha256": c["input_sha256"],
            "spec_sha256": self.args["spec_sha256"], "case_id": c["case_id"],
            "checkpoint_sha256": H("parent"), "runner_image_sha256": H("runner"),
            "seed": 1, "output_sha256": c["expected_sha256"], "exit_status": 0,
            "network_isolated": True, "timed_out": False}, "signature": "fixture-only"}
            for c in self.spec]

    def score(self, verifier=lambda *_: True, **kw):
        return completion.check_evaluation_cases(**{**self.args, **kw},
                    observations=self.rows, verify_observation=verifier)

    def test_all_domains(self):
        for domain in ("coding", "debugging", "reasoning", "retention"):
            split = "retention" if domain == "retention" else "acceptance"
            for row in self.rows:
                row["payload"].update(task_type=domain, split=split)
            result = self.score(task_type=domain, split=split)
            self.assertTrue(result["all_passed"])
            self.assertFalse(result["scientific_claim_allowed"])

    def test_wrong_result_timeout_nonzero_exit(self):
        for field, value in (("output_sha256", H("wrong")), ("timed_out", True),
                             ("exit_status", 1)):
            with self.subTest(field=field):
                self.rows[0]["payload"][field] = value
                self.assertEqual(self.score()["passed"], 1)
                self.rows[0]["payload"][field] = {
                    "output_sha256": self.spec[0]["expected_sha256"],
                    "timed_out": False, "exit_status": 0}[field]

    def test_unverified_or_wrong_observations_rejected(self):
        with self.assertRaisesRegex(ValueError, "SIGNATURE"):
            self.score(verifier=lambda *_: False)
        self.rows[0]["payload"]["checkpoint_sha256"] = H("other")
        with self.assertRaisesRegex(ValueError, "MIXED_RUN"):
            self.score()

    def test_duplicate_cases_mismatched_spec_and_network(self):
        with self.assertRaisesRegex(ValueError, "SPEC_PIN"):
            self.score(spec_sha256=H("other"))
        self.rows[0]["payload"]["network_isolated"] = False
        with self.assertRaisesRegex(ValueError, "OBSERVATION_BINDING"):
            self.score()
        self.rows[0]["payload"]["network_isolated"] = True
        self.rows[1] = copy.deepcopy(self.rows[0])
        with self.assertRaisesRegex(ValueError, "OBSERVATION_BINDING"):
            self.score()


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name).resolve()
        self.source = CheckpointCAS(path / "source")
        self.dest = CheckpointCAS(path / "dest")
        self.parent = self.source.put_checkpoint(b"parent-fixture", metadata={"version": 1})
        self.candidate = self.source.put_checkpoint(b"candidate-fixture",
            parent_manifest_sha256=self.parent["manifest_sha256"], metadata={"version": 2})

    def test_independent_restore_lineage(self):
        root = self.candidate["manifest_sha256"]
        old_usage = self.source.usage_bytes()
        result = completion.restore_drill(self.source, self.dest, root)
        self.assertEqual(result["objects_restored"], 2)
        self.assertEqual(self.dest.verify_checkpoint(root), self.candidate)
        self.assertEqual(self.source.usage_bytes(), old_usage)
        self.assertFalse(result["independent_custody_attested"])
        with self.assertRaisesRegex(ValueError, "NOT_EMPTY"):
            completion.restore_drill(self.source, self.dest, root)
        with self.assertRaisesRegex(ValueError, "MUST_DIFFER"):
            completion.restore_drill(self.source, self.source, root)

    def test_corrupt_source_rejected(self):
        pin = self.candidate["checkpoint_sha256"]
        path = self.source.objects / pin[:2] / pin[2:]
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "CAS_CORRUPTION"):
            completion.restore_drill(self.source, self.dest, self.candidate["manifest_sha256"])
        self.assertEqual(self.dest.usage_bytes(), 0)


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.pins = {kind: H(kind) for kind in completion.ROLES}

    def request(self, manifest):
        return completion.build_approval_request(manifest, evidence_pins=self.pins, now=NOW)

    def test_every_stage_stays_held_without_external_signatures(self):
        for stage in STAGE_DESIGNS:
            m = held_manifest(stage)
            request = self.request(m)
            result = completion.audit_approvals(request, m, {}, verify_signature=None, now=NOW)
            self.assertEqual(result["status"], "HOLD")
            self.assertEqual(set(result["missing"]), set(completion.ROLES))
            self.assertFalse(result["execution_allowed"])

    def sample_envelopes(self, request):
        return {kind: {"payload": {"request_sha256": request["request_sha256"],
            "kind": kind, "role": role, "identity": "fixture-" + kind,
            "evidence_sha256": self.pins[kind], "issued_at": NOW-10,
            "expires_at": NOW+10, "decision": "APPROVE"}, "signature": "fixture-only"}
            for kind, role in completion.ROLES.items()}

    def test_full_fixture_still_not_execution_authorization(self):
        m = held_manifest("A4")
        req = self.request(m)
        env = self.sample_envelopes(req)
        result = completion.audit_approvals(req, m, env, verify_signature=lambda *_: True, now=NOW)
        self.assertEqual(result["status"], "EVIDENCE_REVIEWED_NOT_AUTHORIZED")
        self.assertFalse(result["execution_allowed"])
        result = completion.audit_approvals(req, m, env, verify_signature=None, now=NOW)
        self.assertEqual(len(result["invalid"]), len(completion.ROLES))

    def test_wrong_request_identity_and_expiry(self):
        m = held_manifest("A2")
        req = self.request(m)
        env = self.sample_envelopes(req)
        env["dataset_rights"]["payload"]["request_sha256"] = H("other")
        env["execution_owner"]["payload"]["expires_at"] = NOW
        env["dataset_provenance"]["payload"]["identity"] = env["custody_restore"]["payload"]["identity"]
        result = completion.audit_approvals(req, m, env, verify_signature=lambda *_: True, now=NOW)
        self.assertEqual(len(result["invalid"]), 3)
        with self.assertRaisesRegex(ValueError, "REQUEST_MISMATCH"):
            completion.audit_approvals(req, held_manifest("A3"), env,
                                       verify_signature=lambda *_: True, now=NOW)


class CpuPreflightTests(unittest.TestCase):
    def setUp(self):
        self.ci = {"head_sha": SOURCE, "conclusion": "success", "run_id": 123}
        self.prepare = {"source_commit": SOURCE, "notebook_sha256": H("notebook"),
            "observed_at": NOW-1, "workload": "research-cpu-v1", "accelerator": "CPU",
            "paid_compute": False, "gpu": False, "status": "READY", "compute_submitted": False,
            "existing_job_id": None, "job_timeout": 0, "task_timeout": 0, "visible_active_count": 0}

    def check(self):
        return completion.cpu_preflight(source_commit=SOURCE, notebook_sha256=H("notebook"),
            reviewed_ci=self.ci, prepare=self.prepare, now=NOW)

    def test_ready_is_never_permission(self):
        report = self.check()
        self.assertEqual(report["status"], "SCOPED_CPU_EVIDENCE_READY")
        self.assertFalse(report["workspace_attestation_verified"])
        self.assertFalse(report["execution_allowed"])

    def test_wrong_source_stale_paid_gpu_busy_timeout_hold(self):
        baseline = self.prepare.copy()
        for key, value in (("observed_at", NOW-901), ("source_commit", "b"*40),
            ("paid_compute", True), ("gpu", True), ("visible_active_count", 1),
            ("job_timeout", False), ("status", "HOLD_READINESS"), ("existing_job_id", 99)):
            self.prepare = {**baseline, key: value}
            self.assertEqual(self.check()["status"], "HOLD", key)
        self.prepare = baseline
        self.ci["head_sha"] = "b"*40
        self.assertEqual(self.check()["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()

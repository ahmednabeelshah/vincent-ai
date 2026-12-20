"""Static admission/request validation; never submits or executes a Databricks job."""
import ast
import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUEST = ROOT / "docs/research_intelligence/DATABRICKS_CPU_CAMPAIGN_REQUEST_TEMPLATE.json"
WORKPACK = ROOT / "docs/research_intelligence/DATASET_ADMISSION_WORKPACK_29.json"


def git_blob_sha(path):
    data = path.read_bytes()
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + bytes((0,)) + data,
        usedforsecurity=False,
    ).hexdigest()


class NativeCPURequestTemplate(unittest.TestCase):
    def setUp(self):
        self.request = json.loads(REQUEST.read_text(encoding="utf-8"))
        self.workpack = json.loads(WORKPACK.read_text(encoding="utf-8"))

    def test_request_remains_non_executable_and_free_cpu_only(self):
        request = self.request
        self.assertEqual(request["schema"], "vincent-databricks-native-cpu-request-template-v1")
        self.assertEqual(request["status"], "BLOCKED_EXTERNAL_PREREQUISITES")
        for key in ("execution_allowed", "training_allowed", "evaluation_allowed",
                    "promotion_allowed", "gpu_allowed", "paid_compute_allowed"):
            self.assertIs(request[key], False, key)
        profile = request["resource_profile"]
        self.assertEqual(profile["execution_class"], "CPU_ONLY")
        self.assertIs(profile["require_free_compute"], True)
        self.assertIs(profile["require_gpu"], False)
        self.assertIs(profile["require_paid_fallback"], False)
        self.assertRegex(request["source_commit_sha"], r"^[0-9a-f]{40}$")

    def test_databricks_connectivity_does_not_imply_submission_authority(self):
        databricks = self.request["databricks"]
        self.assertIs(databricks["mcp_available_in_preparation_session"], True)
        self.assertIs(databricks["oauth_verified"], True)
        self.assertIs(databricks["secondary_run_read_verified"], True)
        self.assertIs(databricks["standing_policy_valid"], False)
        self.assertIs(databricks["submission_authorized"], False)
        self.assertTrue({
            "reviewed", "cpu_tests_passed", "runner_acl_verified",
            "free_compute_verified", "legacy_launches_retired",
            "inventory_scope_attested",
        }.issubset(set(databricks["missing_attestations"])))

    def test_all_notebook_sources_are_pinned_to_current_git_blobs(self):
        notebook_sources = self.request["notebook_sources"]
        self.assertEqual(set(notebook_sources), {
            "baseline", "scoped", "synthetic_growth_contracts"
        })
        for label, source in notebook_sources.items():
            with self.subTest(notebook=label):
                relative = source["path"]
                expected = source["git_blob_sha"]
                self.assertRegex(relative, r"^[A-Za-z0-9_./-]+$")
                self.assertRegex(expected, r"^[0-9a-f]{40}$")
                path = (ROOT / relative).resolve()
                self.assertTrue(path.is_relative_to(ROOT.resolve()), relative)
                self.assertEqual(git_blob_sha(path), expected, relative)

    def test_scoped_actual_notebook_uses_three_unique_seeds(self):
        scoped = self.request["notebook_sources"]["scoped"]
        source = (ROOT / scoped["path"]).read_text(encoding="utf-8")
        match = re.search(r"(?m)^CONFIG=(\{[^\n]+\})$", source)
        self.assertIsNotNone(match)
        config = json.loads(match.group(1))
        seeds = config["seeds"]
        self.assertEqual(len(seeds), scoped["seed_count"])
        self.assertEqual(seeds, scoped["seed_values"])
        self.assertGreaterEqual(len(seeds), 3)
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_dataset_workpack_keeps_all_29_sources_quarantined(self):
        workpack = self.workpack
        self.assertEqual(workpack["dataset_count"], 29)
        self.assertEqual(workpack["status"], "ALL_QUARANTINED")
        rows = workpack["datasets"]
        self.assertEqual(len(rows), 29)
        self.assertEqual(len({row["repository"] for row in rows}), 29)
        for row in rows:
            with self.subTest(repository=row["repository"]):
                self.assertEqual(row["admission_status"], "QUARANTINED_NOT_REVIEWED")
                self.assertIs(row["registry_training_approved"], False)
                self.assertIs(row["execution_allowed"], False)
                self.assertIs(row["training_allowed"], False)
                self.assertIs(row["evaluation_allowed"], False)
                evidence = row["admission_evidence"]
                self.assertIsNone(evidence["immutable_source_revision"])
                self.assertIsNone(evidence["source_snapshot_sha256"])
                self.assertIsNone(evidence["content_inventory_sha256"])
                self.assertIsNone(evidence["rights_scope"]["training"])
                self.assertIsNone(evidence["rights_scope"]["commercial_training"])
                self.assertIsNone(evidence["reviewer_one"]["identity"])
                self.assertIsNone(evidence["reviewer_one"]["signature"])
                self.assertIsNone(evidence["reviewer_two"]["identity"])
                self.assertIsNone(evidence["reviewer_two"]["signature"])
                self.assertTrue(all(
                    value == "NOT_REVIEWED"
                    for value in evidence["claim_results"].values()
                ))

    def test_request_keeps_checkpoint_trust_storage_and_receipts_unprovisioned(self):
        parent = self.request["native_parent"]
        self.assertEqual(parent["expected_semantic_coefficients"], 617426443)
        self.assertEqual(parent["expected_parameter_coefficients"], 73586059)
        self.assertEqual(parent["expected_persistent_coefficients"], 543840384)
        self.assertEqual(parent["expected_neural_banks"], 27)
        self.assertEqual(parent["expected_expansion_blocks"], 56)
        self.assertIsNone(parent["actual_checkpoint_sha256"])
        self.assertIsNone(parent["actual_checkpoint_lineage_receipt"])
        trust = self.request["trust_and_custody"]
        self.assertTrue(all(value is None for value in trust.values()))
        evaluator = self.request["evaluator"]
        self.assertTrue(all(value is None for value in evaluator.values()))
        receipts = self.request["receipts"]
        self.assertTrue(all(value is None for value in receipts.values()))


if __name__ == "__main__":
    unittest.main()

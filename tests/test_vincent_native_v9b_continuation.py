import unittest
from datetime import datetime, timezone
from pathlib import Path

from scripts.vincent_native_v9b_continuation import next_stage


class NativeContinuationTests(unittest.TestCase):
    def state(self, index, stage, parent="51525093692", **changes):
        receipt = {
            "stage": stage,
            "parent_run_id": parent,
            "actual_model": True,
            "asset_sha256_verified": True,
            "checkpoint_inventory_verified": True,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
            "release_id": 484448688,
            "asset_count": 6,
            "semantic_coefficients": 617_426_443,
            "neural_banks": 27,
            "expansion_blocks": 56,
        }
        receipt.update(changes)
        prior = [
            {
                "stage": "H-003",
                "parent_run_id": str(int(parent) - 1),
                "actual_model": True,
                "asset_sha256_verified": True,
                "checkpoint_inventory_verified": True,
                "checkpoint_writes": 0,
                "model_or_data_published": False,
                "release_id": 484448688,
                "asset_count": 6,
                "semantic_coefficients": 617_426_443,
                "neural_banks": 27,
                "expansion_blocks": 56,
            }
        ] if index == 2 else []
        return {"stage_index": index, "last_parent_run_id": parent, "receipts": prior + [receipt]}

    def test_h003_advances_to_h004(self):
        self.assertEqual(next_stage(self.state(1, "H-003"), "51525093692"), "H-004")

    def test_h004_advances_to_h006(self):
        self.assertEqual(next_stage(self.state(2, "H-004"), "51525093692"), "H-006")

    def test_h006_is_terminal(self):
        self.assertIsNone(next_stage(self.state(3, "H-006"), "51525093692"))

    def test_no_receipt_or_stage_zero(self):
        self.assertIsNone(next_stage({"stage_index": 0, "receipts": []}, "51525093692"))

    def test_wrong_parent_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003"), "51525093693"))

    def test_wrong_stage_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-004"), "51525093692"))

    def test_synthetic_or_unverified_model_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003", actual_model=False), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", asset_sha256_verified=False), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", checkpoint_inventory_verified=False), "51525093692"))

    def test_mutation_or_publication_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003", checkpoint_writes=1), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", model_or_data_published=True), "51525093692"))

    def test_complete_native_inventory_is_required(self):
        for changes in (
            {"release_id": 484448687},
            {"asset_count": 5},
            {"semantic_coefficients": 617_426_442},
            {"neural_banks": 26},
            {"expansion_blocks": 55},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(
                    next_stage(self.state(1, "H-003", **changes), "51525093692")
                )

    def test_expired_authorization_is_terminal(self):
        self.assertIsNone(
            next_stage(
                self.state(1, "H-003"),
                "51525093692",
                now=datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
            )
        )

    def test_existing_workflow_chains_only_verified_receipts(self):
        cpu_workflow = Path(".github/workflows/vincent-native-v9b-cpu.yml").read_text()
        continuation_workflow = Path(".github/workflows/vincent-native-v9b-continuation.yml").read_text()
        self.assertIn("timeout-minutes: 35", cpu_workflow)
        self.assertIn("1800s", cpu_workflow)
        self.assertNotIn("Dispatch receipt-gated native continuation", cpu_workflow)
        self.assertIn('workflows: ["Vincent native V9B CPU validation"]', continuation_workflow)
        self.assertIn("types: [completed]", continuation_workflow)
        self.assertIn("github.event.workflow_run.conclusion == 'success'", continuation_workflow)
        self.assertIn("python3 scripts/vincent_native_v9b_continuation.py dispatch", continuation_workflow)

    def test_malformed_parent_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003"), "not-a-run-id"))


if __name__ == "__main__":
    unittest.main()

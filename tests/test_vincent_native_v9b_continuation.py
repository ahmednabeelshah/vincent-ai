import ast
import unittest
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
            }
        ] if index == 2 else []
        return {"stage_index": index, "last_parent_run_id": parent, "receipts": prior + [receipt]}

    def test_h003_uses_validated_batched_greedy_path(self):
        source = Path("scripts/vincent_native_v9b.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        function = next(node for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name == "run_h003")
        calls = [node for node in ast.walk(function)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id == "batch_greedy"]
        self.assertEqual(len(calls), 1)
        batch = next(keyword.value.value for keyword in calls[0].keywords
                     if keyword.arg == "batch_size"
                     and isinstance(keyword.value, ast.Constant))
        self.assertEqual(batch, 4)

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

    def test_malformed_parent_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003"), "not-a-run-id"))


if __name__ == "__main__":
    unittest.main()

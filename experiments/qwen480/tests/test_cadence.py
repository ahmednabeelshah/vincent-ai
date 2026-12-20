"""Offline scenario checks; no weights or controller calls."""
import copy
import json
import unittest
from pathlib import Path

from q480 import MODEL_REPO, PINNED_REVISION
from q480.cadence import assess


def fixture():
    return {"repo": MODEL_REPO, "revision": PINNED_REVISION, "stage": "full", "complete": True,
            "generated_token_ids": [1, 2, 3],
            "official_module_comparison": {"layers_compared": 186, "layers_bit_identical": 186},
            "env": {"github_run_id": "fixture"},
            "per_token": [{"step": 1, "input_tokens": 4, "network_bytes": 100, "seconds": 10},
                          {"step": 2, "input_tokens": 1, "network_bytes": 20, "seconds": 2},
                          {"step": 3, "input_tokens": 1, "network_bytes": 20, "seconds": 2}]}


class CadenceTests(unittest.TestCase):
    def test_optimistic_math_and_no_admission_even_if_fits(self):
        result = assess(fixture(), 6, 1, 5)
        self.assertEqual(result["projected_transfer_bytes"], 175)
        self.assertEqual(result["projected_transfer_seconds"], 17.5)
        self.assertTrue(result["scenario_meets_transfer_deadline"])
        self.assertEqual(result["optimistic_max_generated_tokens"], 34)
        self.assertTrue(result["controller_admission"].startswith("BLOCKED"))

    def test_rejects_unverified_or_layer_only_evidence(self):
        for change in ({"complete": False}, {"stage": "layer"},
                       {"revision": "wrong"}, {"official_module_comparison": {}}):
            data = fixture()
            data.update(change)
            with self.assertRaises(ValueError):
                assess(data, 100, 15)
        bad = copy.deepcopy(fixture())
        bad["per_token"][1]["seconds"] = float("nan")
        with self.assertRaises(ValueError):
            assess(bad, 5, 1)

    def test_full_cache_never_means_qualified(self):
        result = assess(fixture(), 100, 1, 999)
        self.assertIsNone(result["optimistic_max_generated_tokens"])
        self.assertTrue(result["controller_admission"].startswith("BLOCKED"))

    def test_negative_capacity_and_bad_deadline_rejected(self):
        for args in ((0, 15, 0), (100, -1, 0), (100, 15, -1), (100, float("inf"), 0)):
            with self.assertRaises(ValueError):
                assess(fixture(), *args)

    def test_historical_receipt_blocks_both_cycles(self):
        path = Path(__file__).resolve().parents[3] / "docs/qwen480/receipts/004b-ten-tokens-sdpa.json"
        data = json.loads(path.read_text())
        for minutes in (15, 30):
            for capacity_mib in (512, 8192, 8704):
                result = assess(data, 100, minutes, capacity_mib << 20)
                self.assertFalse(result["scenario_meets_transfer_deadline"])
                self.assertTrue(result["controller_admission"].startswith("BLOCKED"))


if __name__ == "__main__":
    unittest.main()

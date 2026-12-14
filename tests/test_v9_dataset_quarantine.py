import unittest
from vincent.neural_fusion.v9_dataset_quarantine import (
    COT, FINO, GEMINI, inspect_samples, readiness,
)
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def sample(q, a="2"):
    return FINO, "train", {"Open-ended Verifiable Question": q, "Ground-True Answer": a}


class DatasetPreparation(unittest.TestCase):
    def inspect(self, rows):
        return inspect_samples(rows, ["Test question"], VincentNeutralTokenizer([]))

    def test_registry(self):
        rows = readiness()
        self.assertEqual(len(rows), 29)
        self.assertEqual(sum(r.get("general_phase_locked", False) for r in rows), 26)
        self.assertFalse(any(r["admitted"] for r in rows))

    def test_cross_source(self):
        rows = [sample("How much?"), (COT, "SFT", {"Question": "HOW  MUCH?", "Final_response": "2"}),
                sample("Ｔｅｓｔ question"), sample("one"), sample("ONE", "1")]
        report = self.inspect(rows)
        self.assertEqual(report, self.inspect(reversed(rows)))
        counts = report["counts"]
        self.assertEqual((counts["protected"], counts["conflict"], counts["duplicate"]), (1, 2, 1))
        self.assertGreater(counts["tokens"], 0)
        self.assertFalse(report["admitted"])

    def test_no_truncation(self):
        report = self.inspect([sample("q"*600), sample("<|vincent_end|>"),
                               (COT, "RL", {}), (GEMINI, "train", {"messages": []})])
        self.assertEqual(report["counts"], {"invalid_or_locked": 3, "duplicate": 0, "overlength": 1})

    def test_missing_protection(self):
        with self.assertRaises(ValueError):
            inspect_samples([sample("x")], [], VincentNeutralTokenizer([]))

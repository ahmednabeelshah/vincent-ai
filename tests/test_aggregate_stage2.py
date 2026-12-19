"""The aggregation rule must reject an arm that wins on average but loses on one seed."""
import json
import tempfile
import unittest
from pathlib import Path

from vincent.unified.aggregate_stage2 import aggregate


def put(d, name, seed, proc, final=None, p4=None):
    r = {"greedy_process_em": proc, "greedy_final_only_em": final if final is not None else proc,
         "verified_pass_at_4": p4 if p4 is not None else proc, "max_cell_repeat": 1.0}
    (d / f"arm_{name}_s{seed}.json").write_text(json.dumps(r))


class AggregateTests(unittest.TestCase):
    def test_every_seed_must_win_and_mean_must_clear_min_gain(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for s in (0, 1):
                put(d, "control", s, 0.40)
            put(d, "frontier", 0, 0.50); put(d, "frontier", 1, 0.39)          # mean +0.045 but seed 1 loses
            put(d, "fail_cell_fresh", 0, 0.41); put(d, "fail_cell_fresh", 1, 0.42)   # all positive, mean 0.015 < 0.02
            out = aggregate(d)
            self.assertFalse(out["arms"]["frontier"]["process_em"]["retained"])
            self.assertFalse(out["arms"]["fail_cell_fresh"]["process_em"]["retained"])
            put(d, "frontier", 1, 0.45)
            self.assertTrue(aggregate(d)["arms"]["frontier"]["process_em"]["retained"])


if __name__ == "__main__":
    unittest.main()

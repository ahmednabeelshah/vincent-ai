"""Independent stability contract for very small nonzero pass probabilities."""
import math
import unittest
# Load the pure metric module without triggering optional adapter dependencies.
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    "vincent_candidate_metrics", Path(__file__).resolve().parents[2] / "vincent/benchmarks/metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
pass_at_k = metrics.pass_at_k
mean_pass_at_k = metrics.mean_pass_at_k


class PassAtKPrecision(unittest.TestCase):
    def test_small_exact_combinatorics(self):
        for n in range(1, 20):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    expected = 1 - math.comb(n-c, k) / math.comb(n, k)
                    self.assertAlmostEqual(pass_at_k(n, c, k), expected, places=13)
        self.assertIsNone(mean_pass_at_k([], 1))
        with self.assertRaises(ValueError):
            pass_at_k(1, 2, 1)

    def test_nonzero_small_probability(self):
        for n in (10**16, 10**18):
            self.assertTrue(math.isclose(pass_at_k(n, 1, 1), 1/n, rel_tol=1e-12))
            self.assertTrue(math.isclose(pass_at_k(n, 1, 2), 2/n, rel_tol=1e-12))

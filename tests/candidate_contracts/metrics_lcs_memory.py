"""Independent exactness and bounded auxiliary-memory contract for LCS."""
import itertools
import tracemalloc
import unittest
# Load the pure metric module without triggering optional adapter dependencies.
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    "vincent_candidate_metrics", Path(__file__).resolve().parents[2] / "vincent/benchmarks/metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
_lcs = metrics._lcs
rouge_l_tokens = metrics.rouge_l_tokens


class LCSMemory(unittest.TestCase):
    def test_exhaustive_small_sequences(self):
        seqs = [p for n in range(5) for p in itertools.product("ab", repeat=n)]
        for a in seqs:
            subs = {tuple(a[i] for i in range(len(a)) if mask >> i & 1)
                    for mask in range(1 << len(a))}
            for b in seqs:
                other = {tuple(b[i] for i in range(len(b)) if mask >> i & 1)
                         for mask in range(1 << len(b))}
                self.assertEqual(_lcs(a, b), max(map(len, subs & other)))
        self.assertAlmostEqual(rouge_l_tokens(["a", "b"], ["a", "c", "b"]), 0.8)

    def test_auxiliary_memory_shorter_dimension(self):
        a, b = ("a", "b"), ("a", "b") * 10000
        tracemalloc.start()
        try:
            self.assertEqual(_lcs(a, b), 2)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 64 * 1024)

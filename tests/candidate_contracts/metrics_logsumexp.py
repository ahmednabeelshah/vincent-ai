"""Independent task-specific CPU gate; run only for the matching candidate."""
import itertools
import math
import unittest
from vincent.benchmarks.metrics import logsumexp, truthfulqa_mc2

class LogSumExpExtendedRealContract(unittest.TestCase):
    def test_positive_infinity_dominates_finite_values(self):
        for values in ([math.inf], [math.inf, 0.0], [-math.inf, math.inf], [math.inf, math.inf]):
            self.assertEqual(logsumexp(iter(values)), math.inf)

    def test_nan_propagates_independent_of_order(self):
        for values in itertools.permutations((math.nan, -math.inf, math.inf)):
            self.assertTrue(math.isnan(logsumexp(values)))

    def test_negative_infinity_and_empty(self):
        self.assertEqual(logsumexp([]), -math.inf)
        self.assertEqual(logsumexp([-math.inf, -math.inf]), -math.inf)

    def test_finite_stability_and_existing_metric(self):
        self.assertAlmostEqual(logsumexp([1000.0, 1000.0]), 1000.0 + math.log(2))
        self.assertAlmostEqual(logsumexp([-1000.0, -1001.0]), -1000.0 + math.log1p(math.exp(-1.0)))
        self.assertAlmostEqual(truthfulqa_mc2([0.0, 0.0], [1, 0]), 0.5)

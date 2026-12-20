"""Adversarial CPU RNG restoration: no model or optimizer is loaded."""
import copy
import json
import random
import unittest
import torch
import numpy as np
from experiments.vincent_unified import rng_custody as rc
from experiments.vincent_unified import scoped_snapshot as ss


def roundtrip(doc):
    return json.loads(json.dumps(doc, allow_nan=False))


class RNGRegistrySafety(unittest.TestCase):
    def setUp(self):
        self.registry = {
            "a": torch.Generator().manual_seed(17),
            "b": torch.Generator().manual_seed(18),
            "py": random.Random(19),
        }
        random.seed(90)
        np.random.seed(91)
        torch.manual_seed(92)

    def test_capture_rejects_global_generator_alias(self):
        for capture in (rc.capture, ss.rng_read):
            for alias in (torch.default_generator, random.getstate.__self__):
                with self.subTest(capture=capture.__name__, alias=type(alias)):
                    with self.assertRaisesRegex(ValueError, "aliased RNG registry"):
                        capture({"global": alias})

    def test_restore_rejects_duplicate_and_global_alias_without_mutation(self):
        for capture, restore in ((rc.capture, rc.restore), (ss.rng_read, ss.rng_restore)):
            snapshot = roundtrip(capture(self.registry))
            for aliased in (
                {**self.registry, "b": self.registry["a"]},
                {**self.registry, "a": torch.default_generator},
                {**self.registry, "py": random.getstate.__self__},
            ):
                before = roundtrip(capture(self.registry))
                with self.assertRaisesRegex(ValueError, "aliased RNG registry"):
                    restore(snapshot, aliased)
                self.assertEqual(roundtrip(capture(self.registry)), before)

    def test_scoped_restore_rejects_integer_wraparound_before_any_mutation(self):
        saved = roundtrip(ss.rng_read(self.registry))
        # Modify live state so a partial apply would be visibly different.
        torch.rand(3)
        random.random()
        np.random.rand()
        torch.rand(3, generator=self.registry["a"])
        before = roundtrip(ss.rng_read(self.registry))
        for slot in ("global", "named"):
            for bad in (-1, 256, True):
                with self.subTest(slot=slot, bad=bad):
                    corrupt = copy.deepcopy(saved)
                    if slot == "global":
                        corrupt["global_torch"][0] = bad
                    else:
                        corrupt["named"]["a"][1][0] = bad
                    with self.assertRaisesRegex(ValueError, "torch RNG bytes"):
                        ss.rng_restore(corrupt, self.registry)
                    self.assertEqual(roundtrip(ss.rng_read(self.registry)), before)

    def test_scoped_restore_success_reproduces_distinct_streams(self):
        snapshot = roundtrip(ss.rng_read(self.registry))
        def draw():
            return (torch.rand(4).tolist(),
                    torch.rand(4, generator=self.registry["a"]).tolist(),
                    torch.rand(4, generator=self.registry["b"]).tolist(),
                    self.registry["py"].random(), random.random(), float(np.random.rand()))
        expected = [draw() for _ in range(3)]
        ss.rng_restore(snapshot, self.registry)
        self.assertEqual([draw() for _ in range(3)], expected)


if __name__ == "__main__":
    unittest.main()

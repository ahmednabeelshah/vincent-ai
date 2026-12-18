import json
import random
import unittest
import numpy as np
import torch
from . import rng_custody as rc

class RNG(unittest.TestCase):
    def test_json_roundtrip_exact_streams(self):
        random.seed(123);np.random.seed(456);torch.manual_seed(789)
        registry={"py":random.Random(31),"np":np.random.default_rng(72),
                  "mt":np.random.Generator(np.random.MT19937(81)),
                  "torch":torch.Generator().manual_seed(93)}
        def draw():
            return (random.gauss(0,1),float(np.random.normal()),torch.rand(4).tolist(),
                    registry["py"].gauss(0,1),registry["np"].integers(0,100,4).tolist(),
                    registry["mt"].integers(0,100,4).tolist(),
                    torch.rand(4,generator=registry["torch"]).tolist())
        draw() # exercise cached Gaussian
        state=json.loads(json.dumps(rc.capture(registry),allow_nan=False))
        expected=[draw() for _ in range(3)]
        rc.restore(state,registry)
        self.assertEqual([draw() for _ in range(3)],expected)
        before=rc.capture(registry)
        with self.assertRaises(ValueError):rc.restore(state,{"py":registry["py"]})
        self.assertEqual(rc.capture(registry),before)

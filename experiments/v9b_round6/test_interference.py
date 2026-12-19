import unittest
import torch

from experiments.v9b_engine.workload import tensors
from experiments.v9b_round5.fixture import synthetic
from .interference import inspect_pair, _cosines


class Interference(unittest.TestCase):
    def test_finite_and_disconnected(self):
        a={"a":torch.tensor([1.,2.]),"b":torch.zeros(1)}
        result=_cosines(a,{k:-v for k,v in a.items()})
        self.assertEqual(result["a"]["cosine"],-1)
        self.assertTrue(result["a"]["conflict"])
        self.assertIsNone(result["b"]["cosine"])

    def test_layer_coverage_and_immutability(self):
        m,_,rows=synthetic()
        m.eval()
        before=tensors(m.state_dict().items())
        result=inspect_pair(m,rows.current[0],rows.replay[0],lambda:None)
        self.assertEqual(len(result["routers_vs_auxiliary"]),3)
        self.assertEqual(result["tensors"],len(list(m.parameters())))
        self.assertEqual(tensors(m.state_dict().items()),before)
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_foreign_split(self):
        m,_,rows=synthetic()
        with self.assertRaises(ValueError):
            inspect_pair(m.eval(),rows.dev[0],rows.replay[0],lambda:None)

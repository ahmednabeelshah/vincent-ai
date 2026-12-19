"""CPU fixtures for native representation diagnosis; no private model access."""
import unittest
import torch
from experiments.vincent_unified.upstream_diagnostic import fresh_pairs, pair_separation, gates, gradient_summary
from experiments.vincent_unified.durable_pair_design import pair_indices, paired_rows

class DiagnosticTests(unittest.TestCase):
    def test_fresh_pairs_disjoint(self):
        a=fresh_pairs()
        self.assertEqual(len(a),16)
        self.assertEqual(len(pair_indices(a)),8)
        self.assertEqual(a,fresh_pairs())
        old=[r for split in ("train","development","challenge") for r in paired_rows(split)]
        self.assertFalse({r.identity for r in old}&{r.identity for r in a})
        self.assertFalse({r.pair for r in old}&{r.pair for r in a})
    def test_separation_identical(self):
        d=pair_separation(fresh_pairs(),torch.ones(16,4))
        self.assertEqual(d["overall"],dict(pairs=8,identical=8,mean_relative_distance=0.))
        self.assertEqual(d["trading"]["pairs"],2)
    def test_separation_opposite(self):
        rows=fresh_pairs()
        v=torch.tensor([[1.,0.] if r.answer=="Y" else [-1.,0.] for r in rows])
        self.assertAlmostEqual(pair_separation(rows,v)["overall"]["mean_relative_distance"],2.)
    def test_bad_coverage(self):
        with self.assertRaises(ValueError):pair_separation(fresh_pairs(),torch.zeros(15,2))
        with self.assertRaises(ValueError):pair_separation(fresh_pairs(),torch.full((16,2),float("nan")))
    def test_gate(self):
        self.assertTrue(torch.allclose(gates(torch.tensor([0.]),1),torch.tensor([.5])))
        z=gates(torch.tensor([0.,2.,1.]),2)
        self.assertEqual(float(z[0]),0.)
        self.assertAlmostEqual(float(z.sum()),1.)
        self.assertTrue(torch.allclose(gates(torch.tensor([0.,1.]),2),torch.tensor([0.,1.]).softmax(-1)))
    def test_gradients(self):
        result=gradient_summary({"a":torch.tensor([1.,0.]),"b":torch.tensor([-1.,0.]),
                                 "c":torch.tensor([0.,1.]),"d":torch.zeros(2)})
        self.assertEqual(result["comparisons"],3)
        self.assertEqual(result["conflicts"],1)
        self.assertEqual(result["undefined"],3)
        self.assertEqual(result["cosines"]["a__b"],-1.)
        self.assertIsNone(result["cosines"]["a__d"])

if __name__=="__main__":unittest.main()

"""SGCA mechanism contracts; synthetic CPU fixture only."""
import unittest
import torch
from experiments.sgca.experiment import (LowRankAbsorber, NativeMLP, apply_alignment,
    centered_cka, gradient_projection, int8_roundtrip, make_panel,
    orthogonal_alignment, train_classifier)

class SGCAContracts(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_panels_are_deterministic_and_seed_separated(self):
        x1,y1=make_panel("arithmetic",128,11); x2,y2=make_panel("arithmetic",128,11)
        x3,y3=make_panel("arithmetic",128,12)
        self.assertTrue(torch.equal(x1,x2)); self.assertTrue(torch.equal(y1,y2))
        self.assertFalse(torch.equal(x1,x3)); self.assertEqual(tuple(x1.shape),(128,32))
    def test_centered_cka_on_aligned_probes(self):
        g=torch.Generator().manual_seed(9); x=torch.randn((160,12),generator=g)
        q,_=torch.linalg.qr(torch.randn((12,12),generator=g))
        self.assertAlmostEqual(centered_cka(x,x@q),1.0,places=5)
    def test_orthogonal_alignment(self):
        g=torch.Generator().manual_seed(7); source=torch.randn((256,12),generator=g)
        q,_=torch.linalg.qr(torch.randn((12,12),generator=g)); target=source@q+0.3
        aligned=apply_alignment(source,orthogonal_alignment(source,target))
        self.assertLess(float((aligned-target).abs().max()),1e-4)
    def test_gradient_projection(self):
        projected,dot=gradient_projection([torch.tensor([-1.,2.])],[torch.tensor([1.,0.])])
        self.assertLess(dot,0.0)
        self.assertAlmostEqual(float(torch.dot(projected[0],torch.tensor([1.,0.]))),0.0,places=6)
    def test_low_rank_leaf_optimizer_and_fold_parity(self):
        torch.manual_seed(2); parent=NativeMLP().eval()
        candidate=LowRankAbsorber(parent,{"fc2":4},3)
        params=list(candidate.A.values())+list(candidate.B.values())
        self.assertTrue(all(p.is_leaf and p.grad_fn is None for p in params))
        opt=torch.optim.AdamW(params,lr=1e-2); x=torch.randn((32,32))
        candidate(x).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in params)); opt.step()
        folded=candidate.fold()
        with torch.no_grad():
            self.assertTrue(torch.allclose(candidate(x),folded(x),atol=1e-6,rtol=1e-6))
        self.assertEqual(sum(p.numel() for p in params),256)
        self.assertEqual(set(folded.state_dict()),set(parent.state_dict()))
    def test_parameter_matched_localized_and_unlocalized(self):
        parent=NativeMLP()
        one=LowRankAbsorber(parent,{"fc1":4},5)
        both=LowRankAbsorber(parent,{"fc1":2,"fc2":2},5)
        count=lambda m:sum(p.numel() for p in list(m.A.values())+list(m.B.values()))
        self.assertEqual(count(one),count(both))
    def test_int8_roundtrip(self):
        w=torch.randn((32,32)); restored,error=int8_roundtrip(w)
        self.assertEqual(restored.shape,w.shape); self.assertTrue(torch.isfinite(restored).all())
        self.assertGreaterEqual(error,0.0); self.assertLess(error,0.02)
    def test_training_updates_parameters(self):
        torch.manual_seed(4); x,y=make_panel("logic",128,4); model=NativeMLP()
        before=[p.detach().clone() for p in model.parameters()]
        losses=train_classifier(model,x,y,steps=3,seed=8)
        self.assertEqual(len(losses),3)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.parameters())))

if __name__=="__main__": unittest.main()

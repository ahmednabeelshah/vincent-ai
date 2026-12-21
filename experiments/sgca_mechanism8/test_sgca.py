import copy
import unittest
import torch
from experiments.sgca_mechanism8.experiment import (
    create, groups, group_keys, panel, multi, cka, alignment, align, capture,
    patch, candidate, params_of, verify_fold, fit_absorption, LowRankLinear,
)

class SGCAContracts(unittest.TestCase):
    def test_group_disjointness(self):
        sets=[set(group_keys(v).tolist()) for v in groups()]
        self.assertEqual([len(s) for s in sets],[84,26,26])
        self.assertFalse(any(sets[i]&sets[j] for i in range(3) for j in range(i)))
    def test_seeded_leaf_zero_init_and_fold(self):
        p=create(2).requires_grad_(False).eval()
        x,y=multi(groups()[1])
        m=candidate(p,0,7)
        self.assertTrue(torch.equal(p(x)["logits"],m(x)["logits"]))
        a=params_of(m)
        self.assertEqual(sum(v.numel() for v in a),576)
        self.assertTrue(all(v.is_leaf for v in a))
        m(x)["logits"].square().mean().backward()
        self.assertTrue(all(v.grad is not None for v in a))
        with torch.no_grad(): m.layers[0].attn.o_proj.B.normal_(0,.02)
        f,rec=verify_fold(m,p,0,(x,y),panel(groups()[1],3))
        self.assertLessEqual(rec["max_abs_logit_error"],2e-5)
        self.assertTrue(rec["untouched_parent_tensors"])
        self.assertEqual(rec["folded_parameter_count"],rec["native_parameter_count"])
        self.assertFalse(any(isinstance(v,LowRankLinear) for v in f.modules()))
    def test_centered_cka_and_mapping(self):
        g=torch.Generator().manual_seed(8)
        x=torch.randn(50,12,generator=g)
        q=torch.linalg.qr(torch.randn(12,12,generator=g))[0]
        y=x@q+4
        self.assertAlmostEqual(cka(x,y),1.,places=5)
        torch.testing.assert_close(align(x,alignment(x,y)),y,atol=1e-5,rtol=1e-5)
        with self.assertRaises(ValueError): alignment(torch.ones(5,2),torch.ones(5,2))
    def test_patch_identity_no_mutation(self):
        p=create(4).requires_grad_(False).eval()
        x,y=panel(groups()[1],0)
        before={k:v.clone() for k,v in p.state_dict().items()}
        h,z=capture(p,x,1)
        got=patch(p,x,y,1,h)
        expected=(z[:,32:36].argmax(-1)+32==y).int()
        self.assertTrue(torch.equal(got,expected))
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in p.state_dict().items()))
        self.assertTrue(all(not l._forward_hooks for l in p.layers))
    def test_frozen_int8_and_independent_candidates(self):
        p=create(9).requires_grad_(False)
        a,b=candidate(p,0,6),candidate(p,0,6)
        self.assertTrue(all(torch.equal(v,w) for v,w in zip(params_of(a),params_of(b))))
        self.assertTrue(all(v.data_ptr()!=w.data_ptr() for v,w in zip(params_of(a),params_of(b))))
        with torch.no_grad(): params_of(a)[1].fill_(.4)
        self.assertFalse(torch.equal(params_of(a)[1],params_of(b)[1]))
        self.assertTrue(all(not v.requires_grad for v in p.parameters()))
        self.assertTrue(all(peer.weight_q.dtype==torch.int8 for _,peer in p.iter_peers()))
if __name__=="__main__": unittest.main()

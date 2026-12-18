import unittest
import torch
from torch.nn import functional as F
from .trace_objective import trace_loss

class TraceObjective(unittest.TestCase):
    def test_final_parity_and_trace_credit(self):
        torch.manual_seed(9319)
        labels=torch.tensor([[2,3,4,1,5],[1,4,3,2,0]])
        a=torch.tensor([[False,False,False,True,True]]*2)
        t=torch.tensor([[False,False,True,False,False]]*2)
        z=torch.randn(2,5,6,requires_grad=True)
        aux=torch.tensor(.3)
        kw=dict(output={"logits":z,"aux_loss":aux},labels=labels,answer_mask=a,trace_mask=t,
                verified=torch.tensor([True,True]))
        baseline=F.cross_entropy(z[:,:-1].contiguous().view(-1,6),
                          labels.masked_fill(~a,-100)[:,1:].contiguous().view(-1),ignore_index=-100)+.01*aux
        alone=trace_loss(**kw,mode="final_only")
        self.assertTrue(torch.equal(alone["loss"],baseline))
        ga=torch.autograd.grad(alone["loss"],z,retain_graph=True)[0]
        joint=trace_loss(**kw,mode="joint")
        gj=torch.autograd.grad(joint["loss"],z,retain_graph=True)[0]
        prim=trace_loss(**kw,mode="primitive_only")
        gp=torch.autograd.grad(prim["loss"],z)[0]
        self.assertEqual(torch.count_nonzero(ga[:,1]).item(),0)
        self.assertGreater(torch.count_nonzero(gj[:,1]).item(),0)
        self.assertEqual(torch.count_nonzero(gp[:,2:]).item(),0)
        self.assertEqual(torch.count_nonzero(gj[:,0]).item(),0)
        self.assertEqual((joint["answer_labels"],joint["trace_labels"]),(4,2))
        with self.assertRaises(ValueError): trace_loss(**(kw|{"verified":torch.tensor([False,True])}),mode="joint")
        with self.assertRaises(ValueError): trace_loss(**(kw|{"trace_mask":a}),mode="joint")

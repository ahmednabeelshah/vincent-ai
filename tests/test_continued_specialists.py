import unittest
import torch

from experiments.specialist_curriculum import Expert, inputs
from experiments.continued_specialists import (
    Continuation, WEAK, FAMILIES, new_panel, old_ids, transition_weights,
    program_panel, chain, apply_op, decode,
)


class ContinuationTests(unittest.TestCase):
    def test_exact_initialization(self):
        parent=Expert(72).eval()
        x=inputs("divide_digit",[(432,7),(843,3)],3)
        for enabled in (False,True):
            child=Continuation(72,parent,enabled).eval()
            with torch.no_grad():
                torch.testing.assert_close(child(x),parent(x),rtol=0,atol=0)
                self.assertEqual(child(x,True)[1].shape,(2,4,10))

    def test_feedback_grad_and_causality(self):
        m=Continuation(72,Expert(72),True)
        x=inputs("multiply_digit",[(432,7),(843,3)],3)
        pred,aux=m(x,True)
        (pred.square().mean()+aux.square().mean()).backward()
        self.assertIsNotNone(m.gate.grad)
        self.assertTrue(torch.isfinite(m.gate.grad))
        with torch.no_grad():
            m.gate.fill_(.4)
            changed=x.clone()
            changed[:,-1,:]=(changed[:,-1,:]+1)%10
            torch.testing.assert_close(m(x)[:,:-1],m(changed)[:,:-1])

    def test_new_split_firewall(self):
        for task in WEAK:
            for w in (3,4,5,6,7):
                seen=old_ids(task,w)
                for phase in (["train"] if w<=5 else [])+(["dev"] if w<=6 else [])+["fresh"]:
                    p=new_panel(task,w,phase)
                    self.assertEqual(len(p),len(set(p)))
                    self.assertFalse(seen.intersection(p))
                    seen.update(p)
            with self.assertRaises(ValueError):
                new_panel(task,6,"train")

    def test_coverage_sampler(self):
        for task in WEAK:
            rows=new_panel(task,3,"train")
            weights,n=transition_weights(task,rows,3)
            self.assertEqual(len(weights),len(rows))
            self.assertGreater(n,10)
            self.assertTrue((weights>0).all())

    def test_program_panels_and_serialization(self):
        for f,g in FAMILIES:
            for w in (5,6,7):
                rows=program_panel((f,g),w,16)
                self.assertEqual(len(set(rows)),16)
                for a,b,c in rows:
                    mid=apply_op(f,a,b)
                    self.assertTrue(10**(w-1)<=mid<10**w)
                    self.assertGreaterEqual(apply_op(g,mid,c),0)
        self.assertEqual(decode("addition",[6,5,4,0]),456)
        self.assertEqual(decode("divide_digit",[0,4,5,6]),456)

    def test_invalid_intermediate_is_failure(self):
        class Constant(torch.nn.Module):
            def forward(self,x):
                return torch.nn.functional.one_hot(torch.zeros(x.shape[:2],dtype=torch.long),10).float()
        rows=program_panel(("addition","subtraction"),5,8)
        self.assertEqual(chain(Constant(),Constant(),("addition","subtraction"),5,rows),[False]*8)

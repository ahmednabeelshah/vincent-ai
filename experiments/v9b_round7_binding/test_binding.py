import os,unittest
if os.getenv("GITHUB_ACTIONS")=="true":
    from experiments.v9b_engine.resources import enter
    print("R7_BINDING_RESOURCE",enter(threads=2,limit=4*1024**3),flush=True)
import torch
from .binding import divergence,loss_components,objective
from experiments.v9b_round5.curriculum import make_row
from experiments.v9b_round5.learning import objective as reference,ARMS
from experiments.v9b_engine.workload import fixture,tensors
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tok=VincentNeutralTokenizer.train(["Start with 2. Add 3.","ANSWER: 5","ANSWER: 7"],num_merges=0)
    def row(self,value,split="train",prompt="Start with 2. Add 3."):
        return make_row(self.tok,dict(id="synthetic-binding",messages=[dict(role="user",content=prompt),dict(role="assistant",content="ANSWER: "+value)],provenance=dict(split=split,source_kind="generated_reference",family="add")),128)
    def test_first_divergence(self):
        a,b=self.row("5"),self.row("7")
        i,good,bad=divergence(self.tok,a,b)
        self.assertEqual(self.tok.decode([good]),"5")
        self.assertEqual(self.tok.decode([bad]),"7")
        for foil in (self.row("5"),self.row("7","validation"),self.row("7",prompt="Other prompt.")):
            with self.assertRaises(ValueError): divergence(self.tok,a,foil)
    def test_contrast_direction(self):
        z=torch.tensor([[.2,.3,.4],[.5,.4,.2],[.5,.2,.1]],requires_grad=True)
        target=torch.tensor([0,1,2]); tags=["header","value","eos"]
        a,_=loss_components(z,target,tags,"balanced",(1,1,0))
        g1=torch.autograd.grad(a,z)[0]
        b,_=loss_components(z,target,tags,"contrast",(1,1,0))
        g2=torch.autograd.grad(b,z)[0]
        self.assertLess(float(g2[1,1]),float(g1[1,1]))
        self.assertGreater(float(g2[1,0]),float(g1[1,0]))
        self.assertTrue(torch.equal(g1[[0,2]],g2[[0,2]]))
        with self.assertRaises(ValueError):loss_components(z,target,tags,"contrast",(0,0,1))
    def test_control_native_exact(self):
        m,_=fixture(.03,261217); row=self.row("5"); foil=self.row("7")
        a,ce1=reference(m,row,ARMS["control"],row.phase,(0,1,2),reference=True)
        a.backward(); g1=tensors((n,p.grad) for n,p in m.named_parameters())
        m.zero_grad(set_to_none=True)
        b,ce2,d=objective(m,row,self.tok,"control",foil)
        b.backward();g2=tensors((n,p.grad) for n,p in m.named_parameters())
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(ce1,ce2));self.assertEqual(g1,g2)
        self.assertTrue(torch.isfinite(d["margin"]))
if __name__=="__main__": unittest.main()

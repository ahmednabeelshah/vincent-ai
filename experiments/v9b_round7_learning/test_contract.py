import copy,unittest
import torch
from vincent.neural_fusion.vincent_native.generated_references import generate_reference_rows
from .semantic import verify,quarantine
from .protection import constrain,dot
from .dispatch import Pointwise,Stateful,mix,gates

class Contracts(unittest.TestCase):
    def test_semantics(self):
        rows=generate_reference_rows(3,1)
        self.assertTrue(all(verify(r)[0]=="verified" for r in rows))
        for r in rows:
            bad=copy.deepcopy(r);bad["messages"][1]["content"]+=" wrong"
            self.assertNotEqual(verify(bad)[0],"verified")
    def test_transitive_conflict(self):
        keep,c=quarantine([{"a"},{"a","b"},{"b"},{"c"},{"d"}],["1","1","2","3","4"],{"d"})
        self.assertEqual(keep,[3]);self.assertEqual(c["conflict"],3);self.assertEqual(c["blocked"],1)
    def test_multidomain(self):
        d=[torch.tensor([2.,-1.])]
        a=[torch.tensor([1.,0.])];b=[torch.tensor([-1.,1.])]
        self.assertTrue(dot(d,[(a[0]+b[0])/2])<=0)
        p=constrain(d,[a,b])
        self.assertTrue(all(dot(p,g)<=1e-10 for g in (a,b)))
    def test_dispatch_prefix(self):
        x=torch.randn(2,8,16);router=torch.nn.Linear(16,2)
        banks=[Pointwise(16,32),Stateful()]
        g=gates(x,router,1);a,_=mix(x,g,banks,True);b,_=mix(x,g,banks,False)
        self.assertTrue(torch.allclose(a,b,atol=2e-6,rtol=2e-5))
        y=x.clone();y[:,5:]+=50
        c,_=mix(y,gates(y,router,1),banks,True)
        self.assertTrue(torch.allclose(a[:,:5],c[:,:5],atol=2e-6,rtol=2e-5))

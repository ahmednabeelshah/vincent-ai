import unittest
import torch
from .cooperation import BankExchange,Toy
from .screen import panels

class TestExchange(unittest.TestCase):
    def test_identity_and_gradients(self):
        torch.manual_seed(11)
        m=BankExchange(16,4)
        p=torch.randn(2,3,9,16,requires_grad=True)
        g=torch.randn(2,3,9).softmax(-1)
        base=m(p,g,"off")
        self.assertTrue(torch.equal(base,m(p,g,"cross")))
        self.assertTrue(torch.equal(base,m(p,g,"self")))
        m(p,g,"cross").square().mean().backward()
        self.assertTrue(torch.isfinite(m.up.weight.grad).all())
        self.assertGreater(m.up.weight.grad.abs().sum().item(),0)
    def test_causality(self):
        m=BankExchange(16,4)
        torch.nn.init.normal_(m.up.weight)
        p=torch.randn(2,3,9,16)
        g=torch.randn(2,3,9).softmax(-1)
        before=m(p,g,"cross")
        p[:,2]+=100
        self.assertTrue(torch.equal(before[:,:2],m(p,g,"cross")[:,:2]))
    def test_disjoint(self):
        old,new,ret,transfer,compose=panels()
        tr={tuple(x[1:]) for x in torch.cat([old[0],new[0]]).tolist()}
        te={tuple(x[1:]) for x in torch.cat([ret[0],transfer[0],compose[0]]).tolist()}
        self.assertFalse(tr&te)
        self.assertEqual(len(tr|te),49)
        self.assertEqual(Toy()(old[0],"off").shape,(len(old[0]),7))

if __name__=="__main__":
    unittest.main()

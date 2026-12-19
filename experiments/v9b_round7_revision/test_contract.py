import unittest,torch,copy
from .structured import run
from .source_join import audit,key
from .constraint import project
from experiments.v9b_round7_learning.protection import dot
class Contracts(unittest.TestCase):
    def test_analytic(self):
        a=[torch.tensor([1.,0.])];b=[torch.tensor([-1.,1.])]
        r=project([torch.tensor([2.,-1.])],[a,b])
        self.assertTrue(all(dot(r,x)<0 for x in (a,b)))
        self.assertTrue(r[0].any())
    def test_opposed(self):
        a=[torch.tensor([1.,0.])];b=[-a[0]]
        r=project([torch.tensor([2.,1.])],[a,b])
        self.assertTrue(all(dot(r,x)<=1e-10 for x in (a,b)))
    def test_source_join(self):
        q="public fixture";a="ANSWER: 2"
        r=dict(id=key(q),messages=[dict(role="user",content=q),dict(role="assistant",content=a)],provenance=dict(split="train"))
        s=dict(prompt=q,response=a,split="train",meta=dict(variant="toy",params={"a":1}))
        self.assertEqual(audit([r],[s],{},set())["counts"],{"unsupported_grammar":1})
        v={"toy":lambda q,a,p:a=="ANSWER: 2" and p=={"a":1}}
        self.assertEqual(audit([r],[s],v,set())["counts"],{"verified":1})
        self.assertEqual(audit([r],[s],v,{key(q)})["counts"],{"denied":1})
        with self.assertRaises(ValueError):audit([r],[s,s],v,set())

import unittest
import torch
from .common import digest, frozen
from .communication import listen
from .pipeline import decode, batch_greedy
from test_native import fixture

class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model,self.tok=fixture(torch,137)
        self.base=frozen(self.model)
        self.q=["Short","A longer input","One","Check padding","Case five"]
        w=self.model.lm_head.weight.detach()
        self.heads=[w,w.roll(7,0),w]

    def test_exact_against_native_greedy(self):
        expected=[]
        for w in self.heads:
            def swap(module,args,output):
                return torch.nn.functional.linear(args[0],w)
            with listen([(self.model.lm_head,swap)]):
                expected.append(digest(batch_greedy(self.model,self.tok,self.q,max_new_tokens=6,batch_size=4)))
        self.assertNotEqual(expected[0],expected[1])
        for memory in (0,1,2048,1024**2):
            actual,stats=decode(self.model,self.tok,self.heads,self.q,memory,6)
            self.assertEqual(expected,actual)
            self.assertLessEqual(stats["peak_payload"],memory)
        self.assertGreater(stats["hits"],0)
        self.assertEqual(frozen(self.model),self.base)

    def test_live_training_or_bad_context(self):
        with self.assertRaises(ValueError):
            decode(self.model,self.tok,self.heads,["A"*512],1024,6)
        with self.assertRaises(ValueError):
            decode(self.model,self.tok,[self.heads[0].double()],self.q,1024,6)
        self.model.train()
        with self.assertRaises(ValueError):
            decode(self.model,self.tok,self.heads,self.q,1024,6)

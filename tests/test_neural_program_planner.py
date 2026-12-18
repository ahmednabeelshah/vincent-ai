import unittest
import torch
from experiments.neural_program_planner import (
    OPS, PAIRS, HELDOUT, TRAIN_PAIRS, PARTITIONS, MODES, NUM, Planner,
    dataset, tokenize, render, tensors, execute, plan_correct, plans,
)
from experiments.specialist_curriculum import inputs

class PlannerTests(unittest.TestCase):
    def test_structural_tokenization(self):
        row=render(("subtraction","multiply_digit"),(841,123,5,999),8,(0,1))
        ids,words=tokenize(row["text"])
        self.assertEqual(ids.count(NUM),4)
        self.assertEqual([words[p] for p in row["pointers"]],["841","123","5"])
        self.assertTrue(plan_correct([(row["ops"],row["pointers"])],[row])[0])

    def test_heldout_pair_firewall(self):
        self.assertFalse(set(HELDOUT)&set(TRAIN_PAIRS))
        self.assertEqual(set(PAIRS),set(HELDOUT)|set(TRAIN_PAIRS))
        for i in OPS:
            self.assertTrue(any(p[0]==i for p in TRAIN_PAIRS))
            self.assertTrue(any(p[1]==i for p in TRAIN_PAIRS))
        self.assertFalse(set(PARTITIONS["train"])&set(PARTITIONS["fresh"]))
        with self.assertRaises(ValueError): dataset("train",3,PAIRS)

    def test_fresh_disjoint_development(self):
        dev=dataset("dev",5,TRAIN_PAIRS)
        test=dataset("fresh",5,PAIRS)
        def ident(r): return tuple(r["pair"]),tuple(r["values"][:3])
        self.assertFalse({ident(r) for r in dev}&{ident(r) for r in test})
        self.assertEqual(len(test),1024)

    def test_planner_shapes_and_numeric_pointer_mask(self):
        rows=[render(("addition","subtraction"),(123,456,234,987),t,(0,1)) for t in (0,2,8)]
        x,_,_=tensors(rows)
        for mode in MODES:
            m=Planner(71,mode)
            o,p=m(x)
            self.assertEqual(o.shape,(3,2,4))
            self.assertEqual(p.shape,(3,3,x.size(1)))
            self.assertTrue(torch.gather(x,1,p.argmax(-1)).eq(NUM).all())
            self.assertEqual(len(plans(m,rows)),3)

    def test_predicted_intermediate_is_executed(self):
        class Fixed(torch.nn.Module):
            def __init__(self,digits):
                super().__init__()
                self.digits=digits
                self.seen=None
            def forward(self,x):
                self.seen=x.clone()
                z=torch.tensor(self.digits).expand(x.size(0),-1)
                return torch.nn.functional.one_hot(z,10).float()
        row=render(("multiply_digit","addition"),(123,2,456,987),0,(0,0))
        first,second=Fixed([4,3,2,0]),Fixed([5,4,3,0])
        bank={"multiply_digit":first,"addition":second}
        pred=[(row["ops"],row["pointers"])]
        self.assertEqual(execute(bank,pred,[row]),[345])
        self.assertTrue(torch.equal(second.seen,inputs("addition",[(234,456)],3)))
        incorrect=[(row["ops"],[row["pointers"][0]]*3)]
        self.assertEqual(execute(bank,incorrect,[row]),[None])

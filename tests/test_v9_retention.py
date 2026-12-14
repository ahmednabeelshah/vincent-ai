"""V9 CPU regression, with a tiny causal surrogate for optimizer wiring only."""
import unittest
import torch
from vincent.neural_fusion.v9_retention import compare, distill, traces, train_joint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gains = torch.nn.Parameter(torch.tensor([.1]))
        self.emb = torch.nn.Embedding(8, 8)

    def iter_peers(self):
        return enumerate([self]*27)

    def forward(self, x, labels=None):
        z = self.emb(x)*self.gains
        return dict(logits=z, loss=z.square().mean())


class TestRetention(unittest.TestCase):
    def test_shift(self):
        s = torch.randn(1,4,8,requires_grad=True)
        t = torch.randn_like(s,requires_grad=True)
        distill(s,t,torch.tensor([[-100,-100,1,-100]])).backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad[0,[0,2,3]].abs().sum(),0)
        self.assertGreater(s.grad[0,1].abs().sum(),0)

    def test_trace(self):
        tok = VincentNeutralTokenizer([])
        rows = traces(tok,[])
        self.assertEqual(len({tuple(r["input_ids"]) for r in rows}),256)
        self.assertTrue(all(any(i!=-100 for i in r["labels"]) for r in rows))

    def test_pair(self):
        rows = [dict(id=i,panel="p",family="f",expected="1",v7_correct=i<12,
                     v8_correct=i<9) for i in range(176)]
        new = [dict(r,v8_correct=r["id"]>=170) for r in rows]
        c = compare(new,rows)["overall"]
        self.assertEqual((c["regressions_vs_v8"],c["wins_vs_v7"]),(9,6))
        with self.assertRaises(ValueError):
            compare(new[:-1],rows)

    def test_schedule(self):
        tok = VincentNeutralTokenizer([])
        row = dict(input_ids=[1,2,3],labels=[-100,2,3],source_kind="test")
        student, teacher = Tiny(), Tiny()
        old = teacher.emb.weight.detach().clone()
        before = student.emb.weight.detach().clone()
        result = train_joint(student,teacher,tok,{0:[row],1:[row]},[row]*512,[row]*256)
        self.assertEqual(result["presentations"],1280)
        self.assertTrue(torch.equal(old,teacher.emb.weight))
        self.assertFalse(torch.equal(before,student.emb.weight))

import unittest
from experiments.vincent_unified.supervised_learning import (
    SKILLS, examples, training_pool, phase_policy, exact_counts, choose_stage)


class SupervisedLearning(unittest.TestCase):
    def test_large_pool_balanced_split(self):
        n,train=training_pool()
        self.assertEqual((n,len(train)),(2048,192))
        self.assertEqual(train,training_pool()[1])
        dev=examples("development");test=examples("challenge")
        seen=set()
        for rows in (train,dev,test):
            for skill in SKILLS:
                items=[r for r in rows if r.skill==skill]
                self.assertEqual(sum(r.answer=="Y" for r in items),len(items)//2)
            ids={r.identity for r in rows}
            self.assertEqual(len(ids),len(rows))
            self.assertFalse(seen&ids);seen|=ids
    def test_repairs_select_observed_failure(self):
        rows=examples("development")
        wrong=exact_counts(rows,[False]*len(rows),[False]*len(rows))
        self.assertEqual(phase_policy(wrong)["mode"],"answer_repair")
        incomplete=exact_counts(rows,[True]*len(rows),[False]*len(rows))
        self.assertEqual(phase_policy(incomplete)["mode"],"termination_repair")
        perfect=exact_counts(rows,[True]*len(rows),[True]*len(rows))
        self.assertEqual(phase_policy(perfect)["mode"],"weak_skill_repair")
        self.assertFalse(choose_stage(wrong,incomplete))
        self.assertTrue(choose_stage(wrong,perfect))
    def test_no_claim_from_missing_coverage(self):
        rows=examples("development")
        with self.assertRaises(ValueError):exact_counts(rows,[True],[True])
        with self.assertRaises(ValueError):exact_counts(rows,[False]*len(rows),[True]*len(rows))
    def test_cache_with_native_tokenizer(self):
        import torch
        from torch import nn
        from experiments.vincent_unified.supervised_native import cache_features,cached_score
        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
        tok=VincentNeutralTokenizer([])
        class Toy(nn.Module):
            max_seq_len=256
            def __init__(self):
                super().__init__()
                self.embed=nn.Embedding(tok.vocab_size,16)
                self.lm_head=nn.Linear(16,tok.vocab_size,bias=False)
            def forward(self,x):
                h=self.embed(x)
                return {"hidden":h,"logits":self.lm_head(h)}
        model=Toy()
        rows=examples("development")
        h,y=cache_features(model,tok,rows,lambda:None)
        self.assertEqual(h.shape,(24,3,16))
        self.assertEqual(y.shape,(24,3))
        q=cached_score(model,rows,h,y)
        self.assertEqual(q["tested"],24)

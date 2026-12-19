import unittest
from experiments.vincent_unified.autonomous_exploratory import examples,tokenize,eligible
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from experiments.vincent_unified.autonomous_native import bind_plan


class Exploratory(unittest.TestCase):
    def test_exact_oracles_and_semantic_separation(self):
        rows=examples()
        self.assertEqual(rows,examples())
        self.assertEqual([len(rows[p]) for p in ("train","dev","retention")],[6,4,4])
        flat=sum(rows.values(),[])
        self.assertEqual(len({r[1] for r in flat}),len(flat))
        for part in ("train","dev"):
            self.assertEqual(sorted(r[-1] for r in rows[part]),["L"]*(len(rows[part])//2)+["P"]*(len(rows[part])//2))
            for _,s,_,answer in rows[part]:
                side,entry,exit_,fee=map(int,s.split(":")[1:])
                self.assertEqual(answer,"P" if side*(exit_-entry)>fee else "L")
        for _,s,_,a in rows["retention"]:
            x,y=map(int,s.split(":")[1:]);self.assertEqual(a,"Y" if x>y else "N")

    def test_native_token_contract(self):
        for tok in (VincentNeutralTokenizer([]),VincentNeutralTokenizer.train(
                [x[2] for p in examples().values() for x in p]*3,num_merges=64)):
            plan,rows=bind_plan(tokenize(tok),parent="a"*64,source="b"*64,tokenizer=tok.sha256(),
                seed=1,arms=[dict(rank=r,lr=.001) for r in (4,8,16)],steps=6,max_ticks=21,max_bytes=2**24,
                context=128,vocab=tok.vocab_size,eos=tok.eos_token_id,generation_limit=3)
            for part in rows.values():
                for row in part:
                    self.assertEqual(row["ids"][-2:],[tok.special_to_id["<|vincent_end|>"],tok.eos_token_id])
                    self.assertEqual(row["labels"][:-3],[-100]*(len(row["ids"])-3))

    def test_loss_alone_cannot_claim_learning(self):
        b=dict(answer_exact=0,generated_exact=0,loss=4)
        ret=dict(answer_exact=2,generated_exact=1,loss=2)
        gain=dict(answer_exact=1,generated_exact=0,loss=3)
        self.assertTrue(eligible(b,gain,ret,ret))
        self.assertFalse(eligible(b,dict(b,loss=3),ret,ret))
        self.assertFalse(eligible(b,gain,ret,dict(ret,answer_exact=1)))
        self.assertFalse(eligible(b,gain,ret,dict(ret,loss=2.03)))

    def test_followup_objective_differs_only_on_delimiters(self):
        import torch
        from experiments.vincent_unified.autonomous_exploratory_followup import candidate_spec,loss_labels
        self.assertEqual(candidate_spec("capacity"),(8,False))
        self.assertEqual(candidate_spec("answer"),(4,True))
        y=torch.tensor([[-100,-100,25,6,2]])
        self.assertTrue(torch.equal(loss_labels(y,False),y))
        self.assertEqual(loss_labels(y,True).tolist(),[[-100,-100,25,-100,-100]])
        self.assertEqual(y.tolist(),[[-100,-100,25,6,2]])

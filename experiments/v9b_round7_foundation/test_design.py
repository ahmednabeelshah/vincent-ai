import unittest
from .design import probes,partition,paired,summarize_teacher
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
class Contract(unittest.TestCase):
    def test_probes(self):
        rows=[dict(family=str(f),expected=str(v),prompt=f"{f}-{v}") for f in range(12) for v in (0,1)]
        self.assertEqual(len(probes(rows)),12)
        self.assertTrue(all(a["family"]==b["family"] and a["expected"]!=b["expected"] for a,b in probes(rows)))
        with self.assertRaises(ValueError):probes(rows[:-1])
    def test_native_boundary(self):
        t=VincentNeutralTokenizer([])
        e=t.encode_chat([dict(role="user",content="Fictional 2+3?"),dict(role="assistant",content="ANSWER: -5.25")])
        tags=partition(t,e["input_ids"],e["prompt_tokens"])
        self.assertEqual(tags.count("header"),8)
        self.assertEqual(tags.count("value"),5)
        self.assertEqual(tags[-2:],["end_turn","eos"])
        with self.assertRaises(ValueError):partition(t,e["input_ids"][:-1],e["prompt_tokens"])
    def test_pair_and_teacher(self):
        self.assertEqual(paired([True,False],[False,True]),dict(n=2,correct=1,wins=1,losses=1))
        a=summarize_teacher([{"value":dict(n=2,hits=1,nll=4.)},{"value":dict(n=1,hits=1,nll=2.)}])
        self.assertEqual(a["value"],dict(n=3,hits=2,mean_nll=2.))
    def test_existing_qualification_groups(self):
        from vincent.neural_fusion.arithmetic_continuation import curriculum
        from vincent.neural_fusion.structured_arithmetic import make_curriculum
        from experiments.v9b_round7_disposable.design import qualification
        a,av,_=curriculum();b,bv=make_curriculum()
        pool=qualification(a,b,{r["messages"][0]["content"] for r in av+bv})
        self.assertEqual(len(probes(pool)),12)

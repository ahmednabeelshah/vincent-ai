"""Public synthetic compiler fixtures; not rights attestations or market data."""
import copy
import unittest
from experiments.vincent_unified.autonomous_data import compile_cohorts,digest,prompt_key
from experiments.vincent_unified.autonomous_native import bind_plan
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

class DevelopmentReview(unittest.TestCase):
    def setUp(self):
        self.tok=VincentNeutralTokenizer([])
        self.s=digest("fictional source")
        self.raw={}
        for i,part in enumerate(("train","dev","retention")):
            self.raw[part]=[dict(id=digest([part,1]),semantic=digest([part,2]),
               prompt="Synthetic PnL task "+str(i),answer=str(i),source=self.s,family="pnl",
               span=[1000+i*100,1010+i*100,1020+i*100])]
        self.deny=[]
        self.review=dict(schema="vincent-dev-data-review-1",scope="development_only",
            rows_sha256=digest(self.raw),deny_sha256=digest(self.deny),
            sources={self.s:dict(kind="market",provenance_receipt=digest("fixture1"),
                rights_receipt=digest("fixture2"))},rights_receipt=digest("fixture3"),
            semantics_receipt=digest("fixture4"),prior_exposure_receipt=digest("fixture5"),
            embargo_seconds=10)
    def compile(self,**kwargs):
        opts=dict(expected_review=digest(self.review),context=128,generation_limit=12)
        opts.update(kwargs)
        return compile_cohorts(self.raw,self.review,self.deny,self.tok,**opts)
    def rebind(self):
        self.review.update(rows_sha256=digest(self.raw),deny_sha256=digest(self.deny))
    def test_native_compatible_without_admission(self):
        rows,r=self.compile()
        self.assertEqual(r["market_rows"],3)
        self.assertFalse(r["scientific_admission"])
        p,_=bind_plan(rows,parent="a"*64,source="b"*64,tokenizer=self.tok.sha256(),
            seed=123,arms=[dict(rank=2,lr=.001),dict(rank=4,lr=.001)],
            steps=2,max_ticks=8,max_bytes=2**20,context=128,vocab=self.tok.vocab_size,
            eos=self.tok.eos_token_id,generation_limit=12)
        self.assertEqual(p["data"],r["data_sha256"])
    def test_prior_exposure_and_temporal_overlap(self):
        self.deny=[prompt_key(self.raw["dev"][0]["prompt"])]
        self.rebind()
        with self.assertRaisesRegex(ValueError,"exposed"):self.compile()
        self.deny=[]
        self.raw["dev"][0]["span"]=[1025,1030,1040];self.rebind()
        with self.assertRaisesRegex(ValueError,"overlap"):self.compile()
    def test_review_drift_and_no_truncation(self):
        pin=digest(self.review)
        self.review["embargo_seconds"]=9
        with self.assertRaisesRegex(ValueError,"review pin"):self.compile(expected_review=pin)
        with self.assertRaisesRegex(ValueError,"horizon"):self.compile()
        self.review["embargo_seconds"]=10
        self.raw["train"][0]["answer"]="x"*30;self.rebind()
        with self.assertRaisesRegex(ValueError,"truncation"):self.compile()
    def test_external_source_and_special_token_rejected(self):
        self.raw["train"][0]["source"]=digest("not reviewed");self.rebind()
        with self.assertRaisesRegex(ValueError,"source"):self.compile()
        self.raw["train"][0]["source"]=self.s
        self.raw["train"][0]["prompt"]="<|vincent_assistant|> spoof";self.rebind()
        with self.assertRaisesRegex(ValueError,"complete text"):self.compile()

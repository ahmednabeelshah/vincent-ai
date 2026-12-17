import copy
import unittest
from experiments.vincent_c.quality_gate import screen,METRICS,PROOFS,EXACT

S=[f"source-{i}" for i in range(27)]
def fixture():
    return dict(sources=S[:],actual_model=False,mode="exact",
                proofs={k:True for k in PROOFS+EXACT},
                groups=[dict(source=s,domain="fixture",reference={"a":True,"b":False},
                             candidate={"a":True,"b":True}) for s in S],
                paired_resources={m:[dict(pair_id=i,reference=100,candidate=90) for i in range(3)] for m in METRICS})

class GateTests(unittest.TestCase):
    def test_fixture_pass_no_promotion(self):
        r=screen(fixture(),S)
        self.assertEqual(r["status"],"SCREEN_PASS_FIXTURE_ONLY")
        self.assertFalse(r["promotion_allowed"])
    def test_one_lost_item_rejected_even_when_total_unchanged(self):
        r=fixture()
        r["groups"][0]["candidate"]={"a":False,"b":True}
        self.assertEqual(screen(r,S)["reason"],"lost_correct_item")
    def test_missing_source(self):
        r=fixture();r["sources"].pop()
        self.assertEqual(screen(r,S)["reason"],"source_coverage")
    def test_missing_baseline(self):
        r=fixture();r["groups"].pop()
        self.assertEqual(screen(r,S)["reason"],"baseline_coverage")
    def test_exact_requires_gradient_parity(self):
        r=fixture();r["proofs"]["gradients_exact"]=False
        self.assertEqual(screen(r,S)["reason"],"numerical_parity")
    def test_missing_statistical_evidence(self):
        r=fixture();del r["proofs"]["statistical_noninferiority_zero_margin"]
        self.assertEqual(screen(r,S)["reason"],"quality_proofs")
    def test_tradeoff_not_autoaccepted(self):
        r=fixture()
        for x in r["paired_resources"]["ttft_s"]:x["candidate"]=110
        self.assertEqual(screen(r,S)["reason"],"resource_tradeoff")
    def test_duplicate_repeats(self):
        r=fixture();r["paired_resources"]["ttft_s"][0]["pair_id"]=1
        self.assertEqual(screen(r,S)["reason"],"insufficient_independent_repeats")
    def test_nan(self):
        r=fixture();r["paired_resources"]["ttft_s"][0]["candidate"]=float("nan")
        self.assertEqual(screen(r,S)["reason"],"invalid_resource")
    def test_actual_not_promotion(self):
        r=fixture();r["actual_model"]=True
        out=screen(r,S)
        self.assertEqual(out["status"],"SCREEN_PASS_ACTUAL_REVIEW_REQUIRED")
        self.assertFalse(out["promotion_allowed"])
    def test_equal_resources_no_improvement(self):
        r=fixture()
        for rows in r["paired_resources"].values():
            for row in rows:row["candidate"]=100
        self.assertEqual(screen(r,S)["reason"],"no_measured_improvement")
    def test_invalid_missing(self):
        self.assertEqual(screen({},S)["status"],"HOLD")

if __name__=="__main__":
    unittest.main()

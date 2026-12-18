import copy
import hashlib
import hmac
import sqlite3
import tempfile
import unittest
from pathlib import Path
from vincent.vri.acceptance import ARMS, SCHEMA, AcceptanceLedger, digest


def fixture(label="x"):
    H=lambda k:digest([label,k])
    plan=dict(schema=SCHEMA, mode="adaptive",scope="public_fixture",parent=H("parent"),
        source=H("source"),candidate=H("candidate"),parser=H("parser"),train=H("train"),
        development=H("dev"),calibration=H("cal"),admission=H("admission"),
        prior_semantics=[H("prior")],minimum_family=25,minimum_seed_blocks=12,min_effect=.05,
        budget=dict(cpu_seconds=2000,tokens=20000,peak_rss=512,scratch_bytes=512),waves=[])
    for w in range(2):
        blocks=[]
        for j in range(12):
            s=w*12+j
            items={H([s,f,i]):f for f in ("ood","composition","counterfactual") for i in range(25)}
            blocks.append(dict(seed=s,panel=H(["panel",s]),states={a:(plan["parent"] if a=="parent" else H([a,s])) for a in ARMS},
                items=items,retention=[H([s,"ret",i]) for i in range(25)]))
        plan["waves"].append(blocks)
    receipt=dict(plan_id=digest(plan),scope=plan["scope"],admission=plan["admission"],
        source=plan["source"],execution_verified=True,data_verified=True,free_cpu_only=True,
        parent_unchanged=True,no_external_llm=True,exact_restore=True,run_id="fixture-only",waves=[])
    for blocks in plan["waves"]:
        wave=[]
        for b in blocks:
            arms={}
            for a in ARMS:
                arms[a]=dict(state=b["states"][a],stable=True,replayed=True,
                    generated={i:a=="candidate" for i in b["items"]},retained={i:True for i in b["retention"]},
                    metrics=dict(tokens=0 if a=="parent" else 10, updates=0 if a=="parent" else 2,
                        parameters=100,active=0 if a=="parent" else 100,peak_rss=200,scratch_bytes=100,
                        cpu_seconds=1.,inference_seconds=1.))
            wave.append(dict(seed=b["seed"],panel=b["panel"],arms=arms))
        receipt["waves"].append(wave)
    return plan,receipt


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"ledger.sqlite"
        self.key=b"public-fixture-key-not-authority!"*2
        self.l=self.open()
    def open(self):
        return AcceptanceLedger(self.path,total_cpu_seconds=8000,total_tokens=80000,max_attempts=4,
                                verifier_key=self.key)
    def tearDown(self):
        self.l.close();self.tmp.cleanup()
    def sign(self,r):
        return hmac.new(self.key,digest(r).encode(),hashlib.sha256).hexdigest()
    def complete(self,p,r):
        self.l.reserve(p)
        return self.l.complete(r,self.sign(r))
    def test_strong_fixture_is_not_actual(self):
        p,r=fixture()
        out=self.complete(p,r)
        self.assertEqual(out["status"],"review_ready_fixture")
        self.assertFalse(out["actual_model"])
        self.assertFalse(out["automatic_promotion"])
        self.assertEqual(len(out["comparisons"]),10)
    def test_controls_and_retention(self):
        p,r=fixture()
        a=r["waves"][0][0]["arms"]
        a["candidate"]["retained"][next(iter(a["candidate"]["retained"]))]=False
        a["candidate"]["metrics"]["tokens"]=1
        a["candidate"]["metrics"]["parameters"]=999
        out=self.complete(p,r)
        for reason in ("retention_regression","unmatched_training","unmatched_parameters"):
            self.assertIn(reason,out["reasons"])
        self.assertEqual(out["status"],"rejected")
    def test_conventional_underperformance(self):
        p,r=fixture()
        for wave in r["waves"]:
            for b in wave:
                b["arms"]["conventional"]["generated"]=copy.deepcopy(b["arms"]["candidate"]["generated"])
        self.assertEqual(self.complete(p,r)["status"],"rejected")
    def test_panel_reuse_and_alpha(self):
        p,r=fixture()
        first=self.l.reserve(p)
        q=copy.deepcopy(p);q["candidate"]=digest("new")
        with self.assertRaises(sqlite3.IntegrityError):
            self.l.reserve(q)
        q,_=fixture("new")
        second=self.l.reserve(q)
        self.assertAlmostEqual(second["alpha"],first["alpha"]/3)
    def test_recovery_and_immutable_result(self):
        p,r=fixture()
        self.l.reserve(p);self.l.close();self.l=self.open()
        with self.assertRaises(ValueError):self.l.complete(r,"bad")
        out=self.l.complete(r,self.sign(r))
        self.assertEqual(self.l.complete(r,self.sign(r)),out)
        r["run_id"]="different"
        with self.assertRaises(ValueError):self.l.complete(r,self.sign(r))
    def test_alpha_burned_on_incomplete(self):
        p,r=fixture()
        self.l.reserve(p);r["waves"][0].pop()
        with self.assertRaises(ValueError):self.l.complete(r,self.sign(r))
        with self.assertRaises(sqlite3.IntegrityError):self.l.reserve(p)
    def test_data_leakage(self):
        p,r=fixture()
        p["prior_semantics"].append(next(iter(p["waves"][0][0]["items"])))
        with self.assertRaises(ValueError):self.l.reserve(p)
    def test_execution_auth_and_budget(self):
        p,r=fixture()
        self.l.reserve(p)
        r["execution_verified"]=False
        with self.assertRaises(ValueError):self.l.complete(r,self.sign(r))
        r["execution_verified"]=True
        r["waves"][0][0]["arms"]["candidate"]["metrics"]["cpu_seconds"]=2001.
        with self.assertRaises(ValueError):self.l.complete(r,self.sign(r))
    def test_no_actual_claim_by_changing_scope(self):
        p,r=fixture()
        self.l.reserve(p);r["scope"]="private_actual"
        with self.assertRaises(ValueError):self.l.complete(r,self.sign(r))


if __name__=="__main__":
    unittest.main()

import copy
import unittest
from unittest.mock import patch

import torch

from bridge.private_v9b_bundle import MANIFEST
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_round5.fixture import synthetic
from . import controller,training,data,evaluation
from .lineage import Lineage


def record(arm,seed):
    bits = lambda n,i: [True]*i+[False]*(n-i)
    return dict(scope="private", arm=arm,seed=seed,stable=True,step=10,seconds=60.,
        protocol=digest(seed),trajectory=digest([seed,10]),checkpoint=digest([arm,seed]),
        previous=MANIFEST,parent_dev=bits(36,1),dev=bits(36,1 if arm=="control" else 3),
        parent_transfer=bits(16,0),transfer=bits(16,1 if arm=="control" else 2),first=bits(4,1))


class Selection(unittest.TestCase):
    def setUp(self):
        self.rows = [record(a,s) for s in controller.SEEDS for a in ("control","prefix")]

    def choice(self,rows,budget=2000,scope="private"):
        return controller.assess(rows,10,budget_s=budget,scope=scope)["review_arm"]

    def test_unanimous_generated_gain(self):
        self.assertEqual(self.choice(self.rows),"prefix")
        self.assertIsNone(self.choice(self.rows,50))
        self.assertIsNone(self.choice(self.rows[:-1]))

    def test_synthetic_does_not_advance(self):
        self.assertIsNone(self.choice([dict(r,scope="fixture") for r in self.rows],scope="fixture"))
        with self.assertRaises(ValueError):
            self.choice([dict(self.rows[0],scope="fixture")]+self.rows[1:])

    def test_noncompensating_regression(self):
        self.rows[-1]["dev"][0] = False
        self.rows[-1]["dev"][-1] = True
        self.assertIsNone(self.choice(self.rows))

    def test_no_cherry_picking_or_loss_only(self):
        for change in [dict(stable=False),dict(dev=self.rows[0]["dev"],loss=.00001),
                       dict(transfer=self.rows[0]["transfer"]),dict(first=[True]*4)]:
            self.assertIsNone(self.choice(self.rows[:-1]+[dict(self.rows[-1],**change)]))

    def test_invalid_or_unpaired(self):
        for change in [dict(trajectory=digest("swapped")),dict(seconds=float("nan")),
                       dict(dev=[True]*35),dict(dev=[1]*36),dict(checkpoint="wrong")]:
            with self.assertRaises(ValueError):
                self.choice(self.rows[:-1]+[dict(self.rows[-1],**change)])
        with self.assertRaises(ValueError):
            self.choice(self.rows+[self.rows[0]])

    def test_continuation_requires_actual_records(self):
        with self.assertRaises(ValueError):
            training._authorized(25,"prefix",13,[],2000,"private")
        with self.assertRaises(ValueError):
            training._authorized(10,"control",13,self.rows,2000,"private")
        self.assertEqual(training._authorized(25,"prefix",13,self.rows,2000,"private"),
                         self.rows[1]["checkpoint"])

    def test_closed_eligibility(self):
        with self.assertRaises(ValueError):
            evaluation.independent({})
        gate=evaluation._custodian()
        with self.assertRaises(ValueError):
            gate.validate_lock({})
        self.assertFalse(gate.retention({"A":True,"B":False},{"A":False,"B":True})["passed"])

    def test_schedule(self):
        self.assertGreater(training.schedule(0),training.schedule(50))
        self.assertLess(training.schedule(1,"adaptive",1.),training.schedule(1))
        with self.assertRaises(ValueError):
            training.schedule(2000)

    def test_controller_checkpointed_pilot(self):
        m,tok,pools=synthetic()
        parent=tensors(m.state_dict().items())
        class Small:
            tasks=[{}]*16
            def fingerprint(self):
                return digest("toy")
            def sample(self,seed,step,risks,adaptive):
                return pools.current[step],pools.replay[step]
        cur=Small()
        config=training.protocol(cur,tok,13,1,"fixed")
        def measure(model,tok,tasks,*args):
            return dict(bits=[False]*len(tasks),correct=0,n=len(tasks))
        with patch.object(training,"measure",measure), Lineage.synthetic(
                dict(protocol=config,arm="control"),MANIFEST) as log:
            kw=dict(arm="control",seed=13,target=10,history=[],config=config,fixture=True)
            got=training.advance(m,tok,cur,lambda:None,log,expected=MANIFEST,**kw)
            self.assertEqual(set(got["curve"]),{"0","5","10"})
            self.assertEqual(got["step"],10)
            self.assertEqual(tensors(m.state_dict().items()),parent)
            with self.assertRaises(ValueError):
                training.advance(m,tok,cur,lambda:None,log,expected=got["checkpoint"],**kw)

    def test_model_generation_and_parser(self):
        m,tok,_=synthetic()
        _,tasks=data.capacity()
        # A fixed fixture isolates scoring without access to the challenge.
        out=[{"generated_text":"ANSWER: "+tasks[0]["expected"],"generated_ids":[tok.eos_token_id]},
             {"generated_text":tasks[1]["expected"],"generated_ids":[tok.eos_token_id]}]
        with patch.object(evaluation,"batch_greedy",return_value=out):
            measured=evaluation.measure(m,tok,tasks[:2],lambda:None)
        self.assertEqual(measured["bits"],[True,False])
        self.assertEqual(measured["categories"]["format_only_correct"],1)
        self.assertNotIn("bits",evaluation.summary(measured))


class Authorization(unittest.TestCase):
    def test_scoped_admission(self):
        from .coordinator import validate_grant, SCOPE
        receipt=dict(workload_id="research-cpu-v1",entry="e",purpose="pilot",parent=MANIFEST,
                     commit="b"*40,ci_run=1,contracts_run=2,provider_receipt="c"*64,
                     issued=100,expires=120,**dict.fromkeys(SCOPE,True))
        validate_grant(receipt,"pilot","e",105)
        for k in SCOPE:
            with self.assertRaises(ValueError):
                validate_grant(dict(receipt,**{k:False}),"pilot","e",105)
        for name,entry,now in (("historical","e",105),("pilot","d",105),("pilot","e",120)):
            with self.assertRaises(ValueError):
                validate_grant(receipt,name,entry,now)

    def test_private_entry_guard(self):
        from . import coordinator
        for fn in (coordinator.diagnostic,coordinator.pilot,coordinator.historical,coordinator.independent):
            with self.assertRaises(ValueError):
                fn(None,None,None,None,None)

    def test_two_reference_kinds_cannot_supply_three_families(self):
        from vincent.neural_fusion.unified_trading import TRAIN_ASSETS
        from experiments.v9b_round5.curriculum import make_row
        _,tok,_ = synthetic()
        kinds = {a[3] for a in TRAIN_ASSETS}
        domains = set()
        for kind in kinds:
            rec = dict(id=kind,provenance=dict(split="train",source_kind=kind),
                    messages=[dict(role="user",content="A?"),dict(role="assistant",content="B")])
            domains.add(make_row(tok,rec,140).domain)
        self.assertEqual(domains,{"synthetic_reference","verified_real_reference"})


class CrossSession(unittest.TestCase):
    def test_stage_record_readback(self):
        original = record("guard",13)
        config = dict(seed=13)
        original["protocol"] = digest(config)
        progress = dict(curve={"0":{"dev":{"bits":original["parent_dev"]},
                                     "transfer":{"bits":original["parent_transfer"]}},
                               "5":{"transfer":{"bits":original["first"]+[False]*12}},
                               "10":{"dev":{"bits":original["dev"]},
                                     "transfer":{"bits":original["transfer"]}}},
                        rejected=False,trajectory=original["trajectory"],elapsed=original["seconds"],
                        previous=original["previous"])
        head = dict(step=10,progress=progress,sha256=original["checkpoint"])
        self.assertEqual(training.stage_record(head,config,"guard","private"),original)
        with self.assertRaises(ValueError):
            training.stage_record(dict(head,step=7),config,"guard","private")

    def test_later_stage_provenance(self):
        prior = [record(arm,seed) for arm in ("control","guard") for seed in controller.SEEDS]
        next_rows = [dict(r,step=25,checkpoint=digest([r["checkpoint"],25]),previous=r["checkpoint"])
                     for r in prior]
        self.assertIsNone(controller.assess(prior+next_rows,25,budget_s=2000)["review_arm"])
        for row in next_rows:
            if row["arm"]=="guard":
                row["dev"]=[True]*4+[False]*32
        self.assertEqual(controller.assess(prior+next_rows,25,budget_s=2000)["review_arm"],"guard")
        next_rows[-1]["previous"]=digest("unrelated")
        with self.assertRaises(ValueError):
            controller.assess(prior+next_rows,25,budget_s=2000)

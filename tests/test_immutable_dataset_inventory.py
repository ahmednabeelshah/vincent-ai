import unittest
from vincent.neural_fusion import immutable_dataset_inventory as inv
from vincent.neural_fusion import dataset_admission_v2 as gate

class Inventory(unittest.TestCase):
    def fixture(self):
        return {"id":"p/r","sha":"a"*40,"private":False,"gated":False,"cardData":{"license":"mit"},
                "siblings":[{"rfilename":"LICENSE","size":4,"blobId":"b"*40},
                {"rfilename":"train.parquet","size":9,"blobId":"c"*40,"lfs":{"size":9,"sha256":"d"*64}}]}
    def test_order_and_complete(self):
        info=self.fixture(); a=inv.inventory("p/r","a"*40,info)
        self.assertEqual(a["total_bytes"],13)
        self.assertFalse(a["training_approved"])
        info["siblings"].reverse()
        self.assertEqual(a,inv.inventory("p/r","a"*40,info))
    def test_hold_missing_hash(self):
        info=self.fixture(); del info["siblings"][1]["lfs"]["sha256"]
        self.assertEqual(inv.inventory("p/r","a"*40,info)["status"],"HOLD_INCOMPLETE_INVENTORY")
    def test_wrong_pin_and_duplicate(self):
        info=self.fixture()
        with self.assertRaises(ValueError): inv.inventory("p/r","e"*40,info)
        info["siblings"].append(info["siblings"][0])
        with self.assertRaises(ValueError): inv.inventory("p/r","a"*40,info)
    def test_gated(self):
        info=self.fixture(); info["gated"]="auto"
        with self.assertRaises(ValueError): inv.inventory("p/r","a"*40,info)
    def test_historical_scope(self):
        tasks=inv.targets()
        self.assertEqual(len(tasks),36)
        self.assertTrue(all(pin and len(pin)==40 for kind,repo,pin in tasks[:7]))

class Scope(unittest.TestCase):
    def fixture(self):
        self.kw={"repo":"open-r1/OpenR1-Math-Raw","revision":"a"*40,"config":"default",
                 "split":"train","phase":1,"evaluation_sha256":"c"*64,"now":100}
        self.doc={x:"c"*64 for x in gate.DIGEST_FIELDS}
        self.doc.update(schema="vincent-dataset-admission-v2",repo=self.kw["repo"],
                        revision=self.kw["revision"],config="default",split="train",phase=1,
                        issued_at=90,expires_at=110,owner_key_id="owner_test_id",
                        evaluator_key_id="eval_test_id",candidate_rows=10,accepted_rows=8,
                        rejected_rows=2,contamination_checked_rows=10,accepted_overlap_rows=0,
                        claims={x:"PASS" for x in gate.BASE_CLAIMS})
    def setUp(self): self.fixture()
    def status(self): return gate.scope_status(self.doc,**self.kw)
    def test_only_scope(self): self.assertEqual(self.status(),"SCOPE_VALID_NOT_AUTHORIZED")
    def test_short_pin(self):
        self.doc["revision"]=self.kw["revision"]="a"*7
        self.assertEqual(self.status(),"HOLD_SCOPE")
    def test_eval_split(self):
        self.doc["split"]=self.kw["split"]="test"
        self.assertEqual(self.status(),"HOLD_SCOPE")
    def test_wrong_evaluation(self):
        self.kw["evaluation_sha256"]="d"*64
        self.assertEqual(self.status(),"HOLD_MANIFEST")
    def test_partial_scan(self):
        self.doc["contamination_checked_rows"]=9
        self.assertEqual(self.status(),"HOLD_CONTAMINATION_OR_COUNTS")
    def test_overlap(self):
        self.doc["accepted_overlap_rows"]=1
        self.assertEqual(self.status(),"HOLD_CONTAMINATION_OR_COUNTS")
    def test_role_and_expiry(self):
        self.doc["owner_key_id"]=self.doc["evaluator_key_id"]
        self.assertEqual(self.status(),"HOLD_ROLE_IDS")
        self.doc["expires_at"]=100
        self.assertEqual(self.status(),"HOLD_WINDOW")
    def test_phase2(self):
        self.kw["phase"]=self.doc["phase"]=2
        self.assertEqual(self.status(),"HOLD_CLAIMS")
        self.doc["claims"]["trading_phase_accepted"]="PASS"
        self.assertEqual(self.status(),"SCOPE_VALID_NOT_AUTHORIZED")

if __name__=="__main__": unittest.main()

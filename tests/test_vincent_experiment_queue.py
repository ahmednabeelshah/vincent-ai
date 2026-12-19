import json,unittest
from scripts import vincent_experiment_queue as q
class Fake:
    def __init__(self):self.issue={"title":q.TITLE,"state":"open","body":q.MARKER+'{"claimed":{}}'}
    def get(self,path):return self.issue.copy()
    def patch(self,path,data):self.issue.update(data)
class Queue(unittest.TestCase):
    def test_unique_finite(self):
        f=Fake()
        for i,t in enumerate(q.TASKS,100):
            self.assertEqual(q.claim(f,str(i)),t)
            self.assertEqual(q.claim(f,str(i)),"")
        self.assertEqual(q.claim(f,"999"),"")
    def test_pause(self):
        f=Fake();f.issue["state"]="closed"
        self.assertEqual(q.claim(f,"1"),"")
    def test_fail_closed(self):
        f=Fake();f.issue["body"]="invalid"
        with self.assertRaises(Exception):q.claim(f,"1")
    def test_ownership(self):
        f=Fake();f.issue["title"]="other"
        with self.assertRaises(Exception):q.claim(f,"1")

import hashlib,tempfile
from pathlib import Path
SCHEMA="vincent.unified_queue_registry.v1"
def entry(i,execution="github_public_cpu",after=None):
    return {"id":("%020x"%i),"execution":execution,"after":after,"name":"e%d"%i}
def write_registry(d,entries,schema=SCHEMA):
    p=Path(d)/"registry.json"
    p.write_text(json.dumps({"schema":schema,"entries":entries},indent=2,sort_keys=True)+"\n")
    return p,hashlib.sha256(p.read_bytes()).hexdigest()
def full_legacy(f,start=100):
    for i,t in enumerate(q.TASKS,start):q.claim(f,str(i),entries=[],done=set())
class UnifiedRegistry(unittest.TestCase):
    def test_real_registry_is_pinned_valid_and_handoff_only(self):
        entries=q.registry()
        self.assertEqual(len(entries),5)
        self.assertTrue(all(e["execution"]!="github_public_cpu" for e in entries))
        self.assertEqual(len(q.handoffs(entries,set())),5)
    def test_real_registry_never_claims_a_handoff_and_leaves_the_ledger_alone(self):
        f=Fake();full_legacy(f)
        before=dict(f.issue)
        self.assertEqual(q.claim(f,"900"),"")
        self.assertEqual(f.issue,before)
    def test_tampered_registry_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r.json"
            p.write_bytes(q.REGISTRY.read_bytes()+b" ")
            with self.assertRaises(Exception):q.registry(p)
    def test_missing_registry_means_legacy_behavior_only(self):
        self.assertEqual(q.registry(Path("/nonexistent/registry.json")),[])
    def test_public_entries_are_claimed_after_legacy_in_order_one_in_flight_at_a_time(self):
        a,b=entry(1),entry(2,after=entry(1)["id"])
        f=Fake()
        for i in range(4):self.assertEqual(q.claim(f,str(100+i),entries=[a,b],done=set()),q.TASKS[i])
        self.assertEqual(q.claim(f,"200",entries=[a,b],done=set()),"unified:"+a["id"])
        self.assertEqual(q.claim(f,"200",entries=[a,b],done=set()),"")            # same run is idempotent
        self.assertEqual(q.claim(f,"201",entries=[a,b],done=set()),"")            # a is in flight, nothing new
        self.assertEqual(q.claim(f,"202",entries=[a,b],done={a["id"]}),"unified:"+b["id"])
        self.assertEqual(q.claim(f,"203",entries=[a,b],done={a["id"],b["id"]}),"")  # exhausted, finite
        rows=json.loads(f.issue["body"][len(q.MARKER):])["claimed"]
        self.assertEqual(rows["unified:"+a["id"]],{"run":"200","source":q.UNIFIED_SOURCE})
    def test_decided_experiments_are_never_rerun(self):
        a=entry(1);f=Fake();full_legacy(f)
        self.assertEqual(q.claim(f,"300",entries=[a],done={a["id"]}),"")
    def test_dependency_must_be_decided_first_and_handoffs_are_not_claimable(self):
        a=entry(1,"databricks_private_cpu");b=entry(2,after=a["id"]);f=Fake();full_legacy(f)
        self.assertEqual(q.claim(f,"400",entries=[a,b],done=set()),"")
        self.assertEqual(q.claim(f,"401",entries=[a,b],done={a["id"]}),"unified:"+b["id"])
    def test_ledger_rows_are_validated_strictly(self):
        a=entry(1)
        bad=[{"unified:"+"f"*20:{"run":"1","source":q.UNIFIED_SOURCE}},          # id not in registry
             {"unified:"+a["id"]:{"run":"1","source":q.SOURCE}},                 # wrong source for a unified row
             {q.TASKS[0]:{"run":"1","source":q.UNIFIED_SOURCE}},                 # wrong source for a legacy row
             {"other":{"run":"1","source":q.SOURCE}}]
        for claimed in bad:
            f=Fake();f.issue["body"]=q.MARKER+json.dumps({"claimed":claimed})
            with self.assertRaises(Exception):q.claim(f,"5",entries=[a],done=set())
    def test_registry_is_capped_unique_and_ordered(self):
        with tempfile.TemporaryDirectory() as d:
            for entries in ([entry(i) for i in range(q.MAX_UNIFIED+1)],[entry(1),entry(1)],[entry(2,after=entry(1)["id"]),entry(1)],
                            [dict(entry(1),execution="gpu")],[dict(entry(1),id="XYZ")]):
                p,pin=write_registry(d,entries)
                with self.assertRaises(Exception):q.registry(p,pin)
            p,pin=write_registry(d,[entry(1)],schema="other")
            with self.assertRaises(Exception):q.registry(p,pin)
            p,pin=write_registry(d,[entry(i) for i in range(q.MAX_UNIFIED)])
            self.assertEqual(len(q.registry(p,pin)),q.MAX_UNIFIED)
    def test_only_terminal_receipts_count_as_decided(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r.jsonl"
            p.write_text("\n".join(json.dumps({"experiment_id":i,"decision":x}) for i,x in
                         (("a","accepted"),("b","rejected"),("c","blocked"),("d","pending")))+"\n")
            self.assertEqual(q.decided(p),{"a","b"})
            p.write_text("not json\n")
            with self.assertRaises(Exception):q.decided(p)
    def test_no_scheduler_is_added(self):
        text=Path(q.__file__).read_text()
        for word in ("cron","schedule:","sleep(","while True"):self.assertNotIn(word,text.replace('"schedule"',""))

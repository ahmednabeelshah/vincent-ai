import hashlib
import json
import unittest
from scripts import vincent_controller as m

SHA = "a" * 40
HEAD = "b" * 40
BRANCH = "research/vincent-unified"
RAW = b"# Databricks notebook source\nprint('fixture')\n"
C = {"id":"b-fixture","track":"Unified","kind":"full-network-parity","source_sha":SHA,
     "notebook":"notebooks/research/cpu_fixture.py",
     "notebook_sha256":hashlib.sha256(RAW).hexdigest(),
     "review_run":100,"contract_run":101,
     "contract_workflow":".github/workflows/fixture.yml","predecessor_run":42}

class Fake:
    def __init__(self):
        self.paths = {
            "/compare/"+SHA+"..."+HEAD+"?per_page=1":
                {"status":"ahead","merge_base_commit":{"sha":SHA}},
            "/commits/"+SHA:{"sha":SHA,"commit":{"message":
                "Milestone\n\nVincent-Review: "+C["notebook"]+" "+C["notebook_sha256"]}},
            "/issues/8":{"title":m.TITLE,"body":m.MARKER,"state":"open"},
        }
        for key, workflow in ((100,m.REVIEW),(101,C["contract_workflow"])):
            self.paths["/actions/runs/"+str(key)] = {
                "id":key,"head_sha":SHA,"head_branch":BRANCH,"event":"push",
                "path":workflow+"@refs/heads/"+BRANCH,"status":"completed",
                "conclusion":"success","actor":{"login":m.REPO.split("/")[0]}}
        self.files = {(C["notebook"],SHA):RAW}
        self.writes = []
    def get(self, path):
        if path.startswith("/actions/runs?"):
            return {"workflow_runs":[]}
        if path.startswith("/branches/"):
            from urllib.parse import unquote
            if unquote(path.split("/branches/")[1]) == BRANCH:
                return {"commit":{"sha":HEAD}}
        if path not in self.paths:
            raise m.Missing()
        return self.paths[path]
    def file(self,path,ref,limit=512000):
        if (path,ref) not in self.files:
            raise m.Missing()
        return self.files[path,ref]
    def patch(self,path,data):
        self.writes.append((path,data))
        self.paths[path].update(data)

def config():
    return {"schema":1,"repository":m.REPO,"queue_issue":8,
        "branches":[{"track":"Unified","ref":BRANCH}],
        "seed_milestones":[]}


class ControllerTests(unittest.TestCase):
    def test_exact_pass(self):
        m.verify(Fake(),m.declaration(C,"Unified"),BRANCH,HEAD)

    def test_ci_failure(self):
        f=Fake()
        f.paths["/actions/runs/101"]["conclusion"]="failure"
        with self.assertRaises(m.GateError):
            m.verify(f,C,BRANCH,HEAD)

    def test_ci_pending(self):
        f=Fake()
        f.paths["/actions/runs/100"]["status"]="in_progress"
        with self.assertRaises(m.GateError):
            m.verify(f,C,BRANCH,HEAD)

    def test_ci_wrong_sha(self):
        f=Fake()
        f.paths["/actions/runs/100"]["head_sha"]=HEAD
        with self.assertRaises(m.GateError):
            m.verify(f,C,BRANCH,HEAD)

    def test_ci_wrong_branch(self):
        f=Fake()
        f.paths["/actions/runs/100"]["head_branch"]="main"
        with self.assertRaises(m.GateError):
            m.verify(f,C,BRANCH,HEAD)

    def test_ci_wrong_actor_or_workflow(self):
        for field,value in (("actor",{"login":"other"}),("path","other.yml")):
            f=Fake()
            f.paths["/actions/runs/100"][field]=value
            with self.assertRaises(m.GateError):
                m.verify(f,C,BRANCH,HEAD)

    def test_source_hash_trailer(self):
        for mutation in ("raw","trailer"):
            f=Fake()
            if mutation=="raw":
                f.files[(C["notebook"],SHA)]=RAW+b"x"
            else:
                f.paths["/commits/"+SHA]["commit"]["message"]="no trailer"
            with self.assertRaises(m.GateError):
                m.verify(f,C,BRANCH,HEAD)

    def test_ancestry(self):
        f=Fake()
        f.paths["/compare/"+SHA+"..."+HEAD+"?per_page=1"]["status"]="diverged"
        with self.assertRaises(m.GateError):
            m.verify(f,C,BRANCH,HEAD)

    def test_bad_declaration(self):
        for field,value in (("notebook","../../bad.py"),("review_run",True),
                            ("track","A"),("kind","minor"),("contract_run",100)):
            bad=dict(C);bad[field]=value
            with self.assertRaises(m.GateError):
                m.declaration(bad,"Unified")

    def test_seed_and_explicit_retirement(self):
        f=Fake()
        self.assertEqual(m.read_manifest(f,HEAD,"Unified",[C]),[C])
        f.files[(m.MANIFEST,HEAD)]=b'{"schema":1,"milestones":[]}'
        self.assertEqual(m.read_manifest(f,HEAD,"Unified",[C]),[])

    def test_malformed_manifest_fails_closed(self):
        f=Fake()
        f.files[(m.MANIFEST,HEAD)]=b'bad JSON'
        result=m.scan(f,config())
        self.assertEqual(result["milestones"],[])
        self.assertEqual(result["branches"][0]["status"],"MANIFEST_OR_API_HOLD")

    def test_scan_and_dedupe(self):
        f=Fake()
        f.files[(m.MANIFEST,HEAD)]=json.dumps({"schema":1,"milestones":[C]}).encode()
        result=m.scan(f,config())
        self.assertEqual(result["milestones"][0]["status"],"PUBLIC_EVIDENCE_PASSED")
        self.assertFalse(result["private_submission"])
        duplicate=dict(C,id="b-duplicate")
        f.files[(m.MANIFEST,HEAD)]=json.dumps(
            {"schema":1,"milestones":[C,duplicate]}).encode()
        result=m.scan(f,config())
        self.assertEqual(result["milestones"][1]["status"],"HOLD")

    def test_publish_idempotence_and_pause(self):
        f=Fake()
        result=m.scan(f,config())
        self.assertEqual(m.publish(f,8,result),"UPDATED")
        self.assertEqual(m.publish(f,8,result),"UNCHANGED")
        self.assertEqual(len(f.writes),1)
        f.paths["/issues/8"]["state"]="closed"
        self.assertEqual(m.publish(f,8,result),"PAUSED")
        self.assertEqual(len(f.writes),1)

    def test_retired_tracks_and_seeds_rejected(self):
        for bad in ({"branches":[{"track":"C","ref":"research/vincent-c-complete-models"}]}, {"seed_milestones":[C]}):
            cfg=config();cfg.update(bad)
            with self.assertRaises(m.GateError):
                m.scan(Fake(),cfg)

    def test_publish_ownership(self):
        f=Fake()
        f.paths["/issues/8"]["body"]="human issue"
        with self.assertRaises(m.GateError):
            m.publish(f,8,{})
        self.assertEqual(f.writes,[])

if __name__=="__main__":
    unittest.main()

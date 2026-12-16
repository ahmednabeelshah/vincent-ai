"""Offline tests only: no Vercel network calls or deployments."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import vercel_release_guard as g

class GuardTests(unittest.TestCase):
    def setUp(self):
        self.cwd=os.getcwd()
        self.tmp=tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir,self.cwd)
        subprocess.run(["git","init","-q"],check=True)
        subprocess.run(["git","config","user.email","test@example.invalid"],check=True)
        subprocess.run(["git","config","user.name","Offline Test"],check=True)
        self.cfg={"version":2,"builds":[{"src":"api/index.py","use":"@vercel/python",
             "config":{"maxDuration":60,"includeFiles":["orchestrator.py","memory_store.py","web/**"]}}],
             "routes":[{"src":"/(.*)","dest":"/api/index.py"}]}
        self.write("vercel.json",json.dumps(self.cfg))
        for p in ("api/index.py","orchestrator.py","memory_store.py","requirements.txt","web/index.html"):
            self.write(p,"original\n")
        self.base=self.save()
    def write(self,p,s):
        p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    def save(self):
        subprocess.run(["git","add","-A"],check=True)
        subprocess.run(["git","commit","-qm","fixture"],check=True)
        return g.commit("HEAD")
    def test_nonmaterial_changes(self):
        for p in ("AGENTS.md","HANDOFF.md","notebooks/research/cpu_test.py","experiments/test.py",
                  "docs/results.md","data/research/checkpoint.bin","infra/vincent-general-mcp/test.mjs"):
            self.write(p,"new research\n")
        self.cfg["git"]={"deploymentEnabled":False}
        self.write("vercel.json",json.dumps(self.cfg,indent=2))
        self.assertEqual(g.fingerprint(self.base),g.fingerprint(self.save()))
    def test_material_changes(self):
        self.write("api/index.py","new\n")
        self.assertNotEqual(g.fingerprint(self.base),g.fingerprint(self.save()))
    def test_changed_runtime_config(self):
        self.cfg["builds"][0]["config"]["maxDuration"]=61
        self.write("vercel.json",json.dumps(self.cfg))
        self.assertNotEqual(g.fingerprint(self.base),g.fingerprint(self.save()))
    def test_unreviewed_layout(self):
        self.cfg["builds"][0]["config"]["includeFiles"].append("unknown/**")
        self.write("vercel.json",json.dumps(self.cfg))
        with self.assertRaises(g.Blocked):g.fingerprint(self.save())
    def test_duplicate_and_shared_reserve(self):
        now=100000000
        with self.assertRaises(g.Blocked):g.evaluate("same","same",[],now)
        rows=[{"name":"rupaiyya-mcp","created":now,"state":"CANCELED"} for _ in range(80)]
        with self.assertRaises(g.Blocked):g.evaluate("new","old",rows,now)
        self.assertEqual(g.evaluate("new","old",rows[:-1],now)["team_count"],79)
    def test_vincent_cap_and_inflight(self):
        now=100000000
        row={"name":"vincent-ai","created":now,"state":"ERROR"}
        with self.assertRaises(g.Blocked):g.evaluate("new","old",[row,row],now)
        with self.assertRaises(g.Blocked):g.evaluate("new","old",[dict(row,state="BUILDING")],now)
        self.assertEqual(g.evaluate("new","old",[dict(row,created=now-g.DAY_MS-1)],now)["vincent_count"],0)
    def test_incomplete_history_fails_closed(self):
        with patch.object(g,"read_api",return_value={"deployments":[]}):
            with self.assertRaises(g.Blocked):g.history(100000000)
    def test_no_token_fails_closed(self):
        with patch.dict(os.environ,{"VERCEL_TOKEN":""}):
            with self.assertRaises(g.Blocked):g.read_api("/v6/deployments")

if __name__=="__main__":unittest.main()

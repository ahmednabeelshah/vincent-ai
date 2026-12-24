"""Deterministic, secretless GitHub multi-job rehearsal of the production worker."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from vincent.external_coding.client import ModelResponse
from vincent.external_coding.worker import command_claim, command_propose, command_test, command_commit, command_record
from external_coding_output_probe import run_probe, SOURCE
import textwrap

ROOT = Path.cwd()
TASK = "workflow-offline"
RUN = "offline-001"
AUTH = {"owner_authorized":True,"authorized_task_id":TASK,"billing_status":"UNVERIFIED",
        "cost_risk_accepted":True,"maximum_live_cycles":1,"allow_cpu_self_correction":True}
PATCH = ("diff --git a/src/calc.py b/src/calc.py\n--- a/src/calc.py\n+++ b/src/calc.py\n"
         "@@ -1 +1 @@\n-def add(a, b): return a - b\n+def add(a, b): return a + b\n")
def git(repo, *args, env=None):
    return subprocess.check_output(["git", *args],cwd=repo,text=True,env=env,stderr=subprocess.PIPE).strip()
def fixture(repo):
    repo.mkdir()
    git(repo,"init","-q","-b","main")
    (repo/"src").mkdir();(repo/"tests").mkdir()
    (repo/"src/__init__.py").write_text("")
    (repo/"src/calc.py").write_text("def add(a, b): return a - b\n")
    (repo/"tests/test_calc.py").write_text(
        "import unittest\nfrom src.calc import add\nclass TestAdd(unittest.TestCase):\n"
        "    def test_add(self): self.assertEqual(add(2,3),5)\n")
    git(repo,"add",".")
    env=dict(os.environ,GIT_AUTHOR_NAME="Offline",GIT_AUTHOR_EMAIL="offline@example.invalid",
             GIT_COMMITTER_NAME="Offline",GIT_COMMITTER_EMAIL="offline@example.invalid",
             GIT_AUTHOR_DATE="2001-01-01T00:00:00Z",GIT_COMMITTER_DATE="2001-01-01T00:00:00Z")
    git(repo,"commit","-qm","Fixed public fixture",env=env)
    return git(repo,"rev-parse","HEAD")
class Client:
    request_diagnostics=[]
    def __enter__(self): return self
    def __exit__(self,*_): pass
    def complete_role(self, role, messages, deadline=None):
        text=PATCH if role=="coding" else '{"verdict":"PASS"}' if role=="verification" else "Check addition."
        return ModelResponse("mock-"+role,text,1,1,1)
def proposal():
    with tempfile.TemporaryDirectory() as tmp:
        # Invalid artifact cases use a completely distinct output/fixture path.
        run_probe(Path(tmp),Path(tmp)/"output")
    with tempfile.TemporaryDirectory() as tmp:
        repo=Path(tmp)/"fixture";fixture(repo)
        state=ROOT/"offline-state";state.mkdir()
        (state/"queue.json").write_text(json.dumps({"schema_version":1,"tasks":[{
            "task_id":TASK,"status":"QUEUED","task":"Correct add to perform addition.",
            "owner_authorization":AUTH,"target_branch":"main","context_paths":["src/calc.py","tests/test_calc.py"],
            "editable_paths":["src/calc.py"],"test_command":["python3","-m","unittest","discover","-s","tests","-p","test_calc.py"]}]}))
        (state/"journal.json").write_text(json.dumps({"schema_version":1,"active":None,"entries":{}}))
        # Only the production gate writes actual Actions outputs.
        with patch.dict(os.environ,{"GITHUB_RUN_ID":RUN}), patch("vincent.external_coding.worker.DatabricksClient",return_value=Client()):
            output=os.environ.pop("GITHUB_OUTPUT",None)
            try:
                command_claim(SimpleNamespace(state_dir=str(state),run_id=RUN,lease_seconds=3600))
                command_propose(SimpleNamespace(repo=str(repo),state_dir=str(state),task_id=TASK,output_dir="candidate",cycle_seconds=120))
            finally:
                if output: os.environ["GITHUB_OUTPUT"]=output
    source=SOURCE.read_text()
    gate=source.split("        id: candidate-ready\n",1)[1]
    shell=textwrap.dedent(gate.split("        run: |\n",1)[1].split("\n      - name:",1)[0])
    subprocess.run(["bash","-e","-c",shell],env=dict(os.environ,EXPECTED_TASK_ID=TASK),check=True)
def test():
    with tempfile.TemporaryDirectory() as tmp:
        repo=Path(tmp)/"fixture";base=fixture(repo)
        assert base==os.environ["BASE_SHA"]
        command_test(SimpleNamespace(repo=str(repo),state_dir="offline-state",candidate_dir="candidate",output_dir="offline-results"))
        result=json.loads(Path("offline-results/test-result.json").read_text())
        assert result["passed"] is True and result["test"]["os_isolation"]=="docker-network-none-read-only",result
def publish():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);repo=path/"fixture";base=fixture(repo);remote=path/"remote.git"
        git(path,"init","--bare","-q",str(remote));git(repo,"remote","add","origin",str(remote));git(repo,"push","-u","origin","main")
        command_commit(SimpleNamespace(repo=str(repo),candidate_dir="candidate",test_result="offline-results/test-result.json",output="offline-published.json"))
        command_record(SimpleNamespace(state_dir="offline-state",task_id=TASK,run_id=RUN,
            candidate_dir="candidate",test_result="offline-results/test-result.json",published="offline-published.json",failure=None))
        assert git(path,"--git-dir",str(remote),"rev-parse","refs/heads/main")==base
        published=json.loads(Path("offline-published.json").read_text())
        assert git(path,"--git-dir",str(remote),"rev-parse","refs/heads/"+published["branch"])==published["commit_sha"]
        queue=json.loads(Path("offline-state/queue.json").read_text())
        assert queue["tasks"][0]["status"]=="AWAITING_HUMAN_REVIEW"
        assert queue["tasks"][0]["owner_authorized_live_cycles_started"]==1
        assert json.loads(Path("offline-state/journal.json").read_text())["active"] is None
if __name__=="__main__":
    {"propose":proposal,"test":test,"publish":publish}[sys.argv[1]]()

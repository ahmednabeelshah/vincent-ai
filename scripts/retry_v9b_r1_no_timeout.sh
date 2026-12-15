#!/usr/bin/env bash
# Owner-authorized one-time retry of the exact V9B R1 diagnostic.
# Run only in the existing secondary Free Edition workspace.
set -euo pipefail
umask 077
command -v dbx >/dev/null
command -v python >/dev/null
python - <<'PY'
import base64, hashlib, json, subprocess, urllib.parse

JOB=517312620972288
OLD=518099764672379
TOKEN="vincent-v9b-r1-no-timeout-retry-01"
NB="/Users/dipsarlife@gmail.com/V9B_R1_Frozen_Features_01"
SOURCE="ed4186bd56ce906a8d5820b46676c4a6899cf9e9d16f252fe87a0a3ec917ef5e"

def call(*args):
    p=subprocess.run(["dbx","secondary",*map(str,args)],capture_output=True,text=True)
    if p.returncode:
        raise SystemExit("STOP: Databricks command failed: "+ " ".join(map(str,args[:2]))+"; reconcile before retrying.")
    return json.loads(p.stdout or "{}")

def require(ok,why):
    if not ok: raise SystemExit("STOP: "+why)

old=call("jobs","get-run",OLD,"-o","json")
require(old.get("run_id")==OLD and old.get("job_id")==JOB and old.get("state",{}).get("life_cycle_state") in ("TERMINATED","INTERNAL_ERROR") and old.get("state",{}).get("result_state")=="TIMEDOUT","prior run identity/terminal state differs")
active=call("api","get","/api/2.2/jobs/runs/list?active_only=true&limit=25")
require(not active.get("runs") and not active.get("has_more") and not active.get("next_page_token"),"active or incomplete run inventory; no duplicate submitted")
before=call("jobs","get",JOB,"-o","json")
s=before["settings"]; tasks=s["tasks"]
require(before.get("job_id")==JOB and s.get("name")=="Vincent-V9B-R1-Frozen-Features-01" and s.get("max_concurrent_runs")==1 and not s.get("queue",{}).get("enabled") and not s.get("schedule") and not s.get("trigger") and not s.get("continuous") and len(tasks)==1,"unexpected job settings")
t=tasks[0]; nt=t.get("notebook_task",{})
require(t.get("task_key")=="v9b_frozen_features" and nt.get("notebook_path","").removeprefix("/Workspace")==NB and nt.get("source")=="WORKSPACE" and t.get("compute",{}).get("hardware_accelerator")=="GPU_1xA10" and t.get("environment_key")=="gpu" and t.get("max_retries",0)==0 and not t.get("retry_on_timeout") and not t.get("existing_cluster_id") and not t.get("new_cluster") and not t.get("job_cluster_key"),"unexpected task identity or compute")
require(any(e.get("environment_key")=="gpu" and e.get("spec",{}).get("base_environment")=="databricks_ai_v6" for e in s.get("environments",[])),"unexpected GPU environment")
query=urllib.parse.urlencode({"path":NB,"format":"SOURCE"})
export=call("api","get","/api/2.0/workspace/export?"+query)
src=base64.b64decode(export["content"],validate=True).decode().replace("\r\n","\n").strip()
require(hashlib.sha256(src.encode()).hexdigest()==SOURCE,"notebook source differs from previously verified notebook")
new_task=dict(t,timeout_seconds=0)
call("api","post","/api/2.2/jobs/update","--json",json.dumps({"job_id":JOB,"new_settings":{"timeout_seconds":0,"tasks":[new_task]}}))
after=call("jobs","get",JOB,"-o","json")["settings"]
require(after.get("timeout_seconds",0)==0 and len(after.get("tasks",[]))==1 and after["tasks"][0].get("timeout_seconds",0)==0,"timeout readback failed")
# Missing zero-valued fields are allowed only as equivalent API defaults.
for d in (s,after): d["timeout_seconds"]=0
for d in (s["tasks"][0],after["tasks"][0]): d["timeout_seconds"]=0
require(s==after,"unrelated job settings changed; no run submitted")
active=call("api","get","/api/2.2/jobs/runs/list?active_only=true&limit=25")
require(not active.get("runs") and not active.get("has_more") and not active.get("next_page_token"),"active run or incomplete inventory after update")
result=call("jobs","run-now",JOB,"--idempotency-token",TOKEN,"--no-wait","-o","json")
rid=result.get("run_id")
require(type(rid) is int and rid>0 and rid!=OLD,"ambiguous submission receipt; reconcile, do not retry")
print("JOB_ID="+str(JOB))
print("RUN_ID="+str(rid))
print("JOB_TIMEOUT=0 TASK_TIMEOUT=0")
print("Send RUN_ID for exact read-only MCP registration.")
PY

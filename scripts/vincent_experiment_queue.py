"""Claim one reviewed, finite public experiment. Never run code in the writer job."""
import hashlib
import json
import os
from pathlib import Path
from scripts.vincent_controller import GitHub,REPO,require
MARKER="<!-- vincent-unified-experiment-ledger:v1 -->\n"
TITLE="Vincent Unified bounded public experiment queue"
ISSUE=12
SOURCE="9f4d4cb5ab5efbe199f4c21e0766705df0b57420"
TASKS=("clock-isolation","restart-parity","expansion-parity","capacity-envelope")
# Unified research registry: reviewed data, pinned by hash, capped, never executed. Only github_public_cpu entries can be claimed;
# databricks_private_cpu and local_exception entries are listed as handoffs and are never claimed here.
ROOT=Path(__file__).resolve().parent.parent
REGISTRY=ROOT/"docs/research_intelligence/unified/queue_registry.json"
RECEIPTS=ROOT/"docs/research_intelligence/unified/receipts.jsonl"
REGISTRY_SHA256="02454969e3907903f41da91630f01efab28c4db5fac280ba1c4b56f71c510aa8"
UNIFIED_SOURCE="vincent-unified-queue-v1"
PREFIX="unified:"
MAX_UNIFIED=8
VENUES=("github_public_cpu","databricks_private_cpu","local_exception")
DECIDED=("accepted","rejected")

def registry(path=None,pin=None):
    path=path or REGISTRY
    if not path.is_file():return []
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==(pin or REGISTRY_SHA256),"registry pin")
    obj=json.loads(raw)
    require(obj.get("schema")=="vincent.unified_queue_registry.v1" and isinstance(obj.get("entries"),list)
            and len(obj["entries"])<=MAX_UNIFIED,"registry schema")
    ids=[]
    for e in obj["entries"]:
        require(isinstance(e,dict) and isinstance(e.get("id"),str) and len(e["id"])==20 and
                all(c in "0123456789abcdef" for c in e["id"]) and e["id"] not in ids and
                e.get("execution") in VENUES and e.get("after") in (None,*ids),"registry entry")
        ids.append(e["id"])
    return obj["entries"]

def decided(path=None):
    """Experiment ids with a terminal receipt: negative and positive memory shared with every other system."""
    path=path or RECEIPTS
    if not path.is_file():return set()
    return {r["experiment_id"] for r in map(json.loads,path.read_text().splitlines()) if r.get("decision") in DECIDED}

def next_unified(claimed,entries,done):
    if any(k.startswith(PREFIX) and k[len(PREFIX):] not in done for k in claimed):return ""
    for e in entries:
        if e["execution"]!="github_public_cpu" or e["id"] in done or PREFIX+e["id"] in claimed:continue
        if e["after"] is not None and e["after"] not in done:continue
        return PREFIX+e["id"]
    return ""

def handoffs(entries,done):
    return [e["name"] for e in entries if e["execution"]!="github_public_cpu" and e["id"] not in done]

def claim(api,run,entries=None,done=None):
    require(run.isdecimal() and int(run)>0,"run identity")
    issue=api.get("/issues/"+str(ISSUE))
    require(issue.get("title")==TITLE,"ledger ownership")
    if issue.get("state")!="open":return ""
    body=issue.get("body","")
    require(body.startswith(MARKER),"ledger marker")
    obj=json.loads(body[len(MARKER):])
    require(set(obj)=={"claimed"} and isinstance(obj["claimed"],dict),"ledger schema")
    entries=registry() if entries is None else entries
    ids={e["id"] for e in entries}
    for k,v in obj["claimed"].items():
        require(isinstance(v,dict) and set(v)=={"run","source"} and isinstance(v["run"],str) and v["run"].isdecimal() and
                ((k in TASKS and v["source"]==SOURCE) or
                 (k.startswith(PREFIX) and k[len(PREFIX):] in ids and v["source"]==UNIFIED_SOURCE)),"ledger row")
    if any(v["run"]==run for v in obj["claimed"].values()):return ""
    task=next((k for k in TASKS if k not in obj["claimed"]),"")
    source=SOURCE
    if not task:
        task=next_unified(obj["claimed"],entries,decided() if done is None else done)
        source=UNIFIED_SOURCE
    if not task:return ""
    obj["claimed"][task]={"run":run,"source":source}
    api.patch("/issues/"+str(ISSUE),{"body":MARKER+json.dumps(obj,sort_keys=True,indent=2)+"\n"})
    return task

if __name__=="__main__":
    require(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")=="refs/heads/main"
            and os.environ.get("GITHUB_EVENT_NAME") in ("schedule","workflow_dispatch"),"scheduler context")
    task=claim(GitHub(os.environ["GITHUB_TOKEN"]),os.environ["GITHUB_RUN_ID"])
    print("claimed:",task or "none; paused, duplicate or queue exhausted")
    print("handoff only, never claimed:",", ".join(handoffs(registry(),decided())) or "none")
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("task="+task+"\n")

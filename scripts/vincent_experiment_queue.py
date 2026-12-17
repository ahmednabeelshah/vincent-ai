"""Claim one reviewed, finite public experiment. Never run code in the writer job."""
import json
import os
from scripts.vincent_controller import GitHub,REPO,require
MARKER="<!-- vincent-unified-experiment-ledger:v1 -->\n"
TITLE="Vincent Unified bounded public experiment queue"
ISSUE=12
SOURCE="9f4d4cb5ab5efbe199f4c21e0766705df0b57420"
TASKS=("clock-isolation","restart-parity","expansion-parity","capacity-envelope")

def claim(api,run):
    require(run.isdecimal() and int(run)>0,"run identity")
    issue=api.get("/issues/"+str(ISSUE))
    require(issue.get("title")==TITLE,"ledger ownership")
    if issue.get("state")!="open":return ""
    body=issue.get("body","")
    require(body.startswith(MARKER),"ledger marker")
    obj=json.loads(body[len(MARKER):])
    require(set(obj)=={"claimed"} and isinstance(obj["claimed"],dict),"ledger schema")
    for k,v in obj["claimed"].items():
        require(k in TASKS and isinstance(v,dict) and set(v)=={"run","source"} and
                isinstance(v["run"],str) and v["run"].isdecimal() and v["source"]==SOURCE,"ledger row")
    if any(v["run"]==run for v in obj["claimed"].values()):return ""
    task=next((k for k in TASKS if k not in obj["claimed"]),"")
    if not task:return ""
    obj["claimed"][task]={"run":run,"source":SOURCE}
    api.patch("/issues/"+str(ISSUE),{"body":MARKER+json.dumps(obj,sort_keys=True,indent=2)+"\n"})
    return task

if __name__=="__main__":
    require(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")=="refs/heads/main"
            and os.environ.get("GITHUB_EVENT_NAME") in ("schedule","workflow_dispatch"),"scheduler context")
    task=claim(GitHub(os.environ["GITHUB_TOKEN"]),os.environ["GITHUB_RUN_ID"])
    print("claimed:",task or "none; paused, duplicate or queue exhausted")
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("task="+task+"\n")

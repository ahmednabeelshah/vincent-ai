"""Copy bounded public numerical native receipts into the public issue using Actions' token."""
import json
import os
import time
from urllib.request import Request, build_opener
from scripts.vincent_controller import GitHub, NoRedirect, REPO

URL = "https://vincent-general-mcp.shahnabeel9210.workers.dev/v1/autonomous-feedback"
MARKER = "<!-- vincent-native-feedback:v1 -->"
DIVIDER = "<!-- vincent-native-live-receipt:v1 -->"
TITLE = "Vincent native 617M — protected Databricks feedback"
STATES = {"AUTONOMOUS_POLICY_HOLD", "QUOTA_HOLD", "NO_QUALIFIED_REVIEWED_TRANSLATION",
          "PROVIDER_ADMISSION_HOLD", "ALREADY_CLAIMED", "SUBMISSION_UNCERTAIN", "SUBMITTED",
          "RUNNING_OR_UNKNOWN", "TERMINAL", "AWAITING_FIRST_TICK", "SCHEDULER_ERROR"}
OPS = {"rank", "rate", "widen", "deepen", "activation", "features", "curriculum"}
RESULTS = {"SUCCESS", "FAILED", "CANCELED", "TIMEDOUT", "SKIPPED", "INTERNAL_ERROR"}


def integer(n, low=0, high=9007199254740991):
    return type(n) is int and low <= n <= high


def require(ok):
    if not ok:
        raise ValueError("invalid public numeric receipt")


def validate(x, now=None):
    now = int(time.time() * 1000) if now is None else now
    require(isinstance(x, dict) and set(x) <= {"schema","observed_at_ms","state","attempts_24h",
            "native_parameters","paid_compute","mechanism","last_terminal"})
    require(x.get("schema") == 1 and x.get("state") in STATES and x.get("native_parameters") == 617426443
            and x.get("paid_compute") is False and integer(x.get("attempts_24h")))
    timestamp = x.get("observed_at_ms")
    require((timestamp is None and x["state"] == "AWAITING_FIRST_TICK") or integer(timestamp, 1, now+300000))
    require("mechanism" not in x or x["mechanism"] in OPS)
    if "last_terminal" in x:
        t=x["last_terminal"]
        nums={"run_id","optimizer_steps","correct","tested","pair_both","pairs","full_parameters"}
        flags={"actual_model","checkpoint_committed","parent_unchanged","eligible_research"}
        require(isinstance(t,dict) and set(t)<=nums|flags|{"result","mechanism"} and integer(t.get("run_id"),1))
        require(all(integer(t[k]) for k in nums & t.keys()) and all(type(t.get(k)) is bool for k in flags))
        require(t.get("result") in RESULTS and t.get("mechanism") in OPS)
        require("full_parameters" not in t or t["full_parameters"]==617426443)
        for a,b in (("correct","tested"),("pair_both","pairs")):
            require(a not in t or b in t and t[a]<=t[b])
        if t["eligible_research"]:
            require(t["actual_model"] and t["checkpoint_committed"] and t["parent_unchanged"]
                    and t.get("full_parameters")==617426443 and t["result"]=="SUCCESS"
                    and t.get("optimizer_steps",0)>0)
    return x


def main():
    require(os.getenv("GITHUB_REPOSITORY")==REPO and os.getenv("GITHUB_REF")=="refs/heads/main")
    sync(GitHub(os.environ["GITHUB_TOKEN"]))


def sync(api):
    issue=api.get("/issues/18")
    require(issue["title"]==TITLE and issue["body"].startswith(MARKER))
    if issue["state"]!="open": return
    # The worker receives no GitHub token or private data.
    req=Request(URL,headers={"Accept":"application/json","User-Agent":"Vincent-Public-Feedback/1"})
    with build_opener(NoRedirect()).open(req,timeout=10) as response:
        raw=response.read(16385)
    require(len(raw)<=16384)
    x=validate(json.loads(raw))
    previous=issue["body"].split(DIVIDER,1)[0].rstrip()
    body=previous+"\n\n"+DIVIDER+"\n## Latest scheduled controller receipt (public numerical evidence only)\n\n```json\n"+json.dumps(x,sort_keys=True,indent=2)+"\n```\n"
    if body!=issue["body"]: api.patch("/issues/18",{"body":body})
    print(json.dumps(x,sort_keys=True))


if __name__=="__main__":
    main()

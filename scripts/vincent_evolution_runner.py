"""Single-writer public campaign controller. The persistent state branch is authoritative."""
import base64
import datetime as dt
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from urllib.request import Request

from scripts.vincent_controller import GitHub, Missing, require, REPO
from scripts import vincent_evolution as ev
from scripts import vincent_native_feedback as native_feedback
from scripts import vincent_qwen_adviser as qwen_adviser

BRANCH="research/vincent-public-evolution-state"
FILE="research_state/public_evolution.json"
ISSUE=17
TITLE="Vincent public neural evolution — cumulative research evidence"
MARKER="<!-- vincent-evolution:v3 -->"
CYCLE_SECONDS=660  # 11 minutes of research; reserve job time for setup and durable finalization
MAX_STATE=950000
NATIVE_PARAMS=617426443
NATIVE_RUN=1056838032818079


def initial():
    return dict(schema=3,scope="PUBLIC_SYNTHETIC_ONLY",total=0,accepted=0,stats={},
                champion=None,batch=[],last_batch=None,run_number=0,run_id=None,
                run_trials=0,finished=True,day="",day_trials=0,day_seconds=0.,
                work_steps=0,examples_seen=0,failures=0,native={
                    "parameters":NATIVE_PARAMS,"last_run":NATIVE_RUN,"checkpoint_promoted":False,
                    "last_correct":39,"last_tested":64,"pair_both":8,"pairs":32})


def validate(s):
    require(set(s)==set(initial()) and s["schema"]==3 and s["scope"]=="PUBLIC_SYNTHETIC_ONLY","state schema")
    for k in ("total","accepted","run_number","run_trials","day_trials","work_steps","examples_seen","failures"):
        require(type(s[k]) is int and s[k]>=0,"state counters")
    require(s["accepted"]<=s["total"] and s["failures"]<=s["total"]
            and len(s["batch"])<=50,"state bounds")
    require(sum(a["n"] for a in s["stats"].values())==s["total"]
            and set(s["stats"])<=set(ev.MUTATIONS),"state outcomes")
    require([r["sequence"] for r in s["batch"]]==list(range(s["total"]-len(s["batch"])+1,s["total"]+1)),
            "state continuity")
    if s["champion"] is not None: ev.Model.unpack(s["champion"])
    else: require(s["total"]==0,"missing champion")
    require(type(s["finished"]) is bool and s["native"]==initial()["native"],"state invariants")
    return s


def summary(s):
    return {"scope":s["scope"],"total":s["total"],"accepted":s["accepted"],"failures":s["failures"],
            "optimizer_steps":s["work_steps"],"examples_seen":s["examples_seen"],
            "champion":{k:v for k,v in (s["champion"] or {}).items() if k!="weights"},
            "research":s["stats"],"last_batch":s["last_batch"],
            "run_number":s["run_number"],"run_id":s["run_id"],"trials_this_run":s["run_trials"],
            "campaign_finished":s["finished"],"daily_trials":s["day_trials"],
            "daily_experiment_seconds":round(s["day_seconds"],2),"native":s["native"],"route":route(s)}


def route(s):
    # Never treat synthetic evidence or a GitHub token as private-execution permission.
    options=[(op,a) for op,a in s["stats"].items() if a.get("mechanism_wins",0)>=3 and a["n"]>=5
             and a.get("mechanism_dev_sum",0.)/a["n"]>=.025 and a.get("mechanism_test_sum",0.)/a["n"]>=.025]
    if options:
        op,a=max(options,key=lambda x:x[1]["dev_sum"]/x[1]["n"])
        state="PRIVATE_REVIEW_REQUIRED"
        reason="replicated held-out proxy improvement; translate mechanism to reviewed native experiment"
    else:
        op=None
        state="STAGNATION_DIAGNOSE" if s["total"]>=50 and s["accepted"]==0 else "PUBLIC_RESEARCH"
        reason="insufficient repeated improvement"
    return {"state":state,"hypothesis":op,"reason":reason,
            "private_submitted":False,
            "requires":"protected exact-source review, free execution lease, private durable checkpoint custody and authenticated broker"}


def begin(s,number,run,day):
    require(number>0 and run.isdecimal(),"run identity")
    if number<s["run_number"] or (number==s["run_number"] and s["finished"]):
        return False
    if number==s["run_number"]:
        require(s["run_id"]==run,"run identity mismatch")
    else:
        s.update(run_number=number,run_id=run,run_trials=0,finished=False)
    if day!=s["day"]:
        s.update(day=day,day_trials=0,day_seconds=0.)
    return True


def record(s,row,candidate,seconds):
    require(row["sequence"]==s["total"]+1 and not s["finished"],"duplicate or out of order experiment")
    row["run_id"]=s["run_id"]
    row["head_sha"]=os.environ.get("GITHUB_SHA","test")
    require((candidate is not None)==bool(row.get("accepted")),"promotion mismatch")
    if candidate is not None:
        blob=candidate.pack()
        ev.Model.unpack(blob)
        s["champion"]=blob
        s["accepted"]+=1
    s["total"]+=1
    s["run_trials"]+=1
    s["day_trials"]+=1
    s["day_seconds"]+=seconds
    s["work_steps"]+=row.get("steps",0)
    s["examples_seen"]+=row.get("examples_seen",0)
    failed=row["status"]!="COMPLETE"
    s["failures"]+=int(failed)
    a=s["stats"].setdefault(row["mutation"],dict(n=0,accepted=0,failures=0,dev_sum=0.,test_sum=0.))
    a["n"]+=1; a["accepted"]+=int(candidate is not None); a["failures"]+=int(failed)
    a["dev_sum"]+=row.get("dev_gain",0.);a["test_sum"]+=row.get("test_gain",0.)
    a["mechanism_wins"]=a.get("mechanism_wins",0)+int(row.get("mechanism_win",False))
    a["mechanism_dev_sum"]=a.get("mechanism_dev_sum",0.)+row.get("mechanism_dev",0.)
    a["mechanism_test_sum"]=a.get("mechanism_test_sum",0.)+row.get("mechanism_test",0.)
    # Never attribute a continued control's improvement to the proposed mutation.
    if row.get("selected")=="control":
        a["control_promotions"]=a.get("control_promotions",0)+int(row.get("accepted",False))
    if len(s["batch"])==50:
        # Previous full batch remains immutable in state-branch Git history.
        s["batch"]=[]
    s["batch"].append(row)
    if len(s["batch"])==50:
        s["last_batch"]={"end":s["total"],"first":s["batch"][0]["sequence"],
                         "accepted":sum(x.get("accepted",False) for x in s["batch"]),
                         "failed":sum(x["status"]!="COMPLETE" for x in s["batch"]),
                         "mean_dev_gain":sum(x.get("dev_gain",0) for x in s["batch"])/50,
                         "mean_test_gain":sum(x.get("test_gain",0) for x in s["batch"])/50,
                         "diagnosis":"inspect repeated regression by domain and mutation",
                         "digest":hashlib.sha256(json.dumps(s["batch"],sort_keys=True).encode()).hexdigest()}


class Store:
    def __init__(self,api):
        self.api=api
        self.path="/contents/"+FILE+"?ref="+BRANCH
        self.sha=None

    def load(self):
        try: obj=self.api.get(self.path)
        except Missing: return initial()
        raw=base64.b64decode("".join(obj["content"].split()),validate=True)
        require(len(raw)==obj["size"] and len(raw)<=MAX_STATE,"state size")
        self.sha=obj["sha"]
        return validate(json.loads(raw))

    def save(self,s):
        validate(s)
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        require(len(raw)<MAX_STATE,"state limit")
        data={"branch":BRANCH,"message":f"Public neural research: {s['total']} trials, run {s['run_number']}",
              "content":base64.b64encode(raw).decode()}
        if self.sha: data["sha"]=self.sha
        req=Request("https://api.github.com/repos/"+REPO+"/contents/"+FILE,
                    data=json.dumps(data).encode(),method="PUT",
                    headers={"Authorization":"Bearer "+self.api.token,
                             "Accept":"application/vnd.github+json","Content-Type":"application/json",
                             "User-Agent":"vincent-public-evolution/3"})
        with self.api.opener.open(req,timeout=25) as response:
            result=json.loads(response.read(2_000_000))
        # The contents API SHA is an optimistic lock. Verify exact durable readback.
        expected=hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()
        require(result["content"]["sha"]==expected,"commit mismatch")
        self.sha=expected
        commit=result.get("commit",{}).get("sha")
        require(isinstance(commit,str) and len(commit)==40 and all(c in "0123456789abcdef" for c in commit),"checkpoint commit missing")
        # Read the immutable commit, not a potentially stale moving-branch cache.
        obj=self.api.get("/contents/"+FILE+"?ref="+commit)
        require(obj["sha"]==expected and base64.b64decode("".join(obj["content"].split()))==raw,
                "checkpoint readback mismatch")


def verify_issue(api):
    issue=api.get("/issues/"+str(ISSUE))
    require(issue["title"]==TITLE and issue["body"].startswith(MARKER),"ledger owner mismatch")
    return issue["state"]=="open"


def publish(api,s):
    snap=summary(s)
    body=(MARKER+"\nPublic synthetic models only; no private Vincent weights. "
          "Historical evidence: #16. Close this issue to pause. "
          "Authoritative state and immutable experiment history: "
          "[state branch](https://github.com/"+REPO+"/commits/"+BRANCH+"/"+FILE+").\n\n"
          "```json\n"+json.dumps(snap,indent=2,sort_keys=True)+"\n```")
    api.patch("/issues/"+str(ISSUE),{"body":body})
    print(json.dumps(snap,sort_keys=True),flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as f:f.write(body+"\n")


def cpu_admission():
    # Small public proxy; use measured host/cgroup memory, not advertised hardware.
    pages=os.sysconf("SC_AVPHYS_PAGES"); size=os.sysconf("SC_PAGE_SIZE")
    available=pages*size
    root=Path("/sys/fs/cgroup")
    try:
        cap=(root/"memory.max").read_text().strip()
        if cap!="max":
            available=min(available,int(cap)-int((root/"memory.current").read_text()))
    except (FileNotFoundError,ValueError,OSError):pass
    gib=1024**3
    admitted=min(13*gib,int(.85*available),available-2*gib)
    require(admitted>=2*gib,"insufficient measured public CPU memory")
    soft,hard=resource.getrlimit(resource.RLIMIT_AS)
    if hard!=resource.RLIM_INFINITY:admitted=min(admitted,hard)
    if soft!=resource.RLIM_INFINITY:admitted=min(admitted,soft)
    resource.setrlimit(resource.RLIMIT_AS,(admitted,hard))
    print(json.dumps({"memory_available_bytes":available,"admitted_bytes":admitted,
                      "visible_cpus":len(os.sched_getaffinity(0)),"blas_threads":2}),flush=True)


def main():
    require(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")=="refs/heads/main"
            and os.environ.get("GITHUB_EVENT_NAME") in ("push","workflow_dispatch"),"trusted scheduler context")
    cpu_admission()
    api=GitHub(os.environ["GITHUB_TOKEN"])
    if not verify_issue(api): print("PAUSED_BY_OWNER");return
    store=Store(api);s=store.load()
    number=int(os.environ["GITHUB_RUN_NUMBER"]);run=os.environ["GITHUB_RUN_ID"]
    if not begin(s,number,run,dt.datetime.now(dt.timezone.utc).date().isoformat()):
        print("DUPLICATE_OR_OLD_RUN");return
    deadline=time.monotonic()+CYCLE_SECONDS
    next_feedback=0.
    def sync_feedback():
        nonlocal next_feedback
        if time.monotonic()<next_feedback:return
        next_feedback=time.monotonic()+300. # heartbeat cadence, not a research limit
        try: native_feedback.sync(api)
        except Exception as e: print("NATIVE_FEEDBACK_RETRY",type(e).__name__,flush=True)
    sync_feedback()
    if s["champion"] is None:
        model=ev.Model(ev.Spec(),ev.stable_seed("baseline"))
        t=time.monotonic()
        done=ev.train(model,ev.stable_seed("initial"),ev.BASE_STEPS,deadline=deadline)
        require(done==ev.BASE_STEPS,"baseline incomplete")
        s["day_seconds"]+=time.monotonic()-t
        s["work_steps"]+=done;s["examples_seen"]+=2*done*ev.BATCH
        s["champion"]=model.pack()
        store.save(s)
        print("BASELINE_PERSISTED",s["champion"]["sha256"],flush=True)
    while time.monotonic()+12<deadline:
        if not verify_issue(api) or time.monotonic()+12>=deadline:break
        serial=s["total"]+1
        op=ev.select(s["stats"],serial)
        advisory_enabled=os.environ.get("VINCENT_QWEN_ADVISER")=="1"
        # Persist the recommendation with a completed trial, then consume it only on
        # the next sequence. Interrupted trials retain their deterministic selection.
        if advisory_enabled and s["batch"]:
            previous=s["batch"][-1]
            if previous["sequence"]==serial-1:
                op=qwen_adviser.reviewed_choice(s["stats"],op,previous.get("qwen_advice"))
        advice=None
        if advisory_enabled and s["run_trials"]==0 and time.monotonic()+60<deadline:
            advice=qwen_adviser.advise(s["stats"],deadline=min(deadline-25,time.monotonic()+35))
            print("QWEN_ADVISER",json.dumps(advice,sort_keys=True),flush=True)
        champion=ev.Model.unpack(s["champion"])
        t=time.monotonic()
        try:
            row,candidate=ev.experiment(champion,op,serial,deadline-8)
        except (FloatingPointError,ValueError,ArithmeticError) as e:
            row={"sequence":serial,"mutation":op,"status":"FAILED_"+type(e).__name__,"accepted":False}
            candidate=None
        elapsed=time.monotonic()-t
        if row is None:
            # Incomplete candidate is never promoted; benchmark sequence is retried deterministically.
            s["day_seconds"]+=elapsed
            print("TIME_BOUND_REACHED_BEFORE_COMPLETE_TRIAL",flush=True)
            break
        if advice is not None: row["qwen_advice"]=advice
        record(s,row,candidate,elapsed)
        store.save(s)
        print(json.dumps(row,sort_keys=True),flush=True)
        publish(api,s)
        if time.monotonic()+60<deadline: sync_feedback()
    s["finished"]=True
    store.save(s)
    publish(api,s)


if __name__=="__main__":
    main()

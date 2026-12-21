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
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

from scripts.vincent_controller import GitHub, Missing, GateError, require, REPO
from scripts import vincent_evolution as ev
from scripts import vincent_native_feedback as native_feedback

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
    READ_ATTEMPTS = 3
    WRITE_ATTEMPTS = 3
    RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(self,api):
        self.api=api
        self.path="/contents/"+FILE+"?ref="+BRANCH
        self.sha=None

    @staticmethod
    def _expected_blob_sha(raw):
        return hashlib.sha1(("blob "+str(len(raw))+"\\0").encode()+raw).hexdigest()

    @classmethod
    def _retryable(cls,exc):
        if isinstance(exc,HTTPError):
            return exc.code in cls.RETRYABLE_STATUS
        if isinstance(exc,(URLError,TimeoutError)):
            return True
        message=str(exc)
        if isinstance(exc,GateError):
            if message=="GitHub request unavailable":
                return True
            prefix="GitHub HTTP "
            if message.startswith(prefix):
                try:return int(message[len(prefix):]) in cls.RETRYABLE_STATUS
                except ValueError:return False
        return False

    def _get(self,path):
        # GET is idempotent; retry transient transport/provider failures only.
        for attempt in range(self.READ_ATTEMPTS):
            try:
                return self.api.get(path)
            except Exception as exc:
                if not self._retryable(exc) or attempt+1>=self.READ_ATTEMPTS:
                    raise
                time.sleep(.25*(attempt+1))

    @staticmethod
    def _decode_file(obj):
        require(isinstance(obj,dict) and isinstance(obj.get("sha"),str)
                and isinstance(obj.get("content"),str),"checkpoint file response")
        try:
            raw=base64.b64decode("".join(obj["content"].split()),validate=True)
        except (ValueError,TypeError):
            raise GateError("checkpoint content encoding") from None
        if "size" in obj:
            require(type(obj["size"]) is int and len(raw)==obj["size"],"checkpoint content size")
        return raw

    def _verify_immutable(self,commit,expected,raw):
        require(isinstance(commit,str) and len(commit)==40
                and all(c in "0123456789abcdef" for c in commit),"checkpoint commit missing")
        obj=self._get("/contents/"+FILE+"?ref="+commit)
        require(obj.get("sha")==expected and self._decode_file(obj)==raw,
                "checkpoint immutable readback mismatch")
        self.sha=expected

    def _current_branch_sha(self):
        try:
            obj=self._get(self.path)
        except Missing:
            return None
        raw=self._decode_file(obj)
        require(len(raw)<=MAX_STATE,"checkpoint state size")
        return obj["sha"]

    def _find_immutable_commit(self,expected,raw):
        # Resolve the commit by file path on the authoritative state branch.
        # A matching mutable-branch blob alone is insufficient evidence of durability.
        query=urlencode({"path":FILE,"sha":BRANCH,"per_page":10})
        path="/commits?"+query
        for attempt in range(self.READ_ATTEMPTS):
            commits=self._get(path)
            require(isinstance(commits,list),"checkpoint commit history response")
            for item in commits[:10]:
                commit=item.get("sha") if isinstance(item,dict) else None
                if not isinstance(commit,str) or len(commit)!=40:
                    continue
                try:
                    obj=self._get("/contents/"+FILE+"?ref="+commit)
                except Missing:
                    continue
                if obj.get("sha")==expected and self._decode_file(obj)==raw:
                    self.sha=expected
                    return commit
            if attempt+1<self.READ_ATTEMPTS:
                time.sleep(.25*(attempt+1))
        raise GateError("checkpoint commit not found after ambiguous write")

    def _reconcile_ambiguous_write(self,expected,raw):
        current=self._current_branch_sha()
        if current==expected:
            commit=self._find_immutable_commit(expected,raw)
            self._verify_immutable(commit,expected,raw)
            return True
        # A retry is safe only when authoritative state is still at the
        # exact version originally loaded (or is absent for initial creation).
        if current==self.sha:
            return False
        raise GateError("checkpoint branch changed unexpectedly; refusing overwrite")

    def load(self):
        try: obj=self._get(self.path)
        except Missing: return initial()
        raw=self._decode_file(obj)
        require(len(raw)<=MAX_STATE,"state size")
        self.sha=obj["sha"]
        return validate(json.loads(raw))

    def save(self,s):
        validate(s)
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        require(len(raw)<MAX_STATE,"state limit")
        expected=self._expected_blob_sha(raw)
        data={"branch":BRANCH,"message":f"Public neural research: {s['total']} trials, run {s['run_number']}",
              "content":base64.b64encode(raw).decode()}
        if self.sha: data["sha"]=self.sha
        url="https://api.github.com/repos/"+REPO+"/contents/"+FILE
        headers={"Authorization":"Bearer "+self.api.token,
                 "Accept":"application/vnd.github+json","Content-Type":"application/json",
                 "User-Agent":"vincent-public-evolution/4"}

        for attempt in range(self.WRITE_ATTEMPTS):
            req=Request(url,data=json.dumps(data).encode(),method="PUT",headers=headers)
            try:
                with self.api.opener.open(req,timeout=25) as response:
                    payload=response.read(2_000_000)
            except Exception as exc:
                if not self._retryable(exc):
                    raise
                # A 5xx/timeout/409 can happen after GitHub has committed the
                # contents update. Reconcile before any retry; never blindly PUT.
                if self._reconcile_ambiguous_write(expected,raw):
                    return
                if attempt+1>=self.WRITE_ATTEMPTS:
                    raise GateError("checkpoint write retry budget exhausted") from None
                time.sleep(.5*(attempt+1))
                continue

            try:
                result=json.loads(payload)
            except (ValueError,TypeError):
                # A malformed/truncated response is also ambiguous after PUT.
                if self._reconcile_ambiguous_write(expected,raw):
                    return
                if attempt+1>=self.WRITE_ATTEMPTS:
                    raise GateError("checkpoint response unreadable after retry budget") from None
                time.sleep(.5*(attempt+1))
                continue

            require(isinstance(result,dict) and result.get("content",{}).get("sha")==expected,
                    "checkpoint commit mismatch")
            commit=(result.get("commit") or {}).get("sha")
            self._verify_immutable(commit,expected,raw)
            return
        raise GateError("checkpoint write did not complete")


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

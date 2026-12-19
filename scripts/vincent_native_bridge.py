"""Public evidence -> private native-job proposal; no credentials on public runners.

Provider execution and checkpoint writes require a separately protected, reviewed
private runtime. Local synthetic tests exercise the same state-machine contracts.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.request

REPO="ahmednabeelshah/vincent-ai"
STATE_REF="research/vincent-public-evolution-state"
STATE_PATH="research_state/public_evolution.json"
OPERATORS=("rank","rate","widen","deepen","activation","features","curriculum")
NATIVE_PARAMETERS=617426443
MAX_PER_DAY=3
DAY=86400
HEX=re.compile(r"[0-9a-f]{64}\Z")
COMMIT=re.compile(r"[0-9a-f]{40}\Z")
SAFE_STATES={"PENDING","RUNNING","SUCCESS","FAILED","CANCELED","QUOTA_HOLD","UNKNOWN"}
FEEDBACK_STATES={"NO_QUALIFIED_HYPOTHESIS","ADMISSION_HOLD","PREPARED","SUBMITTED",
                 "RUNNING","REJECTED","ELIGIBLE_RESEARCH","QUOTA_HOLD","FAILED"}
MAX_RECEIPT=32768


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def is_int(x,lo=0,hi=10**15):return type(x) is int and lo<=x<=hi


def pin(x,pattern=HEX):return isinstance(x,str) and pattern.fullmatch(x) is not None


def private_runtime():
    require(os.environ.get("GITHUB_ACTIONS")!="true" and
            os.environ.get("VINCENT_CPU_PROFILE")!="github-public",
            "private runtime required")


def qualify(state):
    """Public proxy evidence proposes experiments, never authorizes execution."""
    require(state.get("schema")==3 and state.get("scope")=="PUBLIC_SYNTHETIC_ONLY",
            "untrusted public evidence schema")
    stats=state.get("stats",{})
    total=state.get("total")
    require(is_int(total) and isinstance(stats,dict) and
            sum(x["n"] for x in stats.values())==total,"public counters")
    proposals=[]
    for op in OPERATORS:
        a=stats.get(op,{})
        if not a:continue
        n=a["n"];w=a.get("mechanism_wins",0)
        d=a.get("mechanism_dev_sum",0.);t=a.get("mechanism_test_sum",0.)
        require(is_int(n,1) and is_int(w,0,n) and
                all(type(v) in (int,float) and math.isfinite(v) and abs(v)<=n for v in (d,t)),
                "mechanism evidence")
        if n>=5 and w>=3 and d/n>=.025 and t/n>=.025:
            # One reviewed native translation per mechanism version. No requeue on
            # every public heartbeat or just because the public score changes.
            key=digest(["vincent-native-transfer-v1",op,NATIVE_PARAMETERS])
            proposals.append(dict(request_id=key,mechanism=op,proxy_trials=n,
                replicated_wins=w,mean_dev_gain=round(d/n,8),mean_test_gain=round(t/n,8),
                public_total=total,scope="PROPOSAL_ONLY"))
    return sorted(proposals,key=lambda x:(-x["mean_dev_gain"],x["request_id"]))


def initial():
    return dict(version=1,attempts=[],active=None,completed={},feedback=None,hold_until=0)


def validate_state(s):
    require(set(s)==set(initial()) and s["version"]==1,"private journal schema")
    require(isinstance(s["attempts"],list) and len(s["attempts"])<=10000 and
            all(is_int(x,1) for x in s["attempts"]) and s["attempts"]==sorted(s["attempts"]),
            "submission clock")
    require(is_int(s["hold_until"]),"quota hold clock")
    require(isinstance(s["completed"],dict) and all(pin(x) for x in s["completed"]),
            "completed request keys")
    a=s["active"]
    if a is not None:
        require(pin(a["request_id"]) and pin(a["source"],COMMIT) and pin(a["review_digest"])
                and a["state"] in ("RESERVED","SUBMITTED") and
                (a["run_id"] is None or is_int(a["run_id"],1)) and
                ((a["state"]=="RESERVED")== (a["run_id"] is None)), "active lease")
    return s


def rolling_count(s,now):
    require(is_int(now,1) and (not s["attempts"] or now>=s["attempts"][-1]),"clock rollback")
    return sum(now-DAY<t<=now for t in s["attempts"])


def admission_ok(a):
    return (all(a.get(k) is True for k in ("databricks_oauth_verified",
                "standing_policy_valid","inventory_scope_attested","free_compute_verified",
                "private_acl_verified","single_writer_verified","durable_checkpoint_verified"))
            and a.get("accelerator")=="CPU" and a.get("paid_compute") is False
            and a.get("active_run_count")==0)


def prepared_ok(p,request):
    return (p.get("state")=="READY" and p.get("request_id")==request["request_id"]
            and p.get("mechanism")==request["mechanism"] and p.get("accelerator")=="CPU"
            and p.get("paid_compute") is False and p.get("approved_source") is True
            and p.get("ci_passed") is True and p.get("resume_verified") is True
            and pin(p.get("source"),COMMIT) and pin(p.get("review_digest")))


def feedback(state,**kw):
    require(state in FEEDBACK_STATES,"feedback label")
    out={"schema":1,"state":state,"native_parameters":NATIVE_PARAMETERS}
    # Never publish raw notebooks, source paths, prompts, tokens, weights, or private errors.
    for k in ("request_id","mechanism","run_id","optimizer_steps","correct","tested","pair_both",
              "pairs","checkpoint_committed","parent_unchanged","promotion_eligible"):
        if k not in kw:continue
        value=kw[k]
        if k=="request_id":require(pin(value),"request id")
        elif k=="mechanism":require(value in OPERATORS,"operator")
        elif k in ("checkpoint_committed","parent_unchanged","promotion_eligible"):
            require(type(value) is bool,"feedback bool")
        else:require(is_int(value),"feedback counter")
        out[k]=value
    for a,b in (("correct","tested"),("pair_both","pairs")):
        if a in out:require(a in out and b in out and out[a]<=out[b],"feedback bounds")
    return out


def tick(store,broker,public_state,now):
    """Single protected writer. Broker alone can attest/review/submit.

    Store.save MUST ensure durable CAS before a provider call. If response is
    lost, keep RESERVED; on next tick reconcile by the same idempotency key.
    UNKNOWN never releases a lease. No paid or quota fallback.
    """
    private_runtime()
    s=validate_state(store.load())
    a=s["active"]
    if a is not None:
        result=broker.lookup(a["request_id"],a["run_id"])
        status=result.get("state","UNKNOWN")
        require(status in SAFE_STATES,"provider status")
        if status in ("PENDING","RUNNING","UNKNOWN"):
            if result.get("run_id") and a["run_id"] is None:
                require(is_int(result["run_id"],1),"run id")
                a.update(state="SUBMITTED",run_id=result["run_id"]);store.save(s)
            return feedback("RUNNING" if a["run_id"] else "ADMISSION_HOLD",
                            request_id=a["request_id"])
        # A terminal result must come from the registered exact run, or an
        # explicit provider-confirmed no-submission quota rejection.
        no_run=(status=="QUOTA_HOLD" and result.get("no_run_confirmed") is True
                and a["run_id"] is None)
        known=(is_int(result.get("run_id"),1) and result["run_id"]==a["run_id"]
               and result.get("request_id")==a["request_id"]
               and result.get("source")==a["source"] and result.get("review_digest")==a["review_digest"])
        require(no_run or known,"unreconciled terminal provider evidence")
        verified_success=(status=="SUCCESS" and result.get("actual_model") is True
                and result.get("full_parameters")==NATIVE_PARAMETERS
                and is_int(result.get("optimizer_steps"),1)
                and result.get("checkpoint_committed") is True
                and result.get("parent_unchanged") is True
                and result.get("promotion_eligible") is True
                and is_int(result.get("tested"),1) and is_int(result.get("correct"),0,result["tested"])
                and is_int(result.get("pairs"),1) and is_int(result.get("pair_both"),0,result["pairs"]))
        label=("ELIGIBLE_RESEARCH" if verified_success else "QUOTA_HOLD" if status=="QUOTA_HOLD"
               else "REJECTED" if status=="SUCCESS" else "FAILED")
        fb=feedback(label,request_id=a["request_id"],**{k:v for k,v in result.items() if k in
                    ("run_id","optimizer_steps","correct","tested","pair_both","pairs","checkpoint_committed","parent_unchanged","promotion_eligible") and v is not None})
        # Never reinterpret eligibility or automatically release into production.
        if no_run:s["hold_until"]=now+DAY
        else:s["completed"][a["request_id"]]=fb
        s["feedback"]=fb;s["active"]=None;store.save(s)
        return fb
    candidates=[x for x in qualify(public_state) if x["request_id"] not in s["completed"]]
    if not candidates:return feedback("NO_QUALIFIED_HYPOTHESIS")
    req=candidates[0]
    if now<s["hold_until"] or rolling_count(s,now)>=MAX_PER_DAY:return feedback("QUOTA_HOLD",request_id=req["request_id"])
    if not admission_ok(broker.admission()):return feedback("ADMISSION_HOLD",request_id=req["request_id"])
    p=broker.prepare(req)
    if not prepared_ok(p,req):return feedback("ADMISSION_HOLD",request_id=req["request_id"])
    # Spend the attempt and commit the exclusive reservation BEFORE submission.
    s["attempts"].append(now)
    s["active"]=dict(request_id=req["request_id"],source=p["source"],
                    review_digest=p["review_digest"],state="RESERVED",run_id=None)
    store.save(s)
    result=broker.submit(p,idempotency_key=req["request_id"])
    if result.get("state")=="SUBMITTED" and is_int(result.get("run_id"),1):
        s["active"].update(state="SUBMITTED",run_id=result["run_id"]);store.save(s)
        return feedback("SUBMITTED",request_id=req["request_id"],run_id=result["run_id"])
    # Uncertain API response never unlocks a request or resubmits automatically.
    return feedback("ADMISSION_HOLD",request_id=req["request_id"])


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def public_state():
    # Fixed public-only endpoint, no credentials. Private broker does not send
    # data to this path; Free Edition egress restrictions can safely block it.
    import base64
    url=f"https://api.github.com/repos/{REPO}/contents/{STATE_PATH}?ref={STATE_REF}"
    req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json",
                                           "User-Agent":"vincent-native-transfer/1"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=10) as f:raw=f.read(1500001)
    require(len(raw)<=1500000,"public response budget")
    obj=json.loads(raw)
    data=base64.b64decode("".join(obj["content"].split()),validate=True)
    require(len(data)==obj["size"] and len(data)<1000000,"public state budget")
    # Verify the content-addressed Git object returned.
    gitsha=hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()
    require(gitsha==obj["sha"],"public state digest")
    return json.loads(data)

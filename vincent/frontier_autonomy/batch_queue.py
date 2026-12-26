"""Persistent bounded multi-contributor CPU micro-experiment queue.

Data-only allowlisted specifications; never executes submitted Python or accesses
native weights. GitHub CAS ledger reserves quota before computation, then
immutable receipts are reconciled before queue advancement.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import json
import os
import re
import time

from .batch_kernels import KERNELS, VERSION, execute
from .batch_store import BRANCH, REPO, MAX_BYTES, GitStore, LocalStore, digest

AUTH = "VERIFIED_FREE_PUBLIC_CPU"
AUTHORS = frozenset(("chatgpt","claude","deepseek","antigravity","kimi","qwen","owner"))
MAX_CYCLE = 1500
MAX_CYCLE_SECONDS = 30
MAX_DAILY_SECONDS = 2880
MAX_DAILY_TRIALS = 144000
MAX_LIFETIME_RECEIPT_BYTES = 128_000_000
MIN_INTERVAL = 900
MAX_SEED = 1_000_000
MAX_PLANS = 256
LEASE_SECONDS = 150
SCHEMA = 1

def new_ledger():
    return {"schema":SCHEMA,"kernel_version":VERSION,"groups":{},"lease":None,
            "day":None,"reserved_seconds":0,"reserved_trials":0,"last_start":None,
            "completed":0,"verdicts":{},"duplicates":0,"interrupted":0,"seen_submissions":[],"reserved_receipt_bytes":0}

def _intervals(ranges):
    out=[]
    for a,b in sorted(ranges):
        if not out or a>out[-1][1]: out.append([a,b])
        else: out[-1][1]=max(out[-1][1],b)
    return out

def _subtract(ranges,covered):
    out=[]
    for start,end in ranges:
        pos=start
        for a,b in covered:
            if b<=pos: continue
            if a>=end: break
            if a>pos: out.append([pos,min(a,end)])
            pos=max(pos,b)
            if pos>=end: break
        if pos<end: out.append([pos,end])
    return out

def _count(ranges): return sum(b-a for a,b in ranges)

def _gid(kind,width): return digest([VERSION,kind,width])

def _validate_inbox(inbox):
    if not isinstance(inbox,dict) or set(inbox)!={"schema","plans"} or inbox["schema"]!=1:
        raise ValueError("Invalid batch schema")
    if not isinstance(inbox["plans"],list) or len(inbox["plans"])>MAX_PLANS:
        raise ValueError("Batch plan bound exceeded")
    for p in inbox["plans"]:
        if (not isinstance(p,dict) or set(p)!={"author","kernel","width","seed_start","seed_count"}
                or p["author"] not in AUTHORS or p["kernel"] not in KERNELS
                or type(p["width"]) is not int or p["width"] not in KERNELS[p["kernel"]]
                or type(p["seed_start"]) is not int or type(p["seed_count"]) is not int
                or not 0<=p["seed_start"]<MAX_SEED or not 1<=p["seed_count"]<=100000
                or p["seed_start"]+p["seed_count"]>MAX_SEED):
            raise ValueError("Unregistered or out-of-bounds data-only batch plan")

def _validate_ledger(state):
    if not isinstance(state,dict) or state.get("schema")!=1 or state.get("kernel_version")!=VERSION:
        raise ValueError("Missing or incompatible pre-initialized ledger")
    if set(state)!=set(new_ledger()) or not isinstance(state["groups"],dict) or len(state["groups"])>sum(map(len,KERNELS.values())):
        raise ValueError("Unexpected ledger schema")
    seen=state["seen_submissions"]
    if (not isinstance(seen,list) or len(seen)>4096 or seen!=sorted(set(seen)) or
            any(not isinstance(x,str) or not re.fullmatch(r"[a-f0-9]{64}",x) for x in seen)):
        raise ValueError("Invalid submission registry")
    for k in ("reserved_seconds","reserved_trials","completed","duplicates","interrupted","reserved_receipt_bytes"):
        if type(state[k]) is not int or state[k]<0: raise ValueError("Invalid ledger counter")
    if (state["reserved_seconds"]>MAX_DAILY_SECONDS or state["reserved_trials"]>MAX_DAILY_TRIALS or
            state["reserved_receipt_bytes"]>MAX_LIFETIME_RECEIPT_BYTES):
        raise ValueError("Ledger exceeds quota")
    if state["day"] is not None: dt.date.fromisoformat(state["day"])
    if state["last_start"] is not None and (type(state["last_start"]) is not int or state["last_start"]<0):
        raise ValueError("Invalid ledger clock")
    for gid,g in state["groups"].items():
        if (set(g)!={"kernel","width","authors","admitted","pending"} or g["kernel"] not in KERNELS
                or g["width"] not in KERNELS[g["kernel"]] or gid!=_gid(g["kernel"],g["width"])
                or not set(g["authors"])<=AUTHORS): raise ValueError("Invalid ledger group")
        for key in ("admitted","pending"):
            ranges=g[key]
            if (not isinstance(ranges,list) or len(ranges)>1024 or
                    any(not isinstance(x,list) or len(x)!=2 or any(type(i) is not int for i in x)
                        or not 0<=x[0]<x[1]<=MAX_SEED for x in ranges) or _intervals(ranges)!=ranges):
                raise ValueError("Invalid ledger ranges")
        if _subtract(g["pending"],g["admitted"]): raise ValueError("Unadmitted pending seeds")
    finished=sum(_count(g["admitted"])-_count(g["pending"]) for g in state["groups"].values())
    if (finished!=state["completed"] or not isinstance(state["verdicts"],dict)
            or set(state["verdicts"])-{"PASS_SCREEN","REJECT_SCREEN","ERROR"}
            or any(type(x) is not int or x<0 for x in state["verdicts"].values())
            or sum(state["verdicts"].values())!=finished):
        raise ValueError("Ledger completion accounting mismatch")

def ingest(state,inbox):
    _validate_inbox(inbox)
    duplicates=added=0
    seen=set(state["seen_submissions"])
    for p in inbox["plans"]:
        submission=digest(p)
        if submission in seen: continue
        if len(seen)>=4096: raise ValueError("Submission registry capacity reached")
        seen.add(submission)
        kind,width=p["kernel"],p["width"]
        g=state["groups"].setdefault(_gid(kind,width),{"kernel":kind,"width":width,"authors":[],"admitted":[],"pending":[]})
        g["authors"]=sorted(set(g["authors"])|{p["author"]})
        proposed=[[p["seed_start"],p["seed_start"]+p["seed_count"]]]
        new=_subtract(proposed,g["admitted"])
        n=_count(new); added+=n; duplicates+=p["seed_count"]-n
        g["admitted"]=_intervals(g["admitted"]+new)
        g["pending"]=_intervals(g["pending"]+new)
    state["seen_submissions"]=sorted(seen)
    state["duplicates"]+=duplicates
    return added,duplicates

def _claims(state,limit):
    out=[]
    # Round robin group ordering by fewest completed cases (avoids starving other mechanisms).
    for gid,g in sorted(state["groups"].items(),key=lambda x:(_count(x[1]["admitted"])-_count(x[1]["pending"]),x[0])):
        for a,b in g["pending"]:
            n=min(limit,b-a)
            if n: out.append([gid,a,a+n]); limit-=n
            if not limit: return out
    return out

def _iter_claims(state,claims):
    for gid,a,b in claims:
        g=state["groups"][gid]
        for seed in range(a,b):
            yield gid,seed,g["kernel"],g["width"]

def _validate_lease(state):
    lease=state["lease"]
    if (not isinstance(lease,dict) or set(lease)!={"id","run_id","commit","started","claims"}
            or not re.fullmatch(r"[a-f0-9]{64}",lease["id"]) or type(lease["started"]) is not int
            or lease["started"]!=state["last_start"] or not isinstance(lease["claims"],list)):
        raise ValueError("Invalid lease")
    if lease["id"]!=digest([lease["run_id"],lease["commit"],lease["started"],lease["claims"]]):
        raise ValueError("Lease identity mismatch")
    n=0; seen={}
    for gid,a,b in lease["claims"]:
        if gid not in state["groups"] or type(a) is not int or type(b) is not int or not 0<=a<b<=MAX_SEED:
            raise ValueError("Invalid claim range")
        if _subtract([[a,b]],state["groups"][gid]["pending"]) or _subtract([[a,b]],seen.get(gid,[]))!=[[a,b]]:
            raise ValueError("Non-pending or overlapping claim")
        seen[gid]=_intervals(seen.get(gid,[])+[[a,b]]); n+=b-a
    if not 1<=n<=MAX_CYCLE: raise ValueError("Invalid claimed count")
    return lease

def _receipt_name(lease): return "receipts/"+lease["id"]+".json"

def _finalize(state,receipt):
    lease=_validate_lease(state)
    if (not isinstance(receipt,dict) or set(receipt)!={"schema","lease","actual_model","results","sha256"}
            or receipt["schema"]!=1 or receipt["lease"]!=lease or receipt["actual_model"] is not False
            or receipt["sha256"]!=digest([lease,receipt["results"]])):
        raise ValueError("Unverified receipt")
    results=receipt["results"]
    claims=list(_iter_claims(state,lease["claims"]))
    if not isinstance(results,list) or not 0<=len(results)<=len(claims):
        raise ValueError("Unexpected receipt length")
    for r,(gid,seed,kind,width) in zip(results,claims):
        if (r.get("trial_id")!=digest([VERSION,kind,width,seed]) or r.get("group")!=gid
                or r.get("seed")!=seed or r.get("actual_model") is not False
                or r.get("promotion_allowed") is not False
                or r.get("verdict") not in ("PASS_SCREEN","REJECT_SCREEN","ERROR")
                or type(r.get("wall_ns")) is not int or r["wall_ns"]<0
                or not isinstance(r.get("metrics"),dict)):
            raise ValueError("Invalid or out-of-order execution result")
        state["groups"][gid]["pending"]=_subtract(state["groups"][gid]["pending"],[[seed,seed+1]])
        state["verdicts"][r["verdict"]]=state["verdicts"].get(r["verdict"],0)+1
    state["completed"]+=len(results)
    state["lease"]=None
    return len(results)

def status(state):
    _validate_ledger(state)
    return {"completed":state["completed"],"queued":sum(_count(g["pending"]) for g in state["groups"].values()),
            "verdicts":state["verdicts"],"reserved_seconds_today":state["reserved_seconds"],
            "reserved_trials_today":state["reserved_trials"],"utc_day":state["day"],
            "reserved_receipt_bytes":state["reserved_receipt_bytes"],
            "lease_active":state["lease"] is not None,"actual_model":False,"api_tokens":0,
            "promotion_allowed":False,"scope":"PUBLIC_SYNTHETIC_ONLY"}

def cycle(store,*,run_id,commit,now=None,clock=time.monotonic,limit=MAX_CYCLE,seconds=MAX_CYCLE_SECONDS):
    if type(limit) is not int or not 1<=limit<=MAX_CYCLE or type(seconds) is not int or not 1<=seconds<=MAX_CYCLE_SECONDS:
        raise ValueError("Invalid cycle bounds")
    now=int(time.time()) if now is None else now
    if type(now) is not int or now<0 or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}",run_id) or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}",commit):
        raise ValueError("Invalid execution identity")
    state,version=store.read("ledger.json")
    _validate_ledger(state)
    def save():
        _validate_ledger(state)
        return store.cas("ledger.json",version,state)
    if state["last_start"] is not None and now<state["last_start"]:
        return {"status":"CLOCK_HOLD",**status(state)}
    if state["lease"] is not None:
        lease=_validate_lease(state)
        receipt,_=store.read(_receipt_name(lease))
        if receipt is not None:
            n=_finalize(state,receipt)
            return {"status":"RECONCILED" if save() else "CAS_HOLD","executed":n,**status(state)}
        if now<lease["started"]+LEASE_SECONDS:
            return {"status":"LEASE_ACTIVE",**status(state)}
        state["lease"]=None
        state["interrupted"]+=1  # conservatively retain reserved quota
        return {"status":"INTERRUPTED_REQUEUED" if save() else "CAS_HOLD",**status(state)}
    if state["last_start"] is not None and now-state["last_start"]<MIN_INTERVAL:
        return {"status":"CADENCE_HOLD",**status(state)}
    day=dt.datetime.fromtimestamp(now,dt.timezone.utc).date().isoformat()
    if state["day"]!=day:
        state.update(day=day,reserved_seconds=0,reserved_trials=0)
    if state["reserved_receipt_bytes"]+MAX_BYTES>MAX_LIFETIME_RECEIPT_BYTES:
        return {"status":"STORAGE_QUOTA_HOLD",**status(state)}
    if state["reserved_seconds"]+seconds>MAX_DAILY_SECONDS:
        return {"status":"DAILY_TIME_HOLD",**status(state)}
    limit=min(limit,MAX_DAILY_TRIALS-state["reserved_trials"])
    if not limit: return {"status":"DAILY_TRIAL_HOLD",**status(state)}
    inbox,_=store.read("inbox.json")
    added,duplicates=ingest(state,inbox)
    claims=_claims(state,limit)
    if not claims:
        return {"status":"EMPTY" if not (added or duplicates) or save() else "CAS_HOLD",**status(state)}
    n=sum(b-a for _,a,b in claims)
    lease={"run_id":run_id,"commit":commit,"started":now,"claims":claims,
           "id":digest([run_id,commit,now,claims])}
    state.update(lease=lease,last_start=now,reserved_seconds=state["reserved_seconds"]+seconds,
                 reserved_trials=state["reserved_trials"]+n,
                 reserved_receipt_bytes=state["reserved_receipt_bytes"]+MAX_BYTES)
    if not save(): return {"status":"CAS_HOLD","executed":0}
    # Claim is durable before any computation. On crash it can be retried;
    # the full reserved budget remains charged, including failed attempts.
    results=[]
    deadline=clock()+seconds
    for gid,seed,kind,width in _iter_claims(state,claims):
        if clock()+.05>=deadline: break
        start=time.perf_counter_ns()
        try:
            result=execute(kind,width,seed)
        except Exception:
            result={"verdict":"ERROR","metrics":{},"wall_ns":time.perf_counter_ns()-start,
                    "actual_model":False,"promotion_allowed":False}
        results.append({"trial_id":digest([VERSION,kind,width,seed]),"group":gid,"seed":seed,**result})
    receipt={"schema":1,"lease":lease,"actual_model":False,"results":results,
             "sha256":digest([lease,results])}
    # Create-only receipt; never overwrite a competing receipt.
    if not store.cas(_receipt_name(lease),None,receipt):
        return {"status":"RECEIPT_CAS_HOLD","executed":len(results)}
    fresh,fresh_version=store.read("ledger.json")
    _validate_ledger(fresh)
    if fresh.get("lease")!=lease: return {"status":"FINALIZE_HOLD","executed":len(results)}
    n=_finalize(fresh,receipt)
    if not store.cas("ledger.json",fresh_version,fresh): return {"status":"FINALIZE_HOLD","executed":n}
    return {"status":"COMPLETED_BATCH","executed":n,"newly_admitted":added,
            "duplicate_attempts":duplicates,**status(fresh)}

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("cycle","status"))
    ap.add_argument("--local-state-dir")
    args=ap.parse_args(argv)
    if args.local_state_dir:
        store=LocalStore(args.local_state_dir)
    else:
        if (os.environ.get("VINCENT_BATCH_FREE_ATTESTATION")!=AUTH or
            os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main"
            or os.environ.get("RUNNER_ENVIRONMENT")!="github-hosted" or os.environ.get("RUNNER_OS")!="Linux"
            or not re.fullmatch(r"[a-f0-9]{40}",os.environ.get("GITHUB_SHA",""))
            or os.environ.get("CUDA_VISIBLE_DEVICES","") not in ("","-1")
            or any(os.environ.get(k) for k in ("DATABRICKS_HOST","DATABRICKS_TOKEN","DATABRICKS_RUNTIME_VERSION"))):
            print(json.dumps({"status":"AUTHORIZATION_HOLD"})); return 0
        store=GitStore(os.environ.get("GITHUB_TOKEN"))
        if args.command=="cycle" and not store.owner_open():
            print(json.dumps({"status":"OWNER_PAUSED"})); return 0
    if args.command=="status":
        result=status(store.read("ledger.json")[0])
    else:
        result=cycle(store,run_id=os.environ.get("GITHUB_RUN_ID","local"),
                     commit=os.environ.get("GITHUB_SHA","local"))
    print(json.dumps(result,sort_keys=True))
    return 0

if __name__=="__main__": raise SystemExit(main())

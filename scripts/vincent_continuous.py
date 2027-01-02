"""Small public neural research cycles. No private model, secrets, trading or remote compute."""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

ARMS = ("scaled-linear", "digits-linear", "scaled-mlp", "scaled-pair", "digits-pair")
DOMAINS = ("arithmetic", "comparison", "toy-pnl")
ISSUE = 16
TITLE = "Vincent autonomous research memory — continuous experiments"
MARKER = "<!-- vincent-continuous-research:v2 -->\n"
ARCHIVE = "<!-- vincent-continuous-batch:v2:"
REPO = "ahmednabeelshah/vincent-ai"


def pairs(seed, split, count=16):
    """Matched counterfactuals; disjoint base operand intervals. No label-derived features."""
    rng = random.Random(seed + {"train": 11, "dev": 22, "test": 33}[split])
    lo, hi = {"train": (20, 79), "dev": (100, 159), "test": (200, 259)}[split]
    out = []
    for d, domain in enumerate(DOMAINS):
        for a in rng.sample(range(lo, hi), count):
            b, k = rng.randint(2, 12), rng.randint(1, 5)
            if domain == "arithmetic":
                x, y = (a, b, a+b-k), (a, b, a+b+k)
                truth = lambda v: v[0]+v[1]>v[2]
            elif domain == "comparison":
                x, y = (a+k, a, 0), (a, a+k, 0)
                truth = lambda v: v[0]>v[1]
            else:
                x, y = (a, a+b+k, b), (a, a+b-k, b)
                truth = lambda v: v[1]-v[0]-v[2]>0
            assert truth(x) and not truth(y)
            out.append((d, x, y))
    rng.shuffle(out)
    return out


def feature(d, values, mode):
    domain = [float(d == i) for i in range(len(DOMAINS))]
    if mode.startswith("digits"):
        # Positional decimal digits, no comparison, difference or answer feature.
        return domain + [float((v//10**p)%10)/9 for v in values for p in (2, 1, 0)]
    scale = max(1, *values) if mode.startswith("scaled") else 300
    return domain + [v/scale for v in values]


def sigmoid(z):
    return 1/(1+math.exp(-max(-40, min(40, z))))


class Tiny:
    """Bounded serial SGD; a zero-hidden linear head or 8-unit tanh network."""
    def __init__(self, dim, hidden, seed):
        r = random.Random(seed)
        self.hidden = [[r.uniform(-.2,.2) for _ in range(dim+1)] for _ in range(hidden)]
        self.w = [r.uniform(-.2,.2) for _ in range((hidden or dim)+1)]

    def forward(self, v):
        x = v + [1.]
        h = [math.tanh(sum(a*b for a,b in zip(w,x))) for w in self.hidden] if self.hidden else v
        h = h + [1.]
        return sum(a*b for a,b in zip(self.w,h)), x, h

    def update_pair(self, a, ga, b, gb, lr):
        _, xa, ha = a
        _, xb, hb = b
        old = self.w[:]
        for i in range(len(self.w)):
            self.w[i] -= lr*(ga*ha[i]+gb*hb[i])/2
        for j,w in enumerate(self.hidden):
            g1 = ga*old[j]*(1-ha[j]**2)
            g2 = gb*old[j]*(1-hb[j]**2)
            for i in range(len(w)):
                w[i] -= lr*(g1*xa[i]+g2*xb[i])/2


def fit(rows, arm, seed):
    v = feature(rows[0][0], rows[0][1], arm)
    model = Tiny(len(v), 8 if arm.endswith(("mlp","pair")) else 0, seed)
    rng = random.Random(seed+49)
    for _ in range(16):
        for i in rng.sample(range(len(rows)), len(rows)):
            d,p,n = rows[i]
            a,b = model.forward(feature(d,p,arm)), model.forward(feature(d,n,arm))
            # Binary CE plus pair-ranking correction, with both gradients evaluated before update.
            margin = .8*sigmoid(1-a[0]+b[0]) if arm.endswith("pair") else 0.
            model.update_pair(a,sigmoid(a[0])-1-margin,b,sigmoid(b[0])+margin,.08)
    return model


def score(model, rows, arm):
    correct=both=same=0
    for d,p,n in rows:
        yp=model.forward(feature(d,p,arm))[0]>0
        yn=model.forward(feature(d,n,arm))[0]>0
        correct += int(yp)+int(not yn)
        both += int(yp and not yn)
        same += int(yp==yn)
    return {"correct":correct,"tested":2*len(rows),"both":both,"pairs":len(rows),"same":same}


def choose(arms, total):
    # Explore each mechanism, then select using accumulated development performance.
    pending=[a for a in ARMS if arms.get(a,{}).get("n",0)<3]
    if pending:return pending[0]
    return max(ARMS,key=lambda a:(arms[a]["dev_gain"]/arms[a]["n"] +
        .15*math.sqrt(math.log(max(total,2))/arms[a]["n"]), -ARMS.index(a)))


def experiment(seed, arm):
    start=time.monotonic()
    train=pairs(seed,"train",24)
    dev=pairs(seed,"dev")
    test=pairs(seed,"test")
    baseline=fit(train,"raw-linear",seed)
    candidate=fit(train,arm,seed)
    bd=score(baseline,dev,"raw-linear"); cd=score(candidate,dev,arm)
    bt=score(baseline,test,"raw-linear"); ct=score(candidate,test,arm)
    dg=(cd["both"]-bd["both"])/cd["pairs"]
    tg=(ct["both"]-bt["both"])/ct["pairs"]
    good=cd["correct"]/cd["tested"]>=.65 and cd["both"]/cd["pairs"]>=.5 and dg>=.1
    eligible=good and ct["correct"]/ct["tested"]>=.65 and ct["both"]/ct["pairs"]>=.5 and tg>=.1
    return {"seed":seed,"arm":arm,"status":"COMPLETE","dev_base":bd,"dev":cd,"test_base":bt,"test":ct,
            "dev_gain":round(dg,6),"test_gain":round(tg,6),"eligible":eligible,
            "seconds":round(time.monotonic()-start,3)}


def validate(obj):
    if set(obj)!={"schema","total","batch","arms","last_run","last_batch","route","actual"} or obj["schema"]!=2:
        raise ValueError("ledger schema")
    if type(obj["total"]) is not int or obj["total"]<0 or not isinstance(obj["batch"],list) or len(obj["batch"])>50:
        raise ValueError("ledger bounds")
    if obj["total"]<len(obj["batch"]) or not isinstance(obj["arms"],dict) or set(obj["arms"])-set(ARMS):
        raise ValueError("ledger stats")
    for a,s in obj["arms"].items():
        if set(s)!={"n","dev_gain","test_gain","eligible","failures"} or type(s["n"]) is not int or s["n"]<1 or not 0<=s["eligible"]<=s["n"] or not 0<=s["failures"]<=s["n"]:
            raise ValueError("arm stats")
        if not math.isfinite(s["dev_gain"]) or not math.isfinite(s["test_gain"]):raise ValueError("nonfinite gain")
    if sum(s["n"] for s in obj["arms"].values()) != obj["total"]:raise ValueError("count mismatch")
    rows=obj["batch"]
    if rows and [r["sequence"] for r in rows]!=list(range(obj["total"]-len(rows)+1,obj["total"]+1)):
        raise ValueError("noncontiguous ledger")
    if obj["last_run"] is not None and (not isinstance(obj["last_run"],str) or not obj["last_run"].isdecimal()):
        raise ValueError("run identity")
    return obj


def route(obj):
    # Public proxy evidence only; never turn a synthetic benchmark into authorization.
    candidates=[(a,s) for a,s in obj["arms"].items() if s["n"]>=8 and s["eligible"]>=5
                and s["dev_gain"]/s["n"]>=.1 and s["test_gain"]/s["n"]>=.1]
    if candidates:
        a,s=max(candidates,key=lambda item:item[1]["dev_gain"]/item[1]["n"])
        return {"state":"PRIVATE_REVIEW_REQUIRED","reason":"repeated matched public proxy gains; evaluate upstream mechanism on actual model",
                "hypothesis":a,"sample_count":s["n"],"max_cpu_runs_per_day":3,
                "private_submitted":False,"admission":"exact reviewed native source, signed broker, free CPU lease, durable checkpoint readiness"}
    return {"state":"PUBLIC_RESEARCH" if obj["total"]<50 else "STAGNATION_REVIEW",
            "reason":"insufficient repeated held-out pair improvement","max_cpu_runs_per_day":3,"private_submitted":False}


def record(obj, row, run):
    if obj["last_run"]==run:return False
    if len(obj["batch"])>=50:raise ValueError("archive required")
    if row["arm"] not in ARMS:raise ValueError("unknown mechanism")
    obj["total"]+=1
    row=dict(row,sequence=obj["total"],run=run)
    obj["batch"].append(row)
    a=obj["arms"].setdefault(row["arm"],{"n":0,"dev_gain":0.,"test_gain":0.,"eligible":0,"failures":0})
    a["n"]+=1;a["dev_gain"]+=row.get("dev_gain",0.);a["test_gain"]+=row.get("test_gain",0.)
    a["eligible"]+=int(row.get("eligible",False));a["failures"]+=int(row["status"]!="COMPLETE")
    obj["last_run"]=run
    obj["route"]=route(obj)
    validate(obj)
    return True


def snapshot(obj):
    return {"total":obj["total"],"arms":obj["arms"],"route":obj["route"],
            "completed":sum(s["n"]-s["failures"] for s in obj["arms"].values()),
            "eligible":sum(s["eligible"] for s in obj["arms"].values())}


def archive_body(obj):
    if len(obj["batch"])!=50:raise ValueError("must archive exactly 50")
    data=json.dumps({"rows":obj["batch"],"analysis":snapshot(obj)},sort_keys=True,separators=(",",":"),allow_nan=False)
    pin=hashlib.sha256(data.encode()).hexdigest()
    return ARCHIVE+pin+" -->\n"+data


def main():
    from scripts.vincent_controller import GitHub, require
    import urllib.request
    require(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")=="refs/heads/main"
            and os.environ.get("GITHUB_EVENT_NAME") in ("schedule","workflow_dispatch","push"),"scheduler context")
    run=os.environ["GITHUB_RUN_ID"]
    require(run.isdecimal(),"run identity")
    api=GitHub(os.environ["GITHUB_TOKEN"])
    path="/issues/"+str(ISSUE)
    issue=api.get(path)
    require(issue.get("title")==TITLE and issue.get("body","").startswith(MARKER),"ledger ownership")
    if issue.get("state")!="open":print("PAUSED");return
    obj=validate(json.loads(issue["body"][len(MARKER):]))
    if obj["last_run"]==run:print("ALREADY_RECORDED");return
    if len(obj["batch"])==50:
        body=archive_body(obj)
        pin=body.splitlines()[0]
        # Stable content-addressed archive; a failed body update is recoverable.
        last=max(1,(int(issue.get("comments",0))+99)//100)
        recent=[]
        for page in range(max(1,last-1),last+1):
            recent.extend(api.get(path+"/comments?per_page=100&page="+str(page)))
        if not any(c.get("body")==body for c in recent):
            req=urllib.request.Request("https://api.github.com/repos/"+REPO+path+"/comments",
                data=json.dumps({"body":body}).encode(),method="POST",headers={
                "Authorization":"Bearer "+os.environ["GITHUB_TOKEN"],"Content-Type":"application/json",
                "Accept":"application/vnd.github+json","User-Agent":"vincent-continuous/2"})
            # No redirect, no token forwarding.
            with api.opener.open(req,timeout=10) as response:
                if response.status!=201:raise ValueError("archive not committed")
        obj["last_batch"]={"end":obj["total"],"pin":pin,"summary":snapshot(obj)}
        obj["batch"]=[]
    arm=choose(obj["arms"],obj["total"])
    seed=int(hashlib.sha256((run+":"+str(obj["total"]+1)).encode()).hexdigest()[:12],16)
    try:row=experiment(seed,arm)
    except Exception as exc:row={"seed":seed,"arm":arm,"status":"FAILED_"+type(exc).__name__,"eligible":False}
    record(obj,row,run)
    body=MARKER+json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    require(len(body.encode())<60000,"ledger size")
    api.patch(path,{"body":body})
    print(json.dumps({"record":obj["batch"][-1],"summary":snapshot(obj)},sort_keys=True))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as f:
            f.write("## Public synthetic research cycle\n\n"+json.dumps(snapshot(obj),indent=2)+"\n")


if __name__=="__main__":
    main()

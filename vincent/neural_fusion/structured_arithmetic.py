"""Small-number arithmetic curriculum with disjoint in-domain operands.
Fictitious instructional tasks. No external calculator at inference.
"""
import hashlib, random
from collections import defaultdict
from .vincent_native.pilot_acceptance import numeric_answer
from decimal import Decimal
FAMILIES=("add","subtract","multiply","divide","margin","pnl","funding","risk","scanner")
def item(f,a,b):
    if f=="add": return f"Calculate {a} + {b}.",a+b
    if f=="subtract": return f"Calculate {a} - {b}.",a-b
    if f=="multiply": return f"Calculate {a} × {b}.",a*b
    if f=="divide": return f"Calculate {a*b} / {b}.",a
    if f=="margin": return f"A fictional position has {a*b} USDT notional and {b}x leverage. Initial margin = notional / leverage. Find initial margin in USDT.",a
    if f=="pnl": return f"A fictional trade earns {a} USDT gross and pays {b} USDT fees. Net PnL = gross - fees. Find net PnL in USDT.",a-b
    if f=="funding": return f"A fictional position pays {a} USDT funding per interval for {b} intervals. Total funding = payment × intervals. Find total funding in USDT.",a*b
    if f=="risk": return f"A fictional portfolio with {100*b} USDT peak loses {a*b} USDT. Drawdown percent = 100 × loss / peak. Find drawdown percent.",a
    if f=="scanner": return f"A toy filter passes only when volume {a} is strictly greater than threshold {b}. Output 1 for pass or 0 for reject.",int(a>b)
    raise ValueError("Unknown family")
def make_curriculum():
    train=[]; val=[]
    for f in FAMILIES:
        pools={"train":defaultdict(list),"validation":defaultdict(list)}
        seen=set()
        for a in range(1,25):
            for b in range(1,25):
                if f in ("add","multiply") and a>b: continue
                prompt,value=item(f,a,b)
                prompt+=" Give only the final ANSWER: line."
                if prompt in seen: continue
                seen.add(prompt)
                key=hashlib.sha256(prompt.encode()).hexdigest()
                split="validation" if int(key[:8],16)%5==0 else "train"
                row={"id":"structured:"+key,"messages":[{"role":"user","content":prompt},{"role":"assistant","content":"ANSWER: "+str(value)}],"provenance":{"split":split,"source_kind":"generated_reference","family":f,"exact_answer":str(value)}}
                pools[split][str(value) if f=="scanner" else "all"].append(row)
        for split,target,count in (("train",train,192),("validation",val,8)):
            groups=pools[split]
            for k in sorted(groups):
                rng=random.Random("261216:"+f+":"+split+":"+k)
                rng.shuffle(groups[k])
                take=count//len(groups)
                if len(groups[k])<take: raise ValueError("Insufficient disjoint examples")
                target.extend(groups[k][:take])
    if len(train)!=len(FAMILIES)*192 or len(val)!=len(FAMILIES)*8 or {x["id"] for x in train}&{x["id"] for x in val}: raise ValueError("Curriculum overlap")
    return train,val
def score(rows,outputs):
    if len(rows)!=len(outputs): raise ValueError("Incomplete evaluation")
    families=defaultdict(lambda:{"correct":0,"parsed":0,"tested":0})
    for row,output in zip(rows,outputs):
        p=row["provenance"]; ans=numeric_answer(output); v=families[p["family"]]
        v["tested"]+=1;v["parsed"]+=int(ans is not None);v["correct"]+=int(ans==Decimal(p["exact_answer"]))
    return {"tested":len(rows),"parsed":sum(v["parsed"] for v in families.values()),"correct":sum(v["correct"] for v in families.values()),"per_family":dict(families),"fresh_external_acceptance":False}

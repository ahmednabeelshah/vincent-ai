"""Fail-closed learning-data and causal trading contracts. No network or private I/O."""
import hashlib
import math
import re
from collections import defaultdict

SPLITS={"train","calibration","development","sealed"}
DOMAINS={"frontier_reasoning","trading"}


def normalized(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def audit(records, near_threshold=.85, max_records=2000):
    """Bounded audit of authorized rows only; return aggregate data, never source text."""
    if not 0<near_threshold<=1 or len(records)>max_records:
        raise ValueError("audit budget/threshold")
    groups=defaultdict(set)
    text_index=defaultdict(set)
    split_counts=defaultdict(int)
    ids=set()
    shingles=[]
    for row in records:
        required=("id","domain","split","source_group","template_group","rights_receipt","prompt","answer")
        if any(not isinstance(row.get(k),str) or not row[k].strip() for k in required):
            raise ValueError("missing provenance")
        if row.get("rights_admitted") is not True:
            raise ValueError("rights not admitted")
        if row["split"] not in SPLITS or row["domain"] not in DOMAINS or row["id"] in ids:
            raise ValueError("invalid split/domain or duplicate ID")
        ids.add(row["id"])
        split_counts[row["domain"]+":"+row["split"]]+=1
        label=(row["domain"],row["split"])
        for k in ("source_group","template_group"):
            groups[(k,row[k])].add(label)
        text=normalized(row["prompt"])
        if not text or not normalized(row["answer"]):
            raise ValueError("empty normalized text")
        text_index[hashlib.sha256(text.encode()).hexdigest()].add(label)
        tokens=text.split()
        sh=set(tuple(tokens[i:i+3]) for i in range(max(0,len(tokens)-2)))
        if sh:
            shingles.append((label,sh))
    if any(len(v)>1 for v in groups.values()) or any(len(v)>1 for v in text_index.values()):
        raise ValueError("cross-split/domain group or exact prompt leakage")
    for i,(label,a) in enumerate(shingles):
        for other,b in shingles[:i]:
            if label!=other and len(a&b)/len(a|b)>=near_threshold:
                raise ValueError("cross-split/domain near-duplicate prompt")
    return {"records":len(records),"counts":dict(sorted(split_counts.items())),
            "near_threshold":near_threshold,"status":"PASS_BOUNDED_METADATA_AND_TEXT_AUDIT"}


def causal_backtest(opens,closes,signal,fee_bps,slip_bps,hold=1):
    """One position, closed-bar history only, entry and timed exit at future opens.
    No intrabar barriers, funding, leverage or live order support."""
    if len(opens)!=len(closes) or len(opens)<3 or not isinstance(hold,int) or hold<1:
        raise ValueError("invalid series/hold")
    if any(not math.isfinite(x) or x<=0 for x in [*opens,*closes]):
        raise ValueError("invalid prices")
    if any(not math.isfinite(x) or not 0<=x<10000 for x in (fee_bps,slip_bps)):
        raise ValueError("invalid costs")
    fee,slip=fee_bps/10000,slip_bps/10000
    trades=[]; t=0
    while t+1+hold<len(opens):
        side=signal(tuple(opens[:t+1]),tuple(closes[:t+1]))
        if type(side) is not int or side not in (-1,0,1):
            raise ValueError("invalid signal")
        if not side:
            t+=1; continue
        entry_idx,exit_idx=t+1,t+1+hold
        entry=opens[entry_idx]*(1+side*slip)
        exit=opens[exit_idx]*(1-side*slip)
        net=(side*(exit-entry)-fee*(entry+exit))/entry
        trades.append({"signal":t,"entry":entry_idx,"exit":exit_idx,"side":side,"net":net})
        # No overlapping position; exit bar close can generate next signal.
        t=exit_idx
    return trades


def contracts():
    base={"id":"a","domain":"frontier_reasoning","split":"train","source_group":"s1",
          "template_group":"g1","rights_receipt":"synthetic","rights_admitted":True,
          "prompt":"one two three four five six seven eight nine ten","answer":"one"}
    held={**base,"id":"b","split":"sealed","source_group":"s2","template_group":"g2",
          "prompt":"distinct mathematical composition on a different fixture"}
    assert audit([base,held])["records"]==2
    def rejects(rows):
        try: audit(rows)
        except ValueError: return
        raise AssertionError("leak admitted")
    rejects([base,{**held,"source_group":"s1"}])
    rejects([base,{**held,"prompt":base["prompt"].upper()+"!"}])
    rejects([base,{**held,"prompt":base["prompt"]+" extra"}])
    rejects([base,{**held,"rights_admitted":False}])
    rejects([base,{**held,"domain":"trading","template_group":"g1"}])
    rejects([base,{**held,"id":"a"}])
    o=[100,101,102,103,104,105]; c=[100,100,100,100,100,100]
    seen=[]
    def signal(a,b):
        assert len(a)==len(b)
        seen.append(len(a))
        return 1
    gross=causal_backtest(o,c,signal,0,0)
    net=causal_backtest(o,c,lambda a,b:1,4.5,10)
    assert len(gross)==2 and seen==[1,3]
    assert gross[0]["entry"]==1 and gross[0]["exit"]==2
    assert all(x["net"]<y["net"] for x,y in zip(net,gross))
    short=causal_backtest(o,c,lambda a,b:-1,4.5,10)
    assert all(t["net"]<0 for t in short)
    changed=causal_backtest(o[:3]+[999,998,997],c,lambda a,b:1,0,0)
    assert gross[0]==changed[0]
    assert causal_backtest(o,c,lambda a,b:0,0,0)==[]
    print("DATA_AND_CAUSAL_CONTRACTS_PASS",flush=True)


if __name__=="__main__":
    contracts()

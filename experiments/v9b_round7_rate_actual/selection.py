"""New training-only disjoint fit/calibration selection. No private exports."""
import gc,time,tempfile,shutil,hashlib
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

def select_rows(tok,train,val,protected,raw,guard,report):
    # Only selection safety and targeted revalidation; do not repeat the
    # completed 30,509-record semantic audit or real-data reconstruction.
    from experiments.v9b_round7_complete.audit import asset,rows,SYNTH
    from experiments.v9b_round7_complete.semantics import verify
    from experiments.v9b_round7_revision.source_join import key
    from experiments.v9b_round7_learning.semantic import quarantine
    from experiments.v9b_round6.data import _Protected,_masked,_normalize
    from experiments.v9b_r3.round45_data_boundary import signatures
    from experiments.v9b_round5.curriculum import make_row
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from experiments.v9b_round7_pilot.admit import require
    from experiments.v9b_round7_disposable.design import DOMAINS
    firewall=_Protected([t["prompt"] for t in protected])
    deny=set();templates=set()
    for r in val:
        q=r["messages"][0]["content"];deny.update(signatures(q)[0]);templates.add(_masked(_normalize(q)))
    sigs=[];answers=[]
    for i,r in enumerate(train):
        if i%32==0:guard()
        q,a=[x["content"] for x in r["messages"]]
        require(r["provenance"]["split"]=="train" and r["id"]==key(q),"original identity")
        k,ok=signatures(_normalize(q))
        if not ok or "<|vincent_" in q or "<|vincent_" in a:k=set()
        if k&deny or _masked(_normalize(q)) in templates or firewall.hits(_normalize(q),k):deny.update(k)
        sigs.append(k);answers.append(_normalize(a))
    keep,quarantined=quarantine(sigs,answers,deny)
    require(len(keep)+sum(quarantined.values())==len(train),"quarantine conservation")
    report["selection_quarantine"]=quarantined
    source={}
    for s in rows(asset(raw,"data/quant/corpus_v1/train.jsonl.gz",SYNTH),29990):
        k=key(s["prompt"]);require(k not in source,"source ambiguity");source[k]=s
    pools={f:[] for f in DOMAINS}
    # Preselect by complete native width, not outcome, then exact source
    # verification of the shortlisted rows only.
    for i in keep:
        guard();r=train[i]
        if r["provenance"]["source_kind"]!="synthetic_reference":continue
        s=source.get(r["id"])
        if s is None:continue
        f=s.get("family")
        if f not in pools or s.get("meta",{}).get("variant") not in ("funding.single","funding.notional_bps","margin.initial","pnl.taker_fees","pnl.maker_taker","sizing.fixed_fractional","sizing.with_fees"):continue
        q,a=[x["content"] for x in r["messages"]]
        if s["split"]!="train" or s["prompt"]!=q or s["reference"]!=a:raise ValueError("source mismatch")
        answer=s["answer"]
        if not isinstance(answer,str) or numeric_answer("ANSWER: "+answer) is None:continue
        full=deepcopy(r);full["provenance"]["family"]=f
        short=deepcopy(full);short["messages"][1]["content"]="ANSWER: "+answer
        x,y=make_row(tok,full,384),make_row(tok,short,384)
        if x is None or y is None:continue
        require(x.key==y.key and x.ids[:x.prompt]==y.ids[:y.prompt],"matched identity")
        pools[f].append((max(len(x.ids),len(y.ids)),hashlib.sha256(("r7-foundation:"+x.key).encode()).hexdigest(),x,y,s))
    report["selection_capacity"]={f:len(p) for f,p in pools.items()}
    if min(map(len,pools.values()))<3:return [],[]
    fit=[];cal=[]
    for f in DOMAINS:
        # Exclude previous experiment's shortest row; retain original stable order.
        candidates=sorted(pools[f],key=lambda p:p[:2])
        for out,(_,_,x,y,s) in zip((fit,cal),candidates[1:3],strict=True):
            status,d=verify(s)
            require(status=="verified" and d is not None and d["compact"] is not None and d["answer"]==s["answer"],"targeted independent oracle")
            out.append((x,y,dict(family=f,prompt=s["prompt"],expected=s["answer"])))
    require(len({x.key for x,y,t in fit+cal})==8,"disjoint fit/calibration")
    require(len({x.ids[:x.prompt] for x,y,t in fit+cal})==8,"disjoint prompt identity")
    report["selected_verified"]=8
    report["fit_width"]=max(len(x.ids) for x,y,t in fit)
    report["calibration_width"]=max(len(x.ids) for x,y,t in cal)
    return fit,cal

"""Private-only train fit/calibration selection; original firewall unchanged.
Foils are other independently verified fit-only answers of the identical variant.
No validation, held-out or calibration answers can become training labels."""
import hashlib
from copy import deepcopy
from decimal import Decimal
from .binding import divergence
from experiments.v9b_round5.curriculum import make_row
def pair_foils(tok,a,b,width=384):
    # Each item is (full row, direct row, raw source) after oracle verification.
    _,x,s=a;_,y,t=b
    if s["split"]!="train" or t["split"]!="train" or s["id"]==t["id"] or x.key==y.key or s["family"]!=t["family"] or s["meta"]["variant"]!=t["meta"]["variant"]:raise ValueError("fit pair provenance")
    if Decimal(s["answer"])==Decimal(t["answer"]):raise ValueError("equal answers")
    from experiments.v9b_round7_origin.legacy import core
    if core.check(core.Item.from_dict(s),"ANSWER: "+t["answer"]).correct or core.check(core.Item.from_dict(t),"ANSWER: "+s["answer"]).correct:raise ValueError("foil is accepted within oracle tolerance")
    def foil(q,other):
        r=dict(id=q["record_id"],messages=[dict(role="user",content=q["prompt"]),dict(role="assistant",content="ANSWER: "+other["answer"])],provenance=dict(split="train",source_kind="synthetic_reference",family=q["family"]))
        return make_row(tok,r,width)
    xf=foil(s,t);yf=foil(t,s)
    if xf is None or yf is None:raise ValueError("foil width")
    divergence(tok,x,xf);divergence(tok,y,yf)
    return (x,xf),(y,yf)
def select_binding(tok,train,val,protected,raw,guard,report):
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
    fit=[];cal=[];stats={}
    for family in DOMAINS:
        candidates=sorted(pools[family],key=lambda p:p[:2])[3:67]
        verified=[]
        for _,_,full,direct,s in candidates:
            guard();status,d=verify(s)
            if status!="verified" or d is None or d["compact"] is None or d["answer"]!=s["answer"]:continue
            row=dict(s,record_id=key(s["prompt"]))
            verified.append((full,direct,row))
        chosen=set();pairs=[]
        for i,a in enumerate(verified):
            if i in chosen:continue
            for j in range(i+1,len(verified)):
                if j in chosen:continue
                try:pair=pair_foils(tok,a,verified[j])
                except (ValueError,ArithmeticError):continue
                chosen.update((i,j));pairs.extend(pair);break
            if len(pairs)==4:break
        remain=[p for i,p in enumerate(verified) if i not in chosen]
        stats[family]=dict(verified=len(verified),fit=len(pairs),calibration=min(2,len(remain)))
        if len(pairs)!=4 or len(remain)<2:
            report["binding_capacity"]=stats;return [],[]
        fit.extend(pairs)
        for full,direct,s in remain[:2]:
            cal.append((direct,dict(family=family,prompt=s["prompt"],expected=s["answer"])))
    report["binding_capacity"]=stats
    allrows=[x for x,_ in fit]+[x for x,_ in cal]
    require(len({x.key for x in allrows})==len(allrows)==24,"fit/cal identity")
    require(len({x.ids[:x.prompt] for x in allrows})==24,"fit/cal prompt separation")
    report["binding_fit"]=len(fit);report["binding_cal"]=len(cal)
    return fit,cal

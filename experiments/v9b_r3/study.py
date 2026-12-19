"""Paired development study. Never consumes V9B answers or a blind panel."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from bootstrap_r3 import HERE
from gates import require, digest
from evaluation import block_overlap
from ledger_data import lessons, primary, retention
from ledger_replication import second
from ledger import bank, fit, SEEDS, ARMS, UPDATES

GROUPS=("action","modifier","bias","syntax")
COMPARE=("parent","supervised","scratch","kd_only","kd_replay","shuffle","factor_gold","factor_shuffle")
CANDIDATES=("gated","factor","route")

def inputs():
    rows=lessons()
    panels={}
    for gen in (primary,second,retention):
        cases=list(gen())
        q,y=zip(*(item for _,_,dual in cases for item in dual))
        require([g for _,g,_ in cases]==[j//12 for j in range(192)],"cluster order")
        panels[cases[0][0]]=list(q),np.array(y)
    allq=[q for q,*_ in rows]+sum([q for q,_ in panels.values()],[])
    require(len(set(allq))==len(allq),"repeated text")
    for a,b in combinations([q for q,_ in panels.values()],2): block_overlap(a,b)
    return rows,panels,allq

def pair(x):
    return x.reshape(-1,2).all(axis=1)

def stats(before,after):
    return dict(pairs=int(pair(after).sum()),items=int(after.sum()),won=int((after&~before).sum()),
                lost=int((before&~after).sum()),pair_digest=digest(pair(after).tolist()))

def run():
    rows,panels,allq=inputs()
    observations={d:{} for d in panels}
    seeds=[]
    for seed in SEEDS:
        parent,params,vocab=fit(rows,seed)
        results={}; picks=None
        for d,(prompts,truth) in panels.items():
            execute=bank(prompts,vocab)
            raw=execute(parent,parent,"parent")
            base=raw==truth
            correct={"parent":base}
            for arm,w in params.items():
                correct[arm]=execute(w,parent,arm)==truth
                require(np.array_equal(raw,execute(w,parent,arm,off=True)),"disabled parity")
            w=params["factor"]
            for key in GROUPS:
                correct["without_"+key]=execute(w,parent,"factor",(key,))==truth
            if d=="A":
                # Select on A only. Retain groups with a gain and no pair regressions.
                full=pair(correct["factor"])
                picks=[]
                for key in GROUPS:
                    ablated=pair(correct["without_"+key])
                    if (full&~ablated).any() and not (ablated&~full).any(): picks.append(key)
                other=list(np.random.default_rng(seed).permutation(GROUPS)[:len(picks)])
            for k,select in (("route",picks),("random_route",other)):
                drop=[g for g in GROUPS if g not in select]
                correct[k]=execute(w,parent,"factor",drop)==truth
            results[d]={k:stats(base,v) for k,v in correct.items()}
            for k,v in correct.items():
                observations[d].setdefault(k,[]).append(pair(v).astype(float))
        seeds.append(dict(seed=seed,panels=results,route=picks,random=list(map(str,other)),
                          frozen=digest(parent.round(8).tolist()),
                          weights={k:digest(w.round(8).tolist()) for k,w in params.items()}))
    rng=np.random.default_rng(271828)
    draws=rng.integers(0,16,(10000,16))
    comparisons={}; decisions={}
    for arm in CANDIDATES:
        scores={}
        for d in ("A","B"):
            obs=observations[d]
            controls=COMPARE+(("factor","random_route") if arm=="route" else ())
            for k in controls:
                delta=(np.array(obs[arm])-obs[k]).reshape(len(SEEDS),16,12).mean(axis=(0,2))
                dist=delta[draws].mean(axis=1)
                lower=np.quantile(dist,.05/(2*sum(len(COMPARE)+2*(a=="route") for a in CANDIDATES)),method="lower")
                scores[d+"-"+k]=dict(gain=round(float(delta.mean()),6),lower=round(float(lower),6),
                     passes=bool(lower>0 and (k!="parent" or delta.mean()>=.05)))
        comparisons[arm]=scores
        retention_ok=all(s["panels"]["old"][arm]["lost"]==0 for s in seeds)
        decisions[arm]=dict(retention=retention_ok,matched=all(x["passes"] for x in scores.values()),
                            advance=retention_ok and all(x["passes"] for x in scores.values()))
    return dict(synthetic_assisted=True,native_evaluated=False,promotion=False,train=len(rows),
                prompts=digest(allq),pairs_per_panel=192,seeds=seeds,comparisons=comparisons,
                decisions=decisions,fit=dict(parameters=parent.size,updates=UPDATES,examples_per_update=64,
                readout_macs_per_arm=UPDATES*64*parent.size*2,feature_groups=vocab))

if __name__=="__main__":
    from audit_r3 import source_audit
    audit=source_audit(inputs()[2])
    evidence=run()
    require(audit["new_prompt_digest"]==evidence["prompts"],"audit drift")
    for name,x in (("audit",audit),("study",evidence)):
        (HERE/"results"/(name+".json")).write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(evidence["decisions"])
    for k in evidence["seeds"][0]["panels"]["A"]:
        print(k,*(str([s["panels"][d][k]["pairs"] for s in evidence["seeds"]]) for d in ("A","B","old")),
              "old losses",[s["panels"]["old"][k]["lost"] for s in evidence["seeds"]])

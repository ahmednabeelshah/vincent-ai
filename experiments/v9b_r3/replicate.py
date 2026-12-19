"""Structural follow-up. Freeze the inductive bias before both tests."""
import json
import numpy as np
from study import inputs, pair, stats, HERE, require, digest, block_overlap, SEEDS
from ledger import features, logits, softmax, UPDATES, fit, bank
from sidecar import Table, IsolatedReadout
from followup_data import counterfactual
from audit_r3 import source_audit

def masked(rows,seed,vocab,mode):
    text,a,b,old=zip(*rows)
    rng=np.random.default_rng(seed)
    order=[rng.choice(len(rows),64,replace=False) for _ in range(UPDATES)]
    x=features(text,vocab)
    y=np.array([a,b]).T
    if mode=="row_shuffle": x=x[rng.permutation(len(rows))]
    if mode=="role_shuffle": y[:,1]=y[rng.permutation(len(rows)),1]
    if mode=="masked_kd": target=softmax(-2.*(y[:,:,None]-np.arange(-1,2))**2)
    else: target=np.eye(3)[y+1]
    mask=np.repeat(np.array([[k=="action",k=="modifier"] for w,k in vocab]),3,axis=1)
    w=np.zeros(mask.shape)
    for idx in order:
        err=softmax(logits(x[idx],w))-target[idx]
        w-=.7*(x[idx].T@err.reshape(-1,6)/len(idx))*mask
    return w

def replication():
    rows,panels,allq=inputs()
    tests={}
    for name in ("C","D"):
        q,y=zip(*(item for dual in counterfactual(name) for item in dual))
        require(len(set(q))==384,"duplicates")
        block_overlap(q,allq)
        allq.extend(q)
        tests[name]=(q,np.array(y))
    tests["old"]=panels["old"]
    checked=source_audit(allq)
    results=[]; scores={name:{} for name in tests}
    table=Table(rows)
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    wrapper=IsolatedReadout(None,numeric_answer,table)
    invalid=["Signed ledger v1 opening 30\n"+s+"\nClosing balance?" for s in
             ("unknown void 10","debit debit 2","credit pending 4","fee void -9","fee void 1.5",
              "bonus canceled 4 later","credit credit posted 1","fee posted 7 and 3")]
    require(all(wrapper.apply(q,"?",True,True)==("?","identity") for q in invalid),"unknown syntax")
    for seed in SEEDS:
        p,params,v=fit(rows,seed)
        models={mode:masked(rows,seed,v,mode) for mode in ("masked","masked_kd","row_shuffle","role_shuffle")}
        result={}
        for name,(q,y) in tests.items():
            execute=bank(q,v)
            raw=execute(p,p,"parent")
            pred=dict(parent=raw,supervised=execute(params["supervised"],p,"supervised"),
                      unmasked=execute(params["factor_gold"],p,"factor_gold"),
                      no_bias=execute(params["factor_gold"],p,"factor_gold",("bias",)),
                      lookup=np.array([table.score(t) for t in q]),
                      direct_lookup=np.array([table.score(t,True) for t in q],dtype=object))
            for key,w in models.items(): pred[key]=execute(w,p,"factor")
            result[name]={arm:stats(raw==y,z==y) for arm,z in pred.items()}
            for k,z in pred.items():
                scores[name].setdefault(k,[]).append(pair(z==y).astype(float))
        results.append(dict(seed=seed,panels=result))
    draws=np.random.default_rng(271828).integers(0,16,(10000,16))
    comparisons={}
    for name in ("C","D"):
        panel=scores[name]
        for k,obs in panel.items():
            if k=="masked": continue
            d=(np.array(panel["masked"])-obs).reshape(3,16,12).mean(axis=(0,2))
            low=float(np.quantile(d[draws].mean(axis=1),.05/(2*(len(panel)-1)),method="lower"))
            comparisons[name+"-"+k]=dict(gain=round(float(d.mean()),6),lower=round(low,6),
                    passes=bool(low>0 and (k!="parent" or d.mean()>=.05)))
    return dict(seeds=results,comparisons=comparisons,promotion=False,native_evaluated=False,
                retention=all(x["panels"]["old"]["masked"]["lost"]==0 for x in results),
                matched=all(v["passes"] for v in comparisons.values()),
                abstentions=len(invalid),learned_table_entries=len(table.actions)+len(table.modifiers),
                taps_per_event=2,new_audit_count=len(allq),new_prompt_digest=checked["new_prompt_digest"])

if __name__=="__main__":
    r=replication()
    (HERE/"results/replicate.json").write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    for k in r["seeds"][0]["panels"]["C"]:
        print(k,[[s["panels"][n][k]["pairs"] for s in r["seeds"]] for n in ("C","D","old")])
    print(r["matched"],r["retention"])

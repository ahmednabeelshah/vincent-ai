"""Continuation of exact public specialist artifacts; no prior training repeated."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.specialist_curriculum import (
    ARMS, SEEDS, TASKS, Expert, admit, encode_input, supervision, inputs, targets,
    panel as old_panel, predictions, filehash, guard, write_json,
)
from vincent.factory.contracts import require, stable_digest, model_state_digest, process_memory_stats
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference

PRIOR_SHA = "c1114baeff999206f75fda84099f6c785a8bb5bd"
PRIOR_RUN = 50314018130
LEDGER = Path("docs/research_intelligence/receipts/50314018130-specialist-curriculum.json")
ROOT = Path("continued-public")
WEAK = ("multiply_digit", "divide_digit")
MODES = ("short", "long", "balanced", "feedback")
STEPS = 768
WIDTHS = (3,4,5,6,7)
FAMILIES = (("addition","subtraction"),("subtraction","multiply_digit"),
            ("multiply_digit","addition"),("divide_digit","addition"),
            ("addition","divide_digit"),("multiply_digit","divide_digit"))


def old_ids(task,w):
    if w > 6:
        return set()
    phases = ["fresh"]
    if w <= 5:
        phases += ["fit","select"]
    if w <= 4:
        phases += ["train"]
    return {row for p in phases for row in old_panel(task,w,p)}


def new_panel(task,w,phase):
    require(task in WEAK and w in WIDTHS and phase in ("train","dev","fresh"),"panel")
    if phase == "train":
        require(w <= 5,"training width")
    if phase == "dev":
        require(w <= 6,"dev width")
    seen = old_ids(task,w)
    rng = random.Random(1178211 + 137*WEAK.index(task) + w)
    lo,hi=10**(w-1),10**w
    for name,n in (("train",2048),("dev",128),("fresh",256)):
        if name=="train" and w>5 or name=="dev" and w>6:
            continue
        rows=[]
        # Fixed semantic identities, excludes all parent campaign partitions.
        for _ in range(60*n):
            row=(rng.randrange(lo,hi),rng.randrange(1,10))
            if row not in seen:
                seen.add(row)
                rows.append(row)
                if len(rows)==n:
                    break
        require(len(rows)==n,"panel exhausted")
        if phase==name:
            return rows
    raise ValueError("phase")


def base_models(task):
    ledger=json.loads(LEDGER.read_text())
    require(ledger["source"]==PRIOR_SHA and ledger["run"]==PRIOR_RUN,"prior source")
    receipt=ledger["training"][task]
    path=Path("prior")/task
    observed=json.loads((path/"training.json").read_text())
    require(observed==receipt,"prior training receipt")
    require(filehash(path/"weights.pt")==receipt["weights_sha256"],"prior file digest")
    data=torch.load(path/"weights.pt",map_location="cpu",weights_only=True)
    require(set(data)=={f"{s}-{a}" for s in SEEDS for a in ARMS},"prior states")
    chosen={}
    for decision in ledger["terminal"]["results"][task]["decisions"]:
        seed,arm=decision["seed"],decision["best"]
        p=Expert(seed)
        p.load_state_dict(data[f"{seed}-{arm}"],strict=True)
        record=next(r for r in receipt["records"] if r["seed"]==seed and r["arm"]==arm)
        require(model_state_digest(p)==record["digest"],"parent digest")
        chosen[seed]=p.eval().requires_grad_(False)
    require(set(chosen)==set(SEEDS),"all parents")
    return chosen


class Continuation(Expert):
    """Zero-initialized learned feedback of predicted state, never teacher state."""
    def __init__(self,seed,parent,feedback=False):
        super().__init__(seed)
        self.load_state_dict(parent.state_dict(),strict=True)
        self.feedback=feedback
        self.state_link=nn.Linear(10,32,bias=False)
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,x,return_state=False):
        require(x.ndim==3 and x.size(1)<=8 and x.size(2)==2,"feedback width")
        h=self.input_proj(self.embed(x).flatten(-2))
        carry=self.initial.expand(h.shape[0],-1)
        timeline=[]
        link=torch.zeros_like(carry)
        for column in h.unbind(1):
            carry=self.cell(column+(self.gate.tanh()*link if self.feedback else 0.),carry)
            timeline.append(carry)
            if self.feedback:
                local=carry+self.ff(self.norm(carry))
                link=self.state_link(self.aux(local).softmax(-1))
        h=torch.stack(timeline,1)
        h=h+self.ff(self.norm(h))
        out=self.head(h)
        return (out,self.aux(h)) if return_state else out


def transition_weights(task,rows,w):
    """Offline coverage sampling. The model never receives these states."""
    keys=[]
    counts={}
    for p in rows:
        x=encode_input(task,p,w)
        _,s=supervision(task,p,w)
        prev=0
        k=[]
        for (a,b),state in zip(x,s):
            ident=(a,b,prev)
            k.append(ident)
            counts[ident]=counts.get(ident,0)+1
            prev=state
        keys.append(k)
    weights=torch.tensor([sum(counts[k]**(-.5) for k in row)/len(row) for row in keys])
    require(bool((weights>0).all()),"weights positive")
    return weights, len(counts)


def data(task,w,phase):
    rows=new_panel(task,w,phase)
    return inputs(task,rows,w),*targets(task,rows,w)


def train(task):
    admit()
    start=time.monotonic()
    parent=base_models(task)
    parent_digests={str(s):model_state_digest(m) for s,m in parent.items()}
    pools={w:data(task,w,"train") for w in (3,4,5)}
    sampling={w:transition_weights(task,new_panel(task,w,"train"),w) for w in (3,4,5)}
    models={}
    records=[]
    for seed in SEEDS:
        for mode in MODES:
            m=Continuation(seed,parent[seed],mode=="feedback")
            m.train().requires_grad_(True)
            probe=pools[3][0][:8]
            with torch.no_grad():
                torch.testing.assert_close(m(probe),parent[seed](probe),rtol=0,atol=0)
            opt=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False)
            rng=torch.Generator().manual_seed(seed+129)
            pos=0
            for step in range(STEPS):
                w=(3,4)[step%2] if mode=="short" else (3,4,5)[step%3]
                x,y,s=pools[w]
                n=60//(w+1)
                idx=(torch.multinomial(sampling[w][0],n,replacement=True,generator=rng)
                     if mode in ("balanced","feedback") else torch.randint(len(x),(n,),generator=rng))
                opt.zero_grad(set_to_none=True)
                pred,aux=m(x[idx],True)
                loss=F.cross_entropy(pred.flatten(0,1),y[idx].flatten())+.5*F.cross_entropy(aux.flatten(0,1),s[idx].flatten())
                require(bool(torch.isfinite(loss)),"loss")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                pos+=y[idx].numel()
                if step%32==0:
                    guard(start)
            require(pos==STEPS*60,"matched positions")
            m.eval().requires_grad_(False)
            models[f"{seed}-{mode}"]=m.state_dict()
            records.append(dict(seed=seed,mode=mode,model_digest=model_state_digest(m),
                                 gate=float(m.gate),positions=pos,updates=STEPS,
                                 parameters=sum(p.numel() for p in m.parameters())))
    require(parent_digests=={str(s):model_state_digest(m) for s,m in parent.items()},"parent drift")
    path=ROOT/task
    path.mkdir(parents=True,exist_ok=False)
    torch.save(models,path/"weights.pt")
    receipt=dict(task=task,source=os.environ["GITHUB_SHA"],prior_source=PRIOR_SHA,parent_digests=parent_digests,
                 records=records,weights_sha256=filehash(path/"weights.pt"),
                 train_ids={str(w):stable_digest(new_panel(task,w,"train")) for w in (3,4,5)},
                 transition_coverage={str(w):sampling[w][1] for w in (3,4,5)},
                 updates=len(records)*STEPS,positions=len(records)*STEPS*60,
                 wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(path/"training.json",receipt)
    print("CONTINUATION_TRAIN",json.dumps(receipt,sort_keys=True),flush=True)


def retrieve(task,parent):
    path=ROOT/task
    r=json.loads((path/"training.json").read_text())
    require(r["task"]==task and r["source"]==os.environ["GITHUB_SHA"] and r["prior_source"]==PRIOR_SHA,"continuation identity")
    require(r["parent_digests"]=={str(s):model_state_digest(m) for s,m in parent.items()},"parent pin")
    require(r["weights_sha256"]==filehash(path/"weights.pt"),"continuation bytes")
    require(r["train_ids"]=={str(w):stable_digest(new_panel(task,w,"train")) for w in (3,4,5)},"train pin")
    require(r["updates"]==len(SEEDS)*len(MODES)*STEPS and r["positions"]==r["updates"]*60,"matched budgets")
    raw=torch.load(path/"weights.pt",weights_only=True,map_location="cpu")
    require(set(raw)=={f"{s}-{m}" for s in SEEDS for m in MODES},"all continuation states")
    out={}
    for record in r["records"]:
        seed,mode=record["seed"],record["mode"]
        m=Continuation(seed,parent[seed],mode=="feedback")
        m.load_state_dict(raw[f"{seed}-{mode}"],strict=True)
        require(model_state_digest(m)==record["model_digest"],"continuation digest")
        out[seed,mode]=m.eval().requires_grad_(False)
    require(len(out)==len(SEEDS)*len(MODES),"complete restore")
    return out,r


def exact(model,x,y):
    return predictions(model,x).eq(y).all(-1)


def apply_op(task,a,b):
    """Offline labels only; not called by neural prediction pipeline."""
    if task=="addition": return a+b
    if task=="subtraction": return a-b
    if task=="multiply_digit": return a*b
    if task=="divide_digit": return a//b
    raise ValueError(task)


def canonical(task,a,b):
    return tuple(sorted((a,b))) if task=="addition" else (a,b)


def program_panel(family,w,n=128):
    """Fresh expressions, exclude parent and new single-skill train/dev/fresh identities."""
    rng=random.Random(1190021+FAMILIES.index(family)*53+w)
    lo,hi=10**(w-1),10**w
    f,g=family
    forbidden={}
    for op in family:
        o=old_ids(op,w)
        if op in WEAK:
            for phase in ("train","dev","fresh"):
                if phase=="train" and w>5 or phase=="dev" and w>6:
                    continue
                o.update(new_panel(op,w,phase))
        forbidden[op]=o
    rows=[]
    seen=set()
    for _ in range(n*500):
        a=rng.randrange(lo,hi)
        b=rng.randrange(lo,hi) if f in TASKS[:2] else rng.randrange(1,10)
        c=rng.randrange(lo,hi) if g in TASKS[:2] else rng.randrange(1,10)
        if f=="addition": a,b=sorted((a,b))
        if f=="subtraction": a,b=max(a,b),min(a,b)
        mid=apply_op(f,a,b)
        row=(a,b,c)
        # Structural equal-width domain, balanced only by seeded sampling;
        # no model outputs or success rates used in selecting expressions.
        if not lo<=mid<hi or g=="subtraction" and mid<c or row in seen:
            continue
        if canonical(f,a,b) in forbidden[f] or canonical(g,mid,c) in forbidden[g]:
            continue
        seen.add(row)
        rows.append(row)
        if len(rows)==n:
            return rows
    raise ValueError("program panel exhausted")


def decode(task,digits):
    """Serialization only: no arithmetic operation or correction."""
    d=digits if task=="divide_digit" else digits[::-1]
    return int("".join(map(str,d)))


def chain(first,second,family,w,rows,oracle_diagnostic=False):
    f,g=family
    first_in=inputs(f,[canonical(f,a,b) for a,b,c in rows],w)
    if oracle_diagnostic:
        mid=[apply_op(f,a,b) for a,b,c in rows]
    else:
        mid=[decode(f,d) for d in predictions(first,first_in).tolist()]
    lo,hi=10**(w-1),10**w
    ids=[i for i,(_,_,c) in enumerate(rows) if lo<=mid[i]<hi and (g!="subtraction" or mid[i]>=c)]
    result=[False]*len(rows)
    if ids:
        second_in=inputs(g,[canonical(g,mid[i],rows[i][2]) for i in ids],w)
        values=[decode(g,d) for d in predictions(second,second_in).tolist()]
        # Labels only after neural predictions; invalid predictions are failures.
        for i,v in zip(ids,values):
            a,b,c=rows[i]
            result[i]=v==apply_op(g,apply_op(f,a,b),c)
    return result


def evaluate():
    admit()
    start=time.monotonic()
    bases={t:base_models(t) for t in TASKS}
    original={t:{str(s):model_state_digest(m) for s,m in group.items()} for t,group in bases.items()}
    chosen={}
    summaries={}
    receipts={}
    paired=[]
    outcomes={}
    # Choose all recipes from new dev only, including option to retain frozen original.
    for task in WEAK:
        restored,receipt=retrieve(task,bases[task])
        receipts[task]=receipt
        options={s:{"frozen":bases[task][s],**{m:restored[s,m] for m in MODES}} for s in SEEDS}
        dev={w:data(task,w,"dev") for w in (3,4,5,6)}
        recipes={}
        for seed in SEEDS:
            scores={name:sum(float(exact(m,dev[w][0],dev[w][1]).float().mean()) for w in dev)/len(dev)
                    for name,m in options[seed].items()}
            best=max(scores,key=scores.get)
            # Retain frozen if margin is under 2pp, avoiding gratuitous modification.
            best=best if scores[best]>=scores["frozen"]+.02 else "frozen"
            recipes[str(seed)]={"choice":best,"dev_scores":scores}
            chosen[task,seed]=options[seed][best]
        print("CONTINUATION_FROZEN_RECIPE",task,json.dumps(recipes,sort_keys=True),flush=True)
        names=("frozen",*MODES,"selected")
        bits={n:{w:[] for w in WIDTHS} for n in names}
        for w in WIDTHS:
            x,y,_=data(task,w,"fresh")
            for seed in SEEDS:
                for name in names:
                    model=chosen[task,seed] if name=="selected" else options[seed][name]
                    bits[name][w].append(exact(model,x,y).tolist())
        for control,candidate in (("frozen","selected"),("short","long"),("long","balanced"),("balanced","feedback")):
            ca=[bits[control][6][i]+bits[control][7][i] for i in range(len(SEEDS))]
            cb=[bits[candidate][6][i]+bits[candidate][7][i] for i in range(len(SEEDS))]
            paired.append(dict(task=task,control=control,candidate=candidate,
                            **paired_question_cluster_inference(ca,cb,resamples=2048).to_dict()))
        summaries[task]=dict(recipes=recipes,recipe_digest=stable_digest(recipes),
                  mean={str(w):{n:sum(sum(z) for z in bits[n][w])/(len(SEEDS)*256) for n in names} for w in WIDTHS},
                  per_seed={str(w):{n:[sum(z)/256 for z in bits[n][w]] for n in names} for w in WIDTHS},
                  fresh_ids={str(w):stable_digest(new_panel(task,w,"fresh")) for w in WIDTHS})
        outcomes[task]=bits
        guard(start,360)
    program={}
    for family in FAMILIES:
        key="_then_".join(family)
        f,g=family
        program[key]={}
        for w in (5,6,7):
            rows=program_panel(family,w)
            old,new,ceiling=[],[],[]
            for seed in SEEDS:
                a,b=bases[f][seed],bases[g][seed]
                x,y=chosen.get((f,seed),a),chosen.get((g,seed),b)
                old.append(chain(a,b,family,w,rows))
                new.append(chain(x,y,family,w,rows))
                ceiling.append(chain(x,y,family,w,rows,oracle_diagnostic=True))
            program[key][str(w)]=dict(old=sum(map(sum,old))/(len(SEEDS)*len(rows)),
                    selected=sum(map(sum,new))/(len(SEEDS)*len(rows)),
                    oracle_intermediate_diagnostic=sum(map(sum,ceiling))/(len(SEEDS)*len(rows)),
                    question_digest=stable_digest(rows))
            outcomes[f"{key}-{w}"]={"old":old,"selected":new,"oracle_diagnostic":ceiling}
        ca=[outcomes[f"{key}-6"]["old"][i]+outcomes[f"{key}-7"]["old"][i] for i in range(len(SEEDS))]
        cb=[outcomes[f"{key}-6"]["selected"][i]+outcomes[f"{key}-7"]["selected"][i] for i in range(len(SEEDS))]
        paired.append(dict(task=key,control="frozen_program",candidate="selected_program",
                           **paired_question_cluster_inference(ca,cb,resamples=2048).to_dict()))
        guard(start,360)
    for r,p in zip(paired,holm_bonferroni([r["two_sided_signflip_p"] for r in paired])):
        r["holm_p"]=p
        r["exploratory_superiority"]=p<.05 and r["mean_delta"]>=.02 and r["ci95_low"]>0
    require(original=={t:{str(s):model_state_digest(m) for s,m in group.items()} for t,group in bases.items()},"frozen base integrity")
    selected={f"{t}-{s}":m.state_dict() for (t,s),m in chosen.items()}
    torch.save(selected,ROOT/"selected-weights.pt")
    result=dict(source=os.environ["GITHUB_SHA"],prior_source=PRIOR_SHA,prior_run=PRIOR_RUN,
          continued_updates=sum(r["updates"] for r in receipts.values()),
          continued_positions=sum(r["positions"] for r in receipts.values()),
          prior_updates_repeated=0,base_model_digests=original,selected_weights_sha256=filehash(ROOT/"selected-weights.pt"),
          strengths_frozen=True,weak_tasks=summaries,programs=program,comparisons=paired,
          fresh_primitive_questions=2*len(WIDTHS)*256,fresh_program_questions=len(FAMILIES)*3*128,
          actual_617m_training=False,private_acceptance=False,auto_promoted=False,
          wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"final-receipt.json",result)
    write_json(ROOT/"paired-outcomes.json",outcomes)
    print("CONTINUATION_RESULT",json.dumps(result,sort_keys=True),flush=True)

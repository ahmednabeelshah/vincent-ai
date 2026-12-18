"""Learn program routing and operand roles from synthetic text, preserve specialists."""
from __future__ import annotations
import itertools
import json
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.specialist_curriculum import Expert, SEEDS, admit, inputs, predictions, filehash, guard, write_json
from experiments.continued_specialists import (
    Continuation, base_models, apply_op, canonical, decode, FAMILIES, program_panel,
)
from vincent.factory.contracts import require, model_state_digest, stable_digest, process_memory_stats
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference

OPS=("addition","subtraction","multiply_digit","divide_digit")
ALIASES=(("add","plus"),("subtract","minus"),("multiply","times"),("divide","over"))
PAIRS=tuple(itertools.product(OPS,repeat=2))
HELDOUT=(("subtraction","multiply_digit"),("divide_digit","addition"),
         ("addition","divide_digit"),("multiply_digit","subtraction"))
TRAIN_PAIRS=tuple(p for p in PAIRS if p not in HELDOUT)
TEMPLATES=(
 "begin with A P B then Q C reference D",
 "reference D take A P B then Q C",
 "finish with Q C before that take A P B reference D",
 "reference D first P B using A then Q C",
 "take A P B reference D then Q C",
 "then Q C first take A P B reference D",
 "reference D begin with A first P B then Q C",
 "finish with Q C reference D before that P B using A",
 "first P B using A reference D then Q C",
 "reference D finish with Q C before that begin with A P B",
)
PARTITIONS={"train":tuple(range(6)),"dev":(6,7),"fresh":(8,9)}
PAD,NUM,UNK=0,1,2
VOCAB={v:i+3 for i,v in enumerate(sorted(
    {v for t in TEMPLATES[:6] for v in t.split() if v not in "ABCDPQ"}|
    {v for choices in ALIASES for v in choices}))}
LENGTH=24
D=48
STEPS=512
MODES=("reset","recurrent")
ROOT=Path("public-planner")
CONT_SHA="bd1fea84a12feadcfe8fceede974c154b16cf781"
CONT_RUN=50316302415
CONT_LEDGER=Path("docs/research_intelligence/receipts/50316302415-protected-continuation.json")


def tokenize(text):
    # Generic lexical tokenization, not a program parser. All numbers share a token.
    words=text.lower().split()
    require(1<=len(words)<=LENGTH,"text bound")
    ids=[NUM if w.isascii() and w.isdigit() else VOCAB.get(w,UNK) for w in words]
    require(sum(v==NUM for v in ids)==4,"exact four numeric tokens")
    return ids+[PAD]*(LENGTH-len(ids)),words


def render(pair,values,template,aliases):
    a,b,c,d=values
    symbols=dict(A=str(a),B=str(b),C=str(c),D=str(d),
                 P=ALIASES[OPS.index(pair[0])][aliases[0]],
                 Q=ALIASES[OPS.index(pair[1])][aliases[1]])
    slots=TEMPLATES[template].split()
    text=" ".join(symbols.get(w,w) for w in slots)
    pointers=[slots.index(k) for k in ("A","B","C")]
    ids,_=tokenize(text)
    require(UNK not in ids,"unseen lexeme in restricted protocol")
    return dict(text=text,ids=ids,ops=[OPS.index(t) for t in pair],pointers=pointers,
                values=list(values),pair=list(pair),template=template)


def make_values(pair,w,rng,forbidden):
    lo,hi=10**(w-1),10**w
    f,g=pair
    for _ in range(3000):
        a=rng.randrange(lo,hi)
        b=rng.randrange(lo,hi) if f in OPS[:2] else rng.randrange(1,10)
        c=rng.randrange(lo,hi) if g in OPS[:2] else rng.randrange(1,10)
        d=rng.randrange(lo,hi)
        if f=="addition": a,b=sorted((a,b))
        if f=="subtraction": a,b=max(a,b),min(a,b)
        mid=apply_op(f,a,b)
        if not lo<=mid<hi or (g=="subtraction" and mid<c) or len({a,b,c,d})!=4:
            continue
        if (a,b,c) in forbidden:
            continue
        forbidden.add((a,b,c))
        return a,b,c,d
    raise ValueError("valid expression sampling exhausted")


def dataset(phase,w,pairs):
    require(phase in PARTITIONS,"partition")
    require(phase!="train" or (w in (3,4) and tuple(pairs)==TRAIN_PAIRS),"train firewall")
    require(phase!="dev" or (w==5 and tuple(pairs)==TRAIN_PAIRS),"dev firewall")
    require(phase!="fresh" or (w in (5,6,7) and tuple(pairs)==PAIRS),"fresh firewall")
    rng=random.Random(790121+{"train":10,"dev":20,"fresh":30}[phase]+w)
    rows=[]
    for pair in pairs:
        blocked=set(program_panel(pair,w)) if phase=="fresh" and pair in FAMILIES else set()
        # Exclude dev semantic expressions if width overlaps.
        if phase=="fresh" and w==5 and pair in TRAIN_PAIRS:
            drng=random.Random(790121+20+w)
            # Same deterministic generation order as dev, preserve identities.
            for p in TRAIN_PAIRS:
                dev_block=set()
                for t in PARTITIONS["dev"]:
                    for _ in range(16):
                        vals=make_values(p,w,drng,dev_block)
                        drng.randrange(2);drng.randrange(2)
                if p==pair: blocked.update(dev_block)
        for template in PARTITIONS[phase]:
            count=32 if phase in ("train","fresh") else 16
            for _ in range(count):
                vals=make_values(pair,w,rng,blocked)
                row=render(pair,vals,template,(rng.randrange(2),rng.randrange(2)))
                row["width"]=w
                rows.append(row)
    require(len({r["text"] for r in rows})==len(rows),"unique text")
    return rows


def tensors(rows):
    return tuple(torch.tensor([r[key] for r in rows]) for key in ("ids","ops","pointers"))


class Planner(nn.Module):
    """Learn both operation order and three operand pointers from text."""
    def __init__(self,seed,mode):
        super().__init__()
        require(mode in MODES,"mode")
        torch.manual_seed(seed)
        self.mode=mode
        self.word=nn.Embedding(len(VOCAB)+3,D,padding_idx=PAD)
        self.pos=nn.Embedding(LENGTH,D)
        self.body=nn.GRU(D,D//2,batch_first=True,bidirectional=True)
        self.read=nn.Sequential(nn.Linear(D,D),nn.SiLU())
        self.ops=nn.Linear(D,2*len(OPS))
        self.query=nn.Linear(D,3*D)
        self.key=nn.Linear(D,D,bias=False)

    def forward(self,x):
        h=self.word(x)+self.pos(torch.arange(x.size(1)))
        if self.mode=="reset":
            h=self.body(h.reshape(-1,1,D))[0].reshape(x.size(0),x.size(1),D)
        else:
            h=self.body(h)[0]
        mask=x.ne(PAD)
        pooled=self.read((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))
        o=self.ops(pooled).reshape(-1,2,len(OPS))
        pointer=torch.einsum("brd,bld->brl",self.query(pooled).reshape(-1,3,D),self.key(h))/D**.5
        pointer=pointer.masked_fill(x[:,None,:].ne(NUM),-1e9)
        return o,pointer


@torch.inference_mode()
def plans(model,rows):
    x,_,_=tensors(rows)
    out=[]
    for batch in x.split(64):
        o,p=model(batch)
        out.extend(zip(o.argmax(-1).tolist(),p.argmax(-1).tolist()))
    return out


def plan_correct(pred,rows):
    return [o==r["ops"] and p==r["pointers"] for (o,p),r in zip(pred,rows)]


def train():
    admit()
    start=time.monotonic()
    ROOT.mkdir(exist_ok=False)
    train_rows=[r for w in (3,4) for r in dataset("train",w,TRAIN_PAIRS)]
    dev=dataset("dev",5,TRAIN_PAIRS)
    x,o,p=tensors(train_rows)
    raw={}
    records=[]
    for seed in SEEDS:
        for mode in MODES:
            m=Planner(seed+900,mode)
            opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
            rng=torch.Generator().manual_seed(seed+900)
            for step in range(STEPS):
                idx=torch.randint(len(x),(32,),generator=rng)
                opt.zero_grad(set_to_none=True)
                a,b=m(x[idx])
                loss=F.cross_entropy(a.flatten(0,1),o[idx].flatten())+F.cross_entropy(b.flatten(0,1),p[idx].flatten())
                require(bool(torch.isfinite(loss)),"finite planner loss")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if step%32==0: guard(start)
            m.eval().requires_grad_(False)
            correct=plan_correct(plans(m,dev),dev)
            records.append(dict(seed=seed,mode=mode,dev_accuracy=sum(correct)/len(correct),
                         digest=model_state_digest(m),parameters=sum(p.numel() for p in m.parameters()),updates=STEPS))
            raw[f"{seed}-{mode}"]=m.state_dict()
    torch.save(raw,ROOT/"planner-weights.pt")
    receipt=dict(source=os.environ["GITHUB_SHA"],records=records,weights_sha256=filehash(ROOT/"planner-weights.pt"),
                 train_questions=len(train_rows),dev_questions=len(dev),train_digest=stable_digest(train_rows),
                 dev_digest=stable_digest(dev),updates=len(records)*STEPS,
                 wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"planner-training.json",receipt)
    print("PLANNER_TRAIN",json.dumps(receipt,sort_keys=True),flush=True)


def load_planners():
    r=json.loads((ROOT/"planner-training.json").read_text())
    require(r["source"]==os.environ["GITHUB_SHA"] and r["weights_sha256"]==filehash(ROOT/"planner-weights.pt"),"planner custody")
    require(r["train_digest"]==stable_digest([z for w in (3,4) for z in dataset("train",w,TRAIN_PAIRS)])
            and r["dev_digest"]==stable_digest(dataset("dev",5,TRAIN_PAIRS)),"planner panel provenance")
    states=torch.load(ROOT/"planner-weights.pt",map_location="cpu",weights_only=True)
    require(set(states)=={f"{s}-{m}" for s in SEEDS for m in MODES},"planner keys")
    out={}
    for rec in r["records"]:
        s,m=rec["seed"],rec["mode"]
        p=Planner(s+900,m)
        p.load_state_dict(states[f"{s}-{m}"],strict=True)
        require(model_state_digest(p)==rec["digest"],"planner digest")
        out[s,m]=p.eval().requires_grad_(False)
    require(len(out)==len(SEEDS)*len(MODES),"planner recovery")
    return out,r


def load_skills():
    ledger=json.loads(CONT_LEDGER.read_text())
    require(ledger["source"]==CONT_SHA and ledger["run"]==CONT_RUN,"continuation source")
    terminal=ledger["terminal"]
    path=Path("continued")
    require(json.loads((path/"final-receipt.json").read_text())==terminal,"continuation receipt")
    require(filehash(path/"selected-weights.pt")==terminal["selected_weights_sha256"],"selected bytes")
    selected=torch.load(path/"selected-weights.pt",map_location="cpu",weights_only=True)
    banks={s:{} for s in SEEDS}
    require(set(selected)=={f"{t}-{s}" for t in OPS[2:] for s in SEEDS},"selected keys")
    for task in OPS:
        parents=base_models(task)
        for seed in SEEDS:
            p=parents[seed]
            require(model_state_digest(p)==terminal["base_model_digests"][task][str(seed)],"old expert digest")
            if task in OPS[2:]:
                mode=terminal["weak_tasks"][task]["recipes"][str(seed)]["choice"]
                if mode=="frozen":
                    m=Expert(seed)
                    expected=model_state_digest(p)
                else:
                    m=Continuation(seed,p,mode=="feedback")
                    expect=next(r for r in ledger["training"][task]["records"] if r["seed"]==seed and r["mode"]==mode)
                    expected=expect["model_digest"]
                m.load_state_dict(selected[f"{task}-{seed}"],strict=True)
                require(model_state_digest(m)==expected,"selected expert digest")
                p=m
            banks[seed][task]=p.eval().requires_grad_(False)
    return banks


def valid_pair(task,a,b,w):
    lo,hi=10**(w-1),10**w
    if not lo<=a<hi: return False
    if task in OPS[:2]:
        return lo<=b<hi and (task!="subtraction" or a>=b)
    return 1<=b<=9


def execute(banks,pred,rows):
    """Execute neural predictions. No true roles, operations or intermediate values."""
    groups={}
    result=[None]*len(rows)
    for i,((o,p),r) in enumerate(zip(pred,rows)):
        if len(set(p))!=3: continue
        _,words=tokenize(r["text"])
        if any(j>=len(words) or not words[j].isdigit() for j in p): continue
        a,b,c=[int(words[j]) for j in p]
        f,g=[OPS[k] for k in o]
        w=len(str(a))  # derived from the predicted operand, not panel metadata
        if not 3<=w<=7: continue
        if not valid_pair(f,a,b,w): continue
        groups.setdefault((f,g,w),[]).append((i,a,b,c))
    for (f,g,w),group in groups.items():
        x=inputs(f,[canonical(f,a,b) for _,a,b,c in group],w)
        mid=[decode(f,d) for d in predictions(banks[f],x).tolist()]
        valid=[(i,z,c) for (i,a,b,c),z in zip(group,mid) if valid_pair(g,z,c,w)]
        if not valid: continue
        y=inputs(g,[canonical(g,z,c) for i,z,c in valid],w)
        values=[decode(g,d) for d in predictions(banks[g],y).tolist()]
        for (i,z,c),value in zip(valid,values):
            result[i]=value
    return result


def answers(rows):
    # Offline exact labels, not passed to execute().
    return [apply_op(r["pair"][1],apply_op(r["pair"][0],r["values"][0],r["values"][1]),r["values"][2]) for r in rows]


def evaluate():
    admit()
    start=time.monotonic()
    models,training=load_planners()
    banks=load_skills()
    before={str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()}
    dev_scores={str(s):{m:next(r["dev_accuracy"] for r in training["records"] if r["seed"]==s and r["mode"]==m) for m in MODES} for s in SEEDS}
    chosen={str(s):max(dev_scores[str(s)],key=dev_scores[str(s)].get) for s in SEEDS}
    print("PLANNER_FROZEN_RECIPE",json.dumps(chosen,sort_keys=True),flush=True)
    fresh=[r for w in (5,6,7) for r in dataset("fresh",w,PAIRS)]
    groups={"known_pair":[i for i,r in enumerate(fresh) if tuple(r["pair"]) in TRAIN_PAIRS],
            "heldout_pair":[i for i,r in enumerate(fresh) if tuple(r["pair"]) in HELDOUT]}
    all_bits={role:{"plan":[],"answer":[]} for role in (*MODES,"selected","oracle_plan")}
    for s in SEEDS:
        outputs={m:plans(models[s,m],fresh) for m in MODES}
        outputs["selected"]=outputs[chosen[str(s)]]
        outputs["oracle_plan"]=[(r["ops"],r["pointers"]) for r in fresh]
        for m,p in outputs.items():
            vals=execute(banks[s],p,fresh)
            gold=answers(fresh)
            all_bits[m]["plan"].append(plan_correct(p,fresh))
            all_bits[m]["answer"].append([v==a for v,a in zip(vals,gold)])
        guard(start,360)
    stats=[]
    metrics={}
    for group,idx in groups.items():
        metrics[group]={}
        for mode,kind in all_bits.items():
            metrics[group][mode]={k:sum(sum(row[j] for j in idx) for row in bits)/(len(SEEDS)*len(idx))
                                   for k,bits in kind.items()}
        for metric in ("plan","answer"):
            ca=[[row[j] for j in idx] for row in all_bits["reset"][metric]]
            cb=[[row[j] for j in idx] for row in all_bits["recurrent"][metric]]
            stats.append(dict(group=group,metric=metric,
                       **paired_question_cluster_inference(ca,cb,resamples=2048).to_dict()))
    for r,p in zip(stats,holm_bonferroni([r["two_sided_signflip_p"] for r in stats])):
        r["holm_p"]=p
        r["exploratory_superiority"]=p<.05 and r["mean_delta"]>=.02 and r["ci95_low"]>0
    require(before=={str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()},"specialist drift")
    result=dict(source=os.environ["GITHUB_SHA"],prior_run=CONT_RUN,prior_source=CONT_SHA,
                planner_updates=training["updates"],specialist_updates=0,specialists_exactly_frozen=True,
                fresh_questions=len(fresh),fresh_digest=stable_digest(fresh),selected_recipe=chosen,
                dev_scores=dev_scores,metrics=metrics,comparisons=stats,
                actual_617m_training=False,private_acceptance=False,auto_promoted=False,
                wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"planner-final.json",result)
    write_json(ROOT/"planner-paired-outcomes.json",all_bits)
    print("PLANNER_RESULT",json.dumps(result,sort_keys=True),flush=True)

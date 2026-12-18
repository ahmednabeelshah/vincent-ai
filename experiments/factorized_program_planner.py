"""Public, compositional role-factorized planner correction. No prior learning repeated."""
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

from experiments.neural_program_planner import (
    OPS, ALIASES, PAIRS, HELDOUT, TRAIN_PAIRS as OLD_TRAIN, make_values,
    dataset as old_dataset, load_skills, execute, answers, plan_correct,
)
from experiments.continued_specialists import FAMILIES, program_panel
from experiments.specialist_curriculum import SEEDS, admit, filehash, guard, write_json
from vincent.factory.contracts import require, model_state_digest, stable_digest, process_memory_stats
from vincent.factory.search import holm_bonferroni
from vincent.scientist.clustered_stats import paired_question_cluster_inference

DEV_PAIRS=(("addition","addition"),("divide_digit","multiply_digit"))
TRAIN_PAIRS=tuple(p for p in PAIRS if p not in HELDOUT and p not in DEV_PAIRS)
TEST_PAIRS=tuple(p for p in PAIRS if p not in DEV_PAIRS)
FIRST=("first take A P B","begin with A P B","first P B using A",
       "start from A and P B","before that P B with A")
SECOND=("then Q C","finish by Q C","after that Q C","next apply Q to C","finally Q C")
DIST=("reference D","ignore D","note D")
NEW_FIRST=("using A first P B","before that take A and P B")
NEW_SECOND=("apply Q to C next","Q C after that")
PAD,NUM,UNK=0,1,2
LENGTH=24
D=48
STEPS=768
MODES=("global","latent_factorized","role_supervised")
ROOT=Path("public-factorized")
VOCAB={w:i+3 for i,w in enumerate(sorted(
    {w for t in (*FIRST,*SECOND,*DIST) for w in t.split() if w not in ("A","B","C","D","P","Q")}|
    {w for v in ALIASES for w in v}))}


def templates(phase):
    """Hold out combinations, not whole local lexical fragments."""
    result=[]
    if phase=="stress":
        for f,s,rev,pos,d in itertools.product(NEW_FIRST,NEW_SECOND,range(2),range(3),DIST):
            clauses=[f,s] if not rev else [s,f]
            clauses.insert(pos,d)
            result.append(" ".join(clauses))
    else:
        for i,j,rev,pos,k in itertools.product(range(len(FIRST)),range(len(SECOND)),range(2),range(3),range(len(DIST))):
            # Deterministic partition of 450 structural combinations.
            bucket=(i*11+j*7+rev*3+pos*5+k*13)%7
            split="dev" if bucket==0 else "fresh" if bucket==1 else "train"
            if phase!=split: continue
            clauses=[FIRST[i],SECOND[j]] if not rev else [SECOND[j],FIRST[i]]
            clauses.insert(pos,DIST[k])
            result.append(" ".join(clauses))
    require(len(result)==len(set(result)) and result,"unique templates")
    return result


def tokenize(text):
    words=text.lower().split()
    require(1<=len(words)<=LENGTH,"text limit")
    ids=[NUM if w.isascii() and w.isdigit() else VOCAB.get(w,UNK) for w in words]
    require(ids.count(NUM)==4 and UNK not in ids,"restricted lexical scope")
    return ids+[PAD]*(LENGTH-len(ids))


def render(pair,values,template,alias):
    a,b,c,d=values
    slots=template.split()
    items=dict(A=str(a),B=str(b),C=str(c),D=str(d),
               P=ALIASES[OPS.index(pair[0])][alias[0]],Q=ALIASES[OPS.index(pair[1])][alias[1]])
    require(all(slots.count(k)==1 for k in items),"template roles")
    text=" ".join(items.get(w,w) for w in slots)
    return dict(text=text,ids=tokenize(text),ops=[OPS.index(t) for t in pair],
                pointers=[slots.index(k) for k in ("A","B","C")],
                op_positions=[slots.index(k) for k in ("P","Q")],
                pair=list(pair),values=list(values),template=template)


def prior_ids(w):
    prior={}
    if w in (3,4):
        rows=old_dataset("train",w,OLD_TRAIN)
    else:
        rows=old_dataset("fresh",w,PAIRS)
        if w==5: rows+=old_dataset("dev",5,OLD_TRAIN)
    for r in rows:
        prior.setdefault(tuple(r["pair"]),set()).add(tuple(r["values"][:3]))
    if w>=5:
        for p in FAMILIES:
            prior.setdefault(p,set()).update(program_panel(p,w))
    return prior


def build(phase,w):
    require(phase in ("train","dev","fresh","stress"),"phase")
    require((phase=="train" and w in (3,4)) or (phase=="dev" and w==5) or
            (phase in ("fresh","stress") and w in (5,6,7)),"width firewall")
    historical=prior_ids(w)
    rng=random.Random(1300427+{"train":11,"dev":22,"fresh":33,"stress":44}[phase]+w)
    tpl=templates(phase)
    pairs=TRAIN_PAIRS if phase=="train" else tuple(p for p in PAIRS if p not in HELDOUT) if phase=="dev" else TEST_PAIRS
    count=192 if phase=="train" else 64 if phase=="dev" else 32
    rows=[]
    # Exclude earlier partitions in this campaign by reconstructing deterministic
    # identities, not outcome-dependent selection.
    if phase in ("fresh","stress") and w==5:
        for r in build("dev",5):
            historical.setdefault(tuple(r["pair"]),set()).add(tuple(r["values"][:3]))
    if phase=="stress":
        for r in build("fresh",w):
            historical.setdefault(tuple(r["pair"]),set()).add(tuple(r["values"][:3]))
    for pair in pairs:
        forbidden=set(historical.get(pair,()))
        order=list(tpl)
        rng.shuffle(order)
        for i in range(count):
            v=make_values(pair,w,rng,forbidden)
            r=render(pair,v,order[i%len(order)],(rng.randrange(2),rng.randrange(2)))
            r["width"]=w
            rows.append(r)
    require(len({r["text"] for r in rows})==len(rows),"unique strings")
    return rows


def tensors(rows):
    return tuple(torch.tensor([r[k] for r in rows]) for k in ("ids","ops","pointers","op_positions"))


class FactorizedPlanner(nn.Module):
    """Predict positions and shared lexical operation meaning separately."""
    def __init__(self,seed,mode):
        super().__init__()
        require(mode in MODES,"mode")
        torch.manual_seed(seed)
        self.mode=mode
        self.word=nn.Embedding(len(VOCAB)+3,D,padding_idx=PAD)
        self.pos=nn.Embedding(LENGTH,D)
        self.body=nn.GRU(D,D//2,batch_first=True,bidirectional=True)
        self.read=nn.Sequential(nn.Linear(D,D),nn.SiLU())
        self.global_ops=nn.Linear(D,2*len(OPS))
        self.roles=nn.Linear(D,5)
        self.query=nn.Linear(D,5*D)
        self.key=nn.Linear(D,D,bias=False)
        # Shared word-level operation semantics, identical at either slot.
        self.lexical=nn.Sequential(nn.Linear(D,D),nn.SiLU(),nn.Linear(D,len(OPS)))

    def forward(self,x):
        word=self.word(x)
        h=self.body(word+self.pos(torch.arange(x.size(1))))[0]
        mask=x.ne(PAD)
        pooled=self.read((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))
        role=self.roles(h).transpose(1,2)+torch.einsum(
            "brd,bld->brl",self.query(pooled).reshape(-1,5,D),self.key(h))/D**.5
        ptr=role[:,:3].masked_fill(x[:,None,:].ne(NUM),-1e9)
        # No operation-word lexicon or true location mask: ANY word may be an op.
        loc=role[:,3:].masked_fill((x.eq(PAD)|x.eq(NUM))[:,None,:],-1e9)
        lexical=self.lexical(word)
        if self.mode=="global":
            op=F.log_softmax(self.global_ops(pooled).reshape(-1,2,len(OPS)),-1)
        else:
            op=torch.logsumexp(F.log_softmax(loc,-1).unsqueeze(-1)+
                               F.log_softmax(lexical,-1).unsqueeze(1),dim=2)
        return op,ptr,loc,lexical


def loss_for(model,x,o,p,l):
    op,ptr,loc,lexical=model(x)
    loss=F.nll_loss(op.flatten(0,1),o.flatten())+F.cross_entropy(ptr.flatten(0,1),p.flatten())
    if model.mode=="role_supervised":
        # Teacher op positions and lexical targets are used ONLY at training.
        local=torch.gather(lexical,1,l[:,:,None].expand(-1,-1,len(OPS)))
        loss=loss+.5*F.cross_entropy(loc.flatten(0,1),l.flatten())+.5*F.cross_entropy(local.flatten(0,1),o.flatten())
    return loss


@torch.inference_mode()
def infer(model,rows):
    x,_,_,_=tensors(rows)
    out=[]
    for batch in x.split(64):
        o,p,_,_=model(batch)
        out.extend(zip(o.argmax(-1).tolist(),p.argmax(-1).tolist()))
    return out


def groups_dev(rows):
    return {"known":[i for i,r in enumerate(rows) if tuple(r["pair"]) in TRAIN_PAIRS],
            "dev_only":[i for i,r in enumerate(rows) if tuple(r["pair"]) in DEV_PAIRS]}


def train():
    admit()
    start=time.monotonic()
    ROOT.mkdir(exist_ok=False)
    train_rows=build("train",3)+build("train",4)
    dev=build("dev",5)
    dev_groups=groups_dev(dev)
    x,o,p,l=tensors(train_rows)
    records=[]
    raw={}
    for seed in SEEDS:
        for mode in MODES:
            model=FactorizedPlanner(seed+1900,mode)
            opt=torch.optim.AdamW(model.parameters(),lr=.003,foreach=False)
            rng=torch.Generator().manual_seed(seed+1901)
            for step in range(STEPS):
                idx=torch.randint(len(x),(32,),generator=rng)
                opt.zero_grad(set_to_none=True)
                loss=loss_for(model,x[idx],o[idx],p[idx],l[idx])
                require(bool(torch.isfinite(loss)),"finite")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if step%32==0: guard(start,360)
            model.eval().requires_grad_(False)
            good=plan_correct(infer(model,dev),dev)
            scores={k:sum(good[i] for i in ids)/len(ids) for k,ids in dev_groups.items()}
            records.append(dict(seed=seed,mode=mode,dev_scores=scores,
                                dev_balanced_accuracy=sum(scores.values())/2,
                                digest=model_state_digest(model),parameters=sum(p.numel() for p in model.parameters()),
                                updates=STEPS))
            raw[f"{seed}-{mode}"]=model.state_dict()
    torch.save(raw,ROOT/"weights.pt")
    receipt=dict(source=os.environ["GITHUB_SHA"],records=records,
                 train_digest=stable_digest(train_rows),dev_digest=stable_digest(dev),
                 train_questions=len(train_rows),dev_questions=len(dev),updates=len(records)*STEPS,
                 weights_sha256=filehash(ROOT/"weights.pt"),
                 wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"training.json",receipt)
    print("FACTORIZED_TRAIN",json.dumps(receipt,sort_keys=True),flush=True)


def restore():
    r=json.loads((ROOT/"training.json").read_text())
    require(r["source"]==os.environ["GITHUB_SHA"] and r["weights_sha256"]==filehash(ROOT/"weights.pt"),"state identity")
    require(r["train_digest"]==stable_digest(build("train",3)+build("train",4)) and
            r["dev_digest"]==stable_digest(build("dev",5)),"panel identity")
    raw=torch.load(ROOT/"weights.pt",weights_only=True,map_location="cpu")
    require(set(raw)=={f"{s}-{m}" for s in SEEDS for m in MODES},"state keys")
    models={}
    for z in r["records"]:
        s,m=z["seed"],z["mode"]
        model=FactorizedPlanner(s+1900,m)
        model.load_state_dict(raw[f"{s}-{m}"],strict=True)
        require(model_state_digest(model)==z["digest"],"planner digest")
        models[s,m]=model.eval().requires_grad_(False)
    require(len(models)==len(SEEDS)*len(MODES),"recovery")
    return models,r


def evaluate():
    admit()
    start=time.monotonic()
    models,training=restore()
    banks=load_skills()
    before={str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()}
    dev={str(s):{m:next(r["dev_balanced_accuracy"] for r in training["records"] if r["seed"]==s and r["mode"]==m)
                  for m in MODES} for s in SEEDS}
    selected={str(s):max(dev[str(s)],key=dev[str(s)].get) for s in SEEDS}
    print("FACTORIZED_FROZEN_RECIPE",json.dumps(selected,sort_keys=True),flush=True)
    full={}
    comparison=[]
    raw={}
    for phase in ("fresh","stress"):
        rows=[r for w in (5,6,7) for r in build(phase,w)]
        groups={"known_pair":[i for i,r in enumerate(rows) if tuple(r["pair"]) in TRAIN_PAIRS],
                "heldout_pair":[i for i,r in enumerate(rows) if tuple(r["pair"]) in HELDOUT]}
        names=(*MODES,"selected","oracle_plan")
        bits={m:{"plan":[],"answer":[]} for m in names}
        per_seed=[]
        for s in SEEDS:
            ps={m:infer(models[s,m],rows) for m in MODES}
            ps["selected"]=ps[selected[str(s)]]
            ps["oracle_plan"]=[(r["ops"],r["pointers"]) for r in rows]
            for m,p in ps.items():
                vals=execute(banks[s],p,rows)
                gold=answers(rows)
                bits[m]["plan"].append(plan_correct(p,rows))
                bits[m]["answer"].append([v==a for v,a in zip(vals,gold)])
            guard(start,360)
        full[phase]={"questions":len(rows),"digest":stable_digest(rows),"groups":{}}
        for name,ids in groups.items():
            result={m:{k:sum(sum(row[i] for i in ids) for row in seq)/(len(SEEDS)*len(ids))
                       for k,seq in bits[m].items()} for m in names}
            mastery=all(sum(row[i] for i in ids)/len(ids)>=.9 for row in bits["selected"]["plan"])
            full[phase]["groups"][name]=dict(questions=len(ids),accuracy=result,plan_mastery_all_seeds=mastery,
                selected_plan_by_seed=[sum(row[i] for i in ids)/len(ids) for row in bits["selected"]["plan"]])
            for control in ("global","latent_factorized"):
                for kind in ("plan","answer"):
                    ca=[[row[i] for i in ids] for row in bits[control][kind]]
                    cb=[[row[i] for i in ids] for row in bits["role_supervised"][kind]]
                    comparison.append(dict(phase=phase,group=name,metric=kind,control=control,candidate="role_supervised",
                    **paired_question_cluster_inference(ca,cb,resamples=2048).to_dict()))
        raw[phase]=bits
    for r,p in zip(comparison,holm_bonferroni([r["two_sided_signflip_p"] for r in comparison])):
        r["holm_p"]=p
        r["exploratory_superiority"]=p<.05 and r["mean_delta"]>=.02 and r["ci95_low"]>0
    require(before=={str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()},"expert immutability")
    receipt=dict(source=os.environ["GITHUB_SHA"],previous_failed_planner_run=50317721892,
                 frozen_expert_source_run=50316302415,planner_updates=training["updates"],specialist_updates=0,
                 frozen_expert_digests=before,dev_scores=dev,selected=selected,
                 groups=full,fresh_questions=sum(v["questions"] for v in full.values()),comparisons=comparison,
                 actual_617m_training=False,private_acceptance=False,auto_promoted=False,
                 wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"final-receipt.json",receipt)
    write_json(ROOT/"paired-outcomes.json",raw)
    print("FACTORIZED_RESULT",json.dumps(receipt,sort_keys=True),flush=True)

"""Bounded synthetic CPU screen: multi-teacher KD, verified self-training, RLVR.

This is not a Vincent checkpoint, financial strategy or external model evaluation.
Teachers see a larger training pool but never the held-out tuples. All student
arms start from identical weights and see exactly the same batches. Teacher
training and caching costs are reported separately, not treated as free.
"""
import argparse
import copy
import hashlib
import json
import random
import time
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("sft", "single_kd", "multi_kd", "verified_self", "rlvr")
SEEDS = (0, 1, 2)
OPS = ((1, 1), (1, -1), (2, 1), (1, 2))

def dataset(seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for op, (u, v) in enumerate(OPS):
        for a in range(-8, 9):
            for b in range(-8, 9):
                for c in range(-8, 9):
                    delta = u*a + v*b - c
                    y = int(delta > 0) - int(delta < 0) + 1
                    groups[(op, y)].append((op, a, b, c, y))
    teacher, student, held = [], [], []
    for key in sorted(groups):
        rows = groups[key]
        rng.shuffle(rows)
        assert len(rows) >= 128
        teacher.extend(rows[:80])
        student.extend(rows[:20])
        held.extend(rows[80:128])
    for rows in (teacher, student, held):
        rng.shuffle(rows)
    assert set(student) <= set(teacher)
    assert not set(teacher) & set(held)
    def encode(rows):
        x = torch.tensor([[float(op == j) for j in range(4)] +
                          [a/8, b/8, c/8] for op,a,b,c,y in rows])
        y = torch.tensor([r[-1] for r in rows])
        return x,y
    return encode(teacher), encode(student), encode(held), {
        "teacher_rows": len(teacher), "student_rows": len(student),
        "held_rows": len(held),
        "held_sha256": hashlib.sha256(json.dumps(held).encode()).hexdigest(),
        "training_sha256": hashlib.sha256(json.dumps(teacher).encode()).hexdigest(),
        "student_sha256": hashlib.sha256(json.dumps(student).encode()).hexdigest(),
        "held_disjoint": True}

def model(width, seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(7,width), nn.Tanh(),
                         nn.Linear(width,width), nn.Tanh(), nn.Linear(width,3))

def sha(model):
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(bytes(p.detach().contiguous().view(torch.uint8).reshape(-1).tolist()))
    return h.hexdigest()

@torch.no_grad()
def accuracy(m, x, y):
    return (m(x).argmax(-1)==y)

def batches(n, count, seed):
    gen=torch.Generator().manual_seed(seed)
    return [torch.randint(n,(32,),generator=gen) for _ in range(count)]

def train_ce(m, x, y, stream):
    opt=torch.optim.AdamW(m.parameters(),lr=.008)
    for idx in stream:
        loss=F.cross_entropy(m(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

def run(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (tx,ty),(sx,sy),(hx,hy),meta=dataset(seed)
    teachers=[]
    t0=time.monotonic()
    for offset,width in [(100,48),(200,64)]:
        m=model(width,seed+offset)
        train_ce(m,tx,ty,batches(len(ty),500,seed+offset+1))
        teachers.append(m.eval().requires_grad_(False))
    teacher_hash=[sha(m) for m in teachers]
    with torch.no_grad():
        targets=[F.softmax(m(sx)/2,dim=-1) for m in teachers]
    teacher_seconds=time.monotonic()-t0
    teacher_scores=[int(accuracy(m,hx,hy).sum()) for m in teachers]
    t0=time.monotonic()
    parent=model(12,seed+300)
    train_ce(parent,sx,sy,batches(len(sy),80,seed+301))
    warm_seconds=time.monotonic()-t0
    parent_hash=sha(parent)
    stream=batches(len(sy),160,seed+302)
    results={}
    vecs={}
    for arm in ARMS:
        m=copy.deepcopy(parent)
        assert sha(m)==parent_hash
        opt=torch.optim.AdamW(m.parameters(),lr=.004)
        gen=torch.Generator().manual_seed(seed+303)
        t0=time.monotonic()
        updated=verified=0
        for idx in stream:
            logits=m(sx[idx])
            y=sy[idx]
            ce=F.cross_entropy(logits,y)
            if arm in ("single_kd","multi_kd"):
                target=targets[0][idx] if arm=="single_kd" else (targets[0][idx]+targets[1][idx])/2
                loss=.5*ce+.5*4*F.kl_div(F.log_softmax(logits/2,-1),target,reduction="batchmean")
            elif arm in ("verified_self","rlvr"):
                probs=F.softmax(logits,-1)
                action=torch.multinomial(probs.detach(),1,generator=gen).squeeze(1)
                reward=(action==y).float()
                verified+=int(reward.sum())
                if arm=="verified_self":
                    if not bool(reward.any()):
                        continue
                    loss=F.cross_entropy(logits[reward.bool()],action[reward.bool()])
                else:
                    logp=F.log_softmax(logits,-1).gather(1,action[:,None]).squeeze(1)
                    loss=-(logp*(reward-reward.mean()).detach()).mean()
            else:
                loss=ce
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            updated+=1
        vec=accuracy(m,hx,hy)
        vecs[arm]=vec
        results[arm]={"correct":int(vec.sum()),"updates":updated,
                      "presentations":len(stream)*32,
                      "verified_samples":verified,"seconds":round(time.monotonic()-t0,4)}
    assert [sha(m) for m in teachers]==teacher_hash
    assert sha(parent)==parent_hash
    for arm,vec in vecs.items():
        base=vecs["sft"]
        results[arm].update(wins=int((vec & ~base).sum()),losses=int((~vec & base).sum()))
    return {"seed":seed,**meta,"teacher_correct":teacher_scores,
            "teacher_updates":1000,"teacher_presentations":32000,
            "teacher_seconds":round(teacher_seconds,4),"warmup_seconds":round(warm_seconds,4),
            "warmup_correct":int(accuracy(parent,hx,hy).sum()),
            "student_parameters":sum(p.numel() for p in parent.parameters()),
            "chance_and_majority":1/3,"arms":results,
            "teacher_frozen_verified":True}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    runs=[run(seed) for seed in SEEDS]
    summary={arm:{
        "mean_accuracy":sum(r["arms"][arm]["correct"]/r["held_rows"] for r in runs)/len(runs),
        "per_seed_accuracy":[r["arms"][arm]["correct"]/r["held_rows"] for r in runs],
        "wins":sum(r["arms"][arm]["wins"] for r in runs),
        "losses":sum(r["arms"][arm]["losses"] for r in runs),
        "student_seconds":sum(r["arms"][arm]["seconds"] for r in runs)
    } for arm in ARMS}
    # Pilot decision rule, not a significance test or model-promotion gate.
    eligible=all(min(r["teacher_correct"])/r["held_rows"]>=.8 for r in runs)
    screening={arm:eligible and all(
        (r["arms"][arm]["correct"]-r["arms"]["sft"]["correct"])/r["held_rows"]>=.03
        for r in runs) for arm in ARMS if arm!="sft"}
    result={"schema":"vincent.synthetic.intelligence_screen.v1",
            "runs":runs,"summary":summary,"teachers_pass_80pct":eligible,
            "all_three_seeds_gain_at_least_3pp":screening,
            "production_acceptance":False}
    with open(args.out,"x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("CPU_SCREEN_RESULT",json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()

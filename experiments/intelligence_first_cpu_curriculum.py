"""Intelligence-first CPU screen 2: additional-pool transfer vs direct labels.

Synthetic structured arithmetic comparison only. Disjoint teacher training,
student seed, unlabeled candidate pool, ID test and range-shift test. Candidate
selection does not consult pool labels. Oracle controls consume the same
selected examples with true labels, and thus have a different label budget.
All students share initialization, architecture, optimizer and fixed updates.
Process supervision uses an extra exact signed-margin target on seed examples.
No external models, production checkpoints or private data are accessed.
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

from intelligence_first_cpu_screen import model, sha, train_ce, batches, OPS

SEEDS = (11, 12, 13, 14, 15)
ARMS = ("seed_sft", "seed_process", "random_kd", "targeted_kd",
        "random_oracle", "targeted_oracle")
CHECKPOINTS = (60, 120, 240)
TEACHER_STEPS = 700
WARM_STEPS = 100
STEPS = 240

def digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

def partition(seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    shifted = defaultdict(list)
    for op, (u, v) in enumerate(OPS):
        for a in range(-18, 19):
            for b in range(-18, 19):
                for c in range(-18, 19):
                    margin = u*a+v*b-c
                    y = int(margin > 0)-int(margin < 0)+1
                    row = (op,a,b,c,y,margin)
                    (groups if max(abs(a),abs(b),abs(c)) <= 12 else shifted)[(op,y)].append(row)
    parts = {k:[] for k in ("teacher","seed","pool","id","shift")}
    for key in sorted(groups):
        rows=groups[key]
        rng.shuffle(rows)
        rng.shuffle(shifted[key])
        assert len(rows)>=252 and len(shifted[key])>=60
        parts["teacher"].extend(rows[:80])
        parts["seed"].extend(rows[80:92])
        parts["pool"].extend(rows[92:192])
        parts["id"].extend(rows[192:252])
        parts["shift"].extend(shifted[key][:60])
    for rows in parts.values():
        rng.shuffle(rows)
    names=list(parts)
    assert all(len(set(rows))==len(rows) for rows in parts.values())
    assert all(not set(parts[a]) & set(parts[b]) for i,a in enumerate(names) for b in names[i+1:])
    assert all(len({r[-2] for r in rows})==3 for rows in parts.values())
    def encode(rows):
        x=torch.tensor([[float(o==j) for j in range(4)]+[a/12,b/12,c/12]
                        for o,a,b,c,y,m in rows],dtype=torch.float32)
        y=torch.tensor([r[-2] for r in rows],dtype=torch.long)
        margin=torch.tensor([r[-1]/48 for r in rows],dtype=torch.float32)
        op=torch.tensor([r[0] for r in rows],dtype=torch.long)
        return x,y,margin,op
    return {k:encode(v) for k,v in parts.items()}, {
        k:{"count":len(v),"sha256":digest(v)} for k,v in parts.items()}

class Student(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.trunk=nn.Sequential(nn.Linear(7,24),nn.Tanh(),nn.Linear(24,24),nn.Tanh())
        self.head=nn.Linear(24,3)
        self.process=nn.Linear(24,1)
    def forward(self,x):
        h=self.trunk(x)
        return self.head(h),self.process(h).squeeze(-1)

def student_step(m,opt,x,y,margin=None):
    logits,aux=m(x)
    loss=F.cross_entropy(logits,y)
    if margin is not None:
        loss=loss+.5*F.mse_loss(aux,margin)
    opt.zero_grad(set_to_none=True)
    assert bool(torch.isfinite(loss))
    loss.backward()
    opt.step()

@torch.no_grad()
def correct(m,data):
    x,y,_,_=data
    out=m(x)
    if isinstance(out,tuple):
        out=out[0]
    return out.argmax(-1)==y

@torch.no_grad()
def choose(pool_x,pool_op,teachers,parent,seed):
    # All arguments exclude hidden pool labels. Equal selections per operation.
    probs=torch.stack([F.softmax(t(pool_x),-1) for t in teachers])
    mean=probs.mean(0)
    soft=torch.stack([F.softmax(t(pool_x)/2,-1) for t in teachers]).mean(0)
    parent_probs=F.softmax(parent(pool_x)[0],-1)
    agreement=probs[0].argmax(-1)==probs[1].argmax(-1)
    conf=mean.max(-1).values
    # Confidence-weighted disagreement with the student prioritizes likely
    # useful corrections; no held-out or true pool labels used for ranking.
    need=(mean*(mean.clamp_min(1e-8).log()-parent_probs.clamp_min(1e-8).log())).sum(-1)
    score=agreement.float()*conf*(1+need.clamp_min(0))
    rng=random.Random(seed)
    random_ids=[]
    targeted_ids=[]
    for op in range(4):
        ids=torch.where(pool_op==op)[0].tolist()
        assert len(ids)>=60
        random_ids.extend(rng.sample(ids,60))
        targeted_ids.extend(sorted(ids,key=lambda i:(-float(score[i]),i))[:60])
    assert len(set(random_ids))==len(set(targeted_ids))==240
    return {"random":torch.tensor(random_ids),"targeted":torch.tensor(targeted_ids)},mean,soft,agreement

def run(seed):
    start=time.monotonic()
    data,meta=partition(seed)
    tx,ty,_,_=data["teacher"]
    sx,sy,sm,_=data["seed"]
    px,py,_,po=data["pool"]
    teachers=[]
    t0=time.monotonic()
    for offset,width in ((100,48),(200,64)):
        t=model(width,seed+offset)
        train_ce(t,tx,ty,batches(len(ty),TEACHER_STEPS,seed+offset+1))
        teachers.append(t.eval().requires_grad_(False))
    teacher_hash=[sha(t) for t in teachers]
    teacher_seconds=time.monotonic()-t0
    parent=Student(seed+300)
    opt=torch.optim.AdamW(parent.parameters(),lr=.008)
    for idx in batches(len(sy),WARM_STEPS,seed+301):
        student_step(parent,opt,sx[idx],sy[idx])
    parent_hash=sha(parent)
    selected,mean,soft,agreement=choose(px,po,teachers,parent,seed+302)
    # Same index streams for all arms; direct controls repeat seed examples
    # in the second half of each batch rather than consuming pool labels.
    gen=torch.Generator().manual_seed(seed+303)
    stream=[(torch.randint(len(sy),(16,),generator=gen),
             torch.randint(len(sy),(16,),generator=gen),
             torch.randint(240,(16,),generator=gen)) for _ in range(STEPS)]
    results={}
    vectors={}
    for arm in ARMS:
        m=copy.deepcopy(parent)
        assert sha(m)==parent_hash
        opt=torch.optim.AdamW(m.parameters(),lr=.004)
        elapsed=0.
        checkpoints={}
        for step,(base,repeat,extra) in enumerate(stream,1):
            t0=time.monotonic()
            if arm.startswith("seed_"):
                idx=torch.cat((base,repeat))
                student_step(m,opt,sx[idx],sy[idx],sm[idx] if arm=="seed_process" else None)
            else:
                pool_kind="random" if arm.startswith("random_") else "targeted"
                ids=selected[pool_kind][extra]
                logits,_=m(torch.cat((sx[base],px[ids])))
                ce=F.cross_entropy(logits[:16],sy[base])
                if arm.endswith("_kd"):
                    extra_loss=4*F.kl_div(F.log_softmax(logits[16:]/2,-1),
                                         soft[ids],reduction="batchmean")
                else:
                    extra_loss=F.cross_entropy(logits[16:],py[ids])
                loss=.5*(ce+extra_loss)
                assert bool(torch.isfinite(loss))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            elapsed+=time.monotonic()-t0
            if step in CHECKPOINTS:
                # Fixed evaluation checkpoints; metrics never feed selection,
                # stopping, or hyperparameter choice within a run.
                checkpoints[str(step)]={k:int(correct(m,data[k]).sum()) for k in ("id","shift")}
        vectors[arm]={k:correct(m,data[k]) for k in ("id","shift")}
        results[arm]={"checkpoints":checkpoints,"train_seconds":round(elapsed,5),
                      "updates":STEPS,"presentations":32*STEPS,
                      "unique_direct_label_budget":len(sy)+(240 if arm.endswith("_oracle") else 0),
                      "additional_exact_process_targets":len(sy) if arm=="seed_process" else 0}
    for arm in ARMS:
        results[arm]["paired_vs_seed"]={}
        for k in ("id","shift"):
            vec=vectors[arm][k]
            baseline=vectors["seed_sft"][k]
            results[arm]["paired_vs_seed"][k]={"wins":int((vec & ~baseline).sum()),
                                               "losses":int((~vec & baseline).sum())}
    # Teacher accuracy, pseudo-label quality and oracle-label diagnostics
    # are calculated only after all students finish training.
    assert [sha(t) for t in teachers]==teacher_hash and sha(parent)==parent_hash
    selection_report={k:{"count":len(idx),
                         "sha256":digest(idx.tolist()),
                         "teacher_argmax_correct":int((mean[idx].argmax(-1)==py[idx]).sum()),
                         "teacher_agreement":int(agreement[idx].sum())}
                      for k,idx in selected.items()}
    return {"seed":seed,"partitions":meta,"teacher_seconds":round(teacher_seconds,5),
            "teacher_presentations":2*TEACHER_STEPS*32,
            "teacher_correct":{k:[int(correct(t,data[k]).sum()) for t in teachers]
                               for k in ("id","shift")},
            "teacher_frozen_verified":True,"parent_preserved":True,
            "student_parameters":sum(p.numel() for p in parent.parameters()),
            "selected":selection_report,"arms":results,
            "elapsed_seconds":round(time.monotonic()-start,4)}

def summarize(runs):
    summary={}
    def acc(r,a,k,step=240):
        return r["arms"][a]["checkpoints"][str(step)][k]/r["partitions"][k]["count"]
    for a in ARMS:
        summary[a]={k:{str(s):sum(acc(r,a,k,s) for r in runs)/len(runs)
                       for s in CHECKPOINTS} for k in ("id","shift")}
        summary[a]["per_seed_id"]=[acc(r,a,"id") for r in runs]
        summary[a]["per_seed_shift"]=[acc(r,a,"shift") for r in runs]
        summary[a]["train_seconds"]=sum(r["arms"][a]["train_seconds"] for r in runs)
    eligible=all(min(r["teacher_correct"]["id"])/r["partitions"]["id"]["count"]>=.8 for r in runs)
    def gain(a,b,k):
        return [acc(r,a,k)-acc(r,b,k) for r in runs]
    # Predeclared screening criteria, not a statistical significance claim.
    gates={}
    for a in ("seed_process","random_kd","targeted_kd"):
        id_gain=gain(a,"seed_sft","id")
        shift_gain=gain(a,"seed_sft","shift")
        gates[a]={"id_gain_each_seed":id_gain,"shift_gain_each_seed":shift_gain,
                  "pass":(eligible or a=="seed_process") and all(g>=.03 for g in id_gain)
                         and all(g>=-.02 for g in shift_gain)}
    return {"summary":summary,"teacher_id_gate":eligible,"screening":gates,
            "targeted_minus_random_kd_id":gain("targeted_kd","random_kd","id"),
            "targeted_minus_random_oracle_id":gain("targeted_oracle","random_oracle","id"),
            "kd_minus_matched_oracle_id":{k:gain(k+"_kd",k+"_oracle","id")
                                         for k in ("random","targeted")}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs=[run(seed) for seed in SEEDS]
    result={"schema":"vincent.synthetic.sample_efficiency.v2","seeds":list(SEEDS),
            "runs":runs,**summarize(runs),"production_acceptance":False,
            "limitation":"synthetic numeric classification, not actual LLM transfer"}
    with open(args.out,"x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("CPU_CURRICULUM_RESULT",json.dumps(result,allow_nan=False))

if __name__=="__main__":
    main()

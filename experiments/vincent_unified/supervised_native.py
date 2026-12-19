"""Private reviewed native-model job. Training and evaluation use disjoint tasks."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

from .supervised_learning import examples, training_pool, exact_counts, phase_policy,choose_stage,PHASE_STEPS,SEED

GIB=1024**3
TOTAL=617426443
LIMIT=128*1024**2


def encode_rows(tok,rows,context):
    encoded=[]
    end=tok.special_to_id["<|vincent_end|>"]
    for r in rows:
        x=tok.encode_chat([{"role":"user","content":r.prompt},{"role":"assistant","content":r.answer}],max_length=context)
        if not x or x["supervised_tokens"]!=3 or x["input_ids"][-2:]!=[end,tok.eos_token_id] or tok.decode(x["input_ids"][-3:-2])!=r.answer:
            raise ValueError("native single-answer boundary")
        encoded.append(x["input_ids"])
    return encoded


def cache_features(model,tok,rows,guard,batch=4):
    """Capture frozen hidden states at three causal positions, not gold logits."""
    import torch
    encoded=encode_rows(tok,rows,model.max_seq_len)
    end=tok.special_to_id["<|vincent_end|>"]
    features=[None]*len(rows);targets=[None]*len(rows)
    model.eval()
    order=sorted(range(len(rows)),key=lambda i:len(encoded[i]))
    with torch.no_grad():
        for cut in range(0,len(order),batch):
            guard()
            ix=order[cut:cut+batch]
            width=max(len(encoded[i]) for i in ix)
            x=torch.full((len(ix),width),tok.pad_token_id,dtype=torch.long)
            for j,i in enumerate(ix):x[j,:len(encoded[i])]=torch.tensor(encoded[i])
            q=model(x)
            for j,i in enumerate(ix):
                k=len(encoded[i])-3
                feat=q["hidden"][j,k-1:k+2].detach().clone()
                y=torch.tensor(encoded[i][k:],dtype=torch.long)
                if feat.shape[0]!=3 or len(y)!=3 or int(y[1])!=end or not torch.isfinite(feat).all():
                    raise ValueError("invalid cached features")
                features[i]=feat;targets[i]=y
    h=torch.stack(features);y=torch.stack(targets)
    # Verify batch, causal prefix and readout parity against ordinary forwards.
    # This compares representative real rows each time the cache is constructed.
    for i in sorted({0,len(rows)-1}):
        guard()
        ids=encoded[i];k=len(ids)-3
        with torch.no_grad():
            for pos in (k,k+1):
                q=model(torch.tensor([ids[:pos]]))
                readout=model.lm_head(h[i,pos-k])
                native=q["logits"][0,-1]
                if not torch.allclose(readout,native,atol=2e-4,rtol=2e-4) or int(readout.argmax())!=int(native.argmax()):
                    raise ValueError("cached causal readout parity")
    return h,y


def cached_score(model,rows,h,y):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        z=model.lm_head(h)
        p=z.argmax(-1)
        a=(p[:,0]==y[:,0])
        b=a&(p[:,1]==y[:,1])
        out=exact_counts(rows,a.tolist(),b.tolist())
        out["loss"]=float(F.cross_entropy(z.flatten(0,1),y.flatten()))
    return out


def greedy_score(model,tok,rows,guard):
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    outputs=batch_greedy(model,tok,[r.prompt for r in rows],max_new_tokens=3,batch_size=4,progress_check=guard)
    end={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    answer=[];complete=[]
    for r,o in zip(rows,outputs,strict=True):
        ids=o["generated_ids"]
        token=tok.encode(r.answer)
        if len(token)!=1:raise ValueError("single-token target")
        a=bool(ids) and ids[0]==token[0]
        answer.append(a);complete.append(a and len(ids)==2 and ids[1] in end)
    return exact_counts(rows,answer,complete),complete


def replay_features(model,tok,tasks,guard):
    import torch
    hs=[]
    model.eval()
    with torch.no_grad():
        for task in tasks:
            guard()
            prompt=tok.encode(tok.render_chat([{"role":"user","content":task.prompt}],add_generation_prompt=True))
            if len(prompt)>model.max_seq_len:raise ValueError("replay context")
            q=model(torch.tensor([prompt]))
            hs.append(q["hidden"][0,-1].detach().clone())
        h=torch.stack(hs)
        probs=model.lm_head(h).softmax(-1)
    return h,probs


def state(e,streams):
    from experiments.v9b_engine.workload import tensors,digest
    from .scoped_snapshot import sha,rng_read
    return dict(weights=tensors(e.opt.params.items()),moments=tensors(e.opt.items()),
                clocks=digest(e.opt.count),rng=sha(rng_read(streams)))


def run(root,phase,source,deadline,row):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    require(root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.geteuid() and
            not root.stat().st_mode&0o077 and root.resolve().is_relative_to(Path("/tmp")),"private scratch")
    from experiments.v9b_round7_pilot.runtime import preflight
    row["stage"]="PREFLIGHT"
    threads=preflight()
    require(threads==4,"CPU threads")
    import torch
    import numpy as np
    import torch.nn.functional as F
    from bridge.private_v9b_bundle import PARENT,MANIFEST,inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from experiments.v9b_engine.resources import available_memory
    from .engine import Unified
    from .scoped_snapshot import baseline,save,restore,sha
    now=time.monotonic()
    row["stage"]="INVENTORY"
    before=inventory(VOLUME)
    require(len(before)==16 and shutil.disk_usage(root).free>=12*GIB,"immutable input and scratch")
    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"CPU budget")
    row["stage"]="PARENT"
    guard(6*GIB)
    model,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
    require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
        if isinstance(p,PeerBlockBank))==56 and sum(p.numel() for p in model.parameters())==73586059,"parent topology")
    guard(TOTAL*4+GIB)
    e=Unified(model,root,lr=.003,chunk=262144)
    try:
        require(len(e.opt.params)==520 and sum(p.numel() for p in e.opt.params.values())==TOTAL,"native topology")
        ref=baseline(e,MANIFEST)
        require("lm_head.weight" in e.opt.params and model.lm_head.weight is not model.embed.weight,"independent native head")
        row.update(actual_model=True,full_parameters=TOTAL,trainable_coefficients=model.lm_head.weight.numel(),threads=threads)
        # A larger generated pool is frozen; the bounded CPU pilot consumes 192 examples.
        pool_size,train=training_pool();dev=examples("development")
        from .internal_evaluation import build_tasks,compare
        replay=build_tasks(19122377,4)
        replay=[r for r in replay if r.split=="development"]
        row["generated_training_pool"]=pool_size
        require(not ({r.identity for r in train}&{r.identity for r in dev}),"split overlap")
        plan=sha([source,MANIFEST,tok.sha256(),SEED,[asdict(r) for r in train+dev],PHASE_STEPS,.003])
        dest=root/"best.snapshot"
        if phase=="train":
            row["stage"]="CACHE"
            e.switch("adaptive",["lm_head.weight"])
            started=time.monotonic()
            h,y=cache_features(model,tok,train,guard)
            dh,dy=cache_features(model,tok,dev,guard)
            rh,rp=replay_features(model,tok,replay,guard)
            row.update(train_rows=len(train),dev_rows=len(dev),replay_rows=len(replay),feature_cache_s=time.monotonic()-started)
            # Compare actual full-forward head gradient with cached gradient on a sentinel.
            row["stage"]="GRADIENT_PARITY"
            first=encode_rows(tok,train[:1],model.max_seq_len)[0]
            x=torch.tensor([first]);labels=x.clone();labels[:,:-3]=-100
            model.eval()
            actual=model(x,labels=labels)["ce_loss"]
            ag=torch.autograd.grad(actual,model.lm_head.weight)[0]
            cached=F.cross_entropy(model.lm_head(h[:1]).flatten(0,1),y[:1].flatten())
            cg=torch.autograd.grad(cached,model.lm_head.weight)[0]
            require(torch.allclose(actual,cached,atol=2e-4,rtol=2e-4) and torch.allclose(ag,cg,atol=2e-4,rtol=2e-4),"actual/cache gradient parity")
            del actual,ag,cached,cg
            row["gradient_parity"]=True
            row["stage"]="LEARNING"
            random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
            rng=random.Random(SEED);streams={"sampler":rng}
            base=cached_score(model,dev,dh,dy)
            row["dev_before"]=base;current=base
            best_correct=-1;best_loss=float("inf");best_pin=None;best_info=None
            history=[]
            for limit in PHASE_STEPS:
                policy=phase_policy(current if history else None)
                weights=[policy["skill_weights"][r.skill] for r in train]
                token_weight=torch.tensor([policy["answer_weight"],policy["end_weight"],1.])
                while e.steps<limit:
                    guard()
                    ids=rng.choices(range(len(train)),weights=weights,k=16)
                    hx,yy=h[ids],y[ids]
                    def objective(m):
                        z=m.lm_head(hx)
                        losses=F.cross_entropy(z.flatten(0,1),yy.flatten(),reduction="none").reshape(-1,3)
                        task_loss=(losses*token_weight).sum()/(len(ids)*token_weight.sum())
                        preservation=F.kl_div(m.lm_head(rh).log_softmax(-1),rp,reduction="batchmean")
                        return task_loss+.5*preservation
                    step=e.update(objective,gradient_ram_bytes=32*1024**2)
                    require(set(e.opt.count)=={"lm_head.weight"} and step["nonzero"]==1 and step["update"]["changed"]["lm_head.weight"],"actual scoped optimizer update")
                    row["optimizer_steps"]=e.steps
                current=cached_score(model,dev,dh,dy)
                history.append(dict(step=e.steps,policy=policy,dev=current));row["phases"]=history
                if (current["correct"],-current["loss"])>(best_correct,-best_loss):
                    path=root/f"stage-{limit}.snapshot"
                    pin=save(e,ref,MANIFEST,plan,e.steps,path,max_bytes=LIMIT,streams=streams)
                    best_correct,best_loss=current["correct"],current["loss"]
                    best_pin=pin;best_info=dict(path=path.name,pin=pin["sha256"],plan=plan,step=e.steps,
                        state=state(e,streams),eligible=choose_stage(base,current))
            row["stage"]="LOCAL_CHECKPOINT"
            require(best_pin is not None,"candidate snapshot")
            (root/"candidate.json").write_text(json.dumps(best_info,allow_nan=False))
            row.update(best_dev_correct=best_correct,best_dev_loss=best_loss,
                       checkpoint_bytes=best_pin["bytes"],best_step=best_info["step"],candidate_dev_eligible=best_info["eligible"])
        else:
            row["stage"]="COLD_EVALUATION"
            selected=json.loads((root/"candidate.json").read_text())
            require(selected["plan"]==plan,"frozen plan")
            # Challenge never participates in training, stage selection or repair.
            challenge=examples("challenge")
            require(not ({r.identity for r in challenge}&{r.identity for r in train+dev}),"challenge overlap")
            base,base_bits=greedy_score(model,tok,challenge,guard)
            row["challenge_before"]=base
            from .internal_eval_native import evaluate_model
            retention=[r for r in build_tasks(19122399,4) if r.split=="retention"]
            ra=evaluate_model(model,tok,retention,MANIFEST,guard)
            row["stage"]="RESTORE"
            streams={"sampler":random.Random(SEED)}
            cursor=restore(e,ref,MANIFEST,plan,root/selected["path"],selected["pin"],max_bytes=LIMIT,streams=streams)
            require(cursor==e.steps==selected["step"] and state(e,streams)==selected["state"],"exact cold restored optimizer/model")
            row["weights_moments_clocks_rng_exact"]=True
            row["stage"]="CANDIDATE_EVALUATION"
            result,bits=greedy_score(model,tok,challenge,guard)
            wins=sum(b and not a for a,b in zip(base_bits,bits,strict=True))
            losses=sum(a and not b for a,b in zip(base_bits,bits,strict=True))
            rb=evaluate_model(model,tok,retention,selected["pin"],guard)
            rr=compare(retention,ra,rb)
            row.update(challenge_after=result,challenge_wins=wins,challenge_regressions=losses,
                       retention=rr,
                       exploratory_eligible=selected["eligible"] and result["correct"]/result["tested"]>=.65 and wins>0 and losses==0
                            and rr["paired"]["overall"]["regressions"]==0 and rb["validation_ce"]["ce"]<=ra["validation_ce"]["ce"]+.05)
            # The simple Y/N task is a foundational diagnostic; no historical retention claim.
        require(inventory(VOLUME)==before,"immutable parent")
        row.update(parent_unchanged=True,status="COMPLETE",stage="COMPLETE",elapsed_s=time.monotonic()-now)
    finally:e.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("phase",choices=("train","challenge"));p.add_argument("source");p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=dict(status="HOLD",stage="PRIVATE",actual_model=False,optimizer_steps=0,
             remote_bytes_written=0,persistent_candidate=False,promotion_allowed=False,acceptance_opened=False)
    try:run(a.root,a.phase,a.source,a.deadline,row)
    except Exception as exc:row["status"]="HOLD_"+row["stage"]+"_"+type(exc).__name__
    finally:
        row["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        with (a.root/(a.phase+".json")).open("x") as f:json.dump(row,f,allow_nan=False,sort_keys=True)


if __name__=="__main__":main()

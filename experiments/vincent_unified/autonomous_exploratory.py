"""Bounded owner-directed actual-model learning; synthetic development only."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

SEED=191224
GIB=1024**3
TOTAL=617426443
LIMIT=16*1024**2
STEPS=6


def examples(seed=SEED):
    """Generate disjoint numerical tasks with exact deterministic oracles."""
    rng=random.Random(seed)
    rows={"train":[],"dev":[],"retention":[]}
    for part,base,count in (("train",20,6),("dev",100,4)):
        for i in range(count):
            entry=base+10*i+rng.randrange(1,8)
            side=1 if i%4<2 else -1
            fee=rng.randrange(1,4)
            pnl=(1 if i%2==0 else -1)*rng.randrange(1,4)
            exit_=entry+side*(pnl+fee)
            prompt=f"{'Long' if side==1 else 'Short'} entry {entry}, exit {exit_}, total fee {fee}. Net profit P or loss L? Reply P or L."
            rows[part].append((f"{part}:{i}",f"pnl:{side}:{entry}:{exit_}:{fee}",prompt,
                               "P" if side*(exit_-entry)-fee>0 else "L"))
    for i in range(4):
        a=200+i*10+rng.randrange(1,5)
        b=a+(-1 if i%2==0 else 1)*rng.randrange(1,6)
        rows["retention"].append((f"retention:{i}",f"greater:{a}:{b}",
                                  f"Is {a} greater than {b}? Reply Y or N.","Y" if a>b else "N"))
    return rows


def tokenize(tok):
    result={}
    for part,rows in examples().items():
        result[part]=[]
        for identity,semantic,prompt,answer in rows:
            r=tok.encode_chat([{"role":"user","content":prompt},{"role":"assistant","content":answer}],max_length=128)
            if not r or r["supervised_tokens"]!=3 or tok.decode(r["input_ids"][-3:-2])!=answer:
                raise ValueError("single-answer token contract")
            result[part].append(dict(id=identity,semantic=semantic,ids=r["input_ids"],labels=r["labels"]))
    return result


def eligible(before, after, retention_before, retention_after):
    """Exploratory selection: actual free-run answer gain, no retention loss."""
    return (after["answer_exact"]>before["answer_exact"] and
            after["loss"]<before["loss"] and
            after["generated_exact"]>=before["generated_exact"] and
            retention_after["answer_exact"]>=retention_before["answer_exact"] and
            retention_after["generated_exact"]>=retention_before["generated_exact"] and
            retention_after["loss"]<=retention_before["loss"]+.02)


def measure(e, rows, guard):
    import torch
    e.model.eval()
    loss=0.; count=correct=exact=answer=0
    with torch.inference_mode():
        for row in rows:
            guard()
            x=torch.tensor([row["ids"]],dtype=torch.long)
            y=torch.tensor([row["labels"]],dtype=torch.long)
            q=e.model(x,labels=y)
            m=y[:,1:]!=-100
            n=int(m.sum())
            v=float(q["loss"])
            if not math.isfinite(v):raise ValueError("nonfinite loss")
            count+=n;loss+=v*n
            correct+=int(((q["logits"][:,:-1].argmax(-1)==y[:,1:])&m).sum())
            del q
            k=next(i for i,v in enumerate(row["labels"]) if v!=-100)
            prefix=x[:,:k].clone()
            # Free greedy answer; after first mismatch exact equality is impossible.
            for i,target in enumerate(row["ids"][k:]):
                guard()
                token=int(e.model(prefix)["logits"][0,-1].argmax())
                if token!=target:break
                if i==0:answer+=1
                if i==len(row["ids"])-k-1:exact+=1
                prefix=torch.cat([prefix,torch.tensor([[token]],dtype=torch.long)],dim=1)
    return dict(loss=loss/count,teacher_forced_accuracy=correct/count,
                answer_exact=answer,generated_exact=exact,questions=len(rows))


def run(root, source, deadline, metrics):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    require(root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.geteuid()
            and not root.stat().st_mode&0o077 and root.resolve().is_relative_to(Path("/tmp")),"private scratch")
    from experiments.v9b_round7_pilot.runtime import preflight
    threads=preflight()
    require(threads==4,"CPU threads")
    import numpy as np
    import torch
    from bridge.private_v9b_bundle import PARENT,MANIFEST,inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import tensors,digest
    from experiments.vincent_unified.engine import Unified
    from experiments.vincent_unified.autonomous_native import bind_plan,_tensors
    from experiments.vincent_unified.scoped_snapshot import baseline,save,restore,rng_read,sha
    now=time.monotonic()
    metrics.update(threads=threads,stage="INVENTORY")
    before=inventory(VOLUME)
    require(len(before)==16 and shutil.disk_usage(root).free>=12*GIB,"immutable assets and scratch")
    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"live resource bound")
    def factory():
        guard(6*GIB)
        model,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
                if isinstance(p,PeerBlockBank))==56 and len(list(model.parameters()))==395 and
                sum(p.numel() for p in model.parameters())==73586059,"parent topology")
        guard(TOTAL*4+GIB)
        e=Unified(model,root,lr=.001,chunk=262144)
        require(len(e.opt.params)==520 and sum(p.numel() for p in e.opt.params.values())==TOTAL,"promoted topology")
        return e,tok
    def setup(e,rank):
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        e.expand(rank)
        active=[n for n in e.opt.params if n.startswith("unified_residual_0.")]
        require(len(active)==2,"residual scope")
        e.switch("adaptive",active)
        return active
    def state(e):
        return dict(weights=tensors(e.opt.params.items()),moments=tensors(e.opt.items()),
                    clocks=digest(e.opt.count),rng=sha(rng_read({})))
    arms=[]; reference=None; plan=None; rows=None
    # A first trained control diagnoses the next architecture hypothesis.
    for i in range(2):
        metrics["stage"]="ARM_"+str(i)
        rank=4 if i==0 else (8 if arms[0]["dev_after"]["loss"]<metrics["dev_before"]["loss"] else 16)
        e,tok=factory()
        try:
            ref=baseline(e,MANIFEST)
            if reference is None:
                reference=ref
                plan,rows=bind_plan(tokenize(tok),parent=MANIFEST,source=source,tokenizer=tok.sha256(),
                    seed=SEED,arms=[dict(rank=r,lr=.001) for r in (4,8,16)],steps=STEPS,
                    max_ticks=21,max_bytes=LIMIT,context=128,vocab=tok.vocab_size,
                    eos=tok.eos_token_id,generation_limit=3)
                metrics.update(actual_model=True,full_parameters=TOTAL,logical_tensors=520,
                               train_rows=len(rows["train"]),test_rows=len(rows["dev"]),
                               retention_rows=len(rows["retention"]))
                metrics["stage"]="BASELINE"
                metrics["dev_before"]=measure(e,rows["dev"],guard)
                metrics["retention_before"]=measure(e,rows["retention"],guard)
            else:
                require(reference==ref and tok.sha256()==plan["tokenizer"],"parent drift")
            metrics["stage"]="TRAIN_"+str(i)
            x,_=_tensors(rows["train"][0])
            e.model.eval()
            with torch.inference_mode():original=e.model(x)["logits"].clone()
            active=setup(e,rank)
            e.model.eval()
            with torch.inference_mode():require(torch.equal(original,e.model(x)["logits"]),"zero-init parity")
            del original
            losses=[]
            for j in range(STEPS):
                guard()
                x,y=_tensors(rows["train"][j])
                r=e.update(lambda m:m(x,labels=y)["loss"],gradient_ram_bytes=2**20)
                require(set(e.opt.count)==set(active) and all(v==j+1 for v in e.opt.count.values()),"scope clocks")
                require(any(r["update"]["changed"].values()) and r["nonzero"]>0,"actual update")
                losses.append(r["loss"]);metrics["optimizer_steps"]+=1
            dev=measure(e,rows["dev"],guard);ret=measure(e,rows["retention"],guard)
            arm_plan=sha([plan,rank])
            dest=root/f"arm-{i}.snapshot"
            pin=save(e,ref,MANIFEST,arm_plan,e.steps,dest,max_bytes=LIMIT)
            require(pin["stored_tensors"]==2 and pin["referenced_tensors"]==520,"scoped snapshot")
            out=dict(rank=rank,trainable_coefficients=sum(e.opt.params[n].numel() for n in active),
                optimizer_steps=e.steps,first_train_loss=losses[0],last_train_loss=losses[-1],
                dev_after=dev,retention_after=ret,checkpoint_bytes=pin["bytes"],
                eligible=eligible(metrics["dev_before"],dev,metrics["retention_before"],ret))
            arms.append(out);metrics["arms"]=arms
            # Keep trusted identities only in this private process.
            out["_pin"]=pin["sha256"];out["_state"]=state(e);out["_plan"]=arm_plan
        finally:
            e.close()
            del e
            gc.collect()
    selected=min(range(len(arms)),key=lambda i:(not arms[i]["eligible"],-arms[i]["dev_after"]["answer_exact"],arms[i]["dev_after"]["loss"]))
    chosen=arms[selected]
    metrics["stage"]="RECOVERY"
    e,tok=factory()
    try:
        ref=baseline(e,MANIFEST);require(ref==reference,"recovery parent")
        setup(e,chosen["rank"])
        cur=restore(e,ref,MANIFEST,chosen["_plan"],root/f"arm-{selected}.snapshot",chosen["_pin"],max_bytes=LIMIT)
        require(cur==e.steps==STEPS and state(e)==chosen["_state"],"exact restored state")
        metrics["weights_moments_clocks_rng_exact"]=True
    finally:
        e.close()
        del e
        gc.collect()
    for out in arms:
        for key in ("_pin","_state","_plan"):del out[key]
    metrics.update(parent_unchanged=inventory(VOLUME)==before,completed_candidates=len(arms),
                   checkpoint_bytes=chosen["checkpoint_bytes"],trainable_coefficients=chosen["trainable_coefficients"],
                   selected_rank=chosen["rank"],candidate_eligible=chosen["eligible"],
                   validation_loss_step0=metrics["dev_before"]["loss"],
                   validation_loss=chosen["dev_after"]["loss"],
                   training_helped_on_validation=chosen["eligible"],
                   dev_answer_before=metrics["dev_before"]["answer_exact"],
                   dev_answer_after=chosen["dev_after"]["answer_exact"],
                   retention_answer_before=metrics["retention_before"]["answer_exact"],
                   retention_answer_after=chosen["retention_after"]["answer_exact"],
                   elapsed_s=time.monotonic()-now,stage="COMPLETE")
    require(metrics["parent_unchanged"],"immutable parent")


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("source");p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=dict(actual_model=False,optimizer_steps=0,remote_bytes_written=0,persistent_candidate=False,
             scientific_admission=False,acceptance_opened=False,synthetic_development_only=True,
             promotion_allowed=False,stage="PREFLIGHT")
    try:
        run(a.root,a.source,a.deadline,row)
        status="EXPLORATORY_ACTUAL_LEARNING_COMPLETE"
    except Exception as exc:
        status="EXPLORATORY_ACTUAL_LEARNING_HOLD_"+row["stage"]+"_"+type(exc).__name__
    finally:
        for arm in row.get("arms",[]):
            for key in ("_pin","_state","_plan"):arm.pop(key,None)
        row.update(status=status,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with (a.root/"result.json").open("x") as f:json.dump(row,f,allow_nan=False,sort_keys=True)


if __name__=="__main__":main()

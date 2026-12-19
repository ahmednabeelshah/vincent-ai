"""Continue the prior completed rank-4 control without repeating its updates.

Every candidate and cold recovery runs in a separate fresh process. Two
hypotheses: residual capacity, and answer-only rather than delimiter CE.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import time

from .autonomous_exploratory import SEED,GIB,TOTAL,LIMIT,STEPS,tokenize,eligible,measure

BASE_DEV=5.315851211547852
BASE_RET=5.078586578369141


def candidate_spec(phase):
    return {"capacity":(8,False),"answer":(4,True)}[phase]


def loss_labels(y, answer_only):
    if not answer_only:return y
    z=y.clone()
    z[:,-2:]=-100
    return z


def main_run(root,phase,source,deadline,row):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    require(root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.geteuid()
            and not root.stat().st_mode&0o077 and root.resolve().is_relative_to(Path("/tmp")),"private scratch")
    from experiments.v9b_round7_pilot.runtime import preflight
    row["stage"]="CPU_PREFLIGHT"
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
    row.update(threads=threads,stage="INVENTORY")
    before=inventory(VOLUME)
    require(len(before)==16 and shutil.disk_usage(root).free>=12*GIB,"immutable assets and scratch")
    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"live resource bound")
    row["stage"]="RESTORE_MEMORY"
    guard(6*GIB)
    row["stage"]="RESTORE_PARENT"
    model,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
    require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
            if isinstance(p,PeerBlockBank))==56 and len(list(model.parameters()))==395 and
            sum(p.numel() for p in model.parameters())==73586059,"parent topology")
    row["stage"]="CONVERSION_MEMORY"
    guard(TOTAL*4+GIB)
    row["stage"]="CONVERSION"
    e=Unified(model,root,lr=.001,chunk=262144)
    try:
        require(len(e.opt.params)==520 and sum(p.numel() for p in e.opt.params.values())==TOTAL,"promoted topology")
        row.update(actual_model=True,full_parameters=TOTAL,logical_tensors=520,stage="REFERENCE")
        ref=baseline(e,MANIFEST)
        plan,rows=bind_plan(tokenize(tok),parent=MANIFEST,source=source,tokenizer=tok.sha256(),
            seed=SEED,arms=[dict(rank=r,lr=.001) for r in (4,8,16)],steps=STEPS,
            max_ticks=21,max_bytes=LIMIT,context=128,vocab=tok.vocab_size,
            eos=tok.eos_token_id,generation_limit=3)
        row.update(train_rows=len(rows["train"]),test_rows=len(rows["dev"]),retention_rows=len(rows["retention"]))
        def setup(rank):
            random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
            e.expand(rank)
            active=[n for n in e.opt.params if n.startswith("unified_residual_0.")]
            require(len(active)==2,"residual scope")
            e.switch("adaptive",active)
            return active
        def state():
            return dict(weights=tensors(e.opt.params.items()),moments=tensors(e.opt.items()),
                        clocks=digest(e.opt.count),rng=sha(rng_read({})))
        if phase=="recover":
            row["stage"]="RECOVERY_REFERENCE"
            chosen=json.loads((root/"choice.json").read_text())
            key=chosen["phase"]
            require(key in ("capacity","answer"),"selected candidate identifier")
            private_ref=json.loads((root/(key+".private.json")).read_text())
            rank,answer_only=candidate_spec(key)
            require(private_ref["parent"]==sha(ref) and private_ref["plan"]==sha([plan,key,rank,answer_only]),"recovery parent/plan")
            setup(rank)
            row["stage"]="RECOVERY_SNAPSHOT"
            cur=restore(e,ref,MANIFEST,private_ref["plan"],root/(key+".snapshot"),
                         private_ref["pin"],max_bytes=LIMIT)
            require(cur==e.steps==STEPS and state()==private_ref["state"],"exact restored state")
            row.update(weights_moments_clocks_rng_exact=True,trainable_coefficients=2*rank*e.model.d_model,
                       checkpoint_bytes=(root/(key+".snapshot")).stat().st_size)
        else:
            rank,answer_only=candidate_spec(phase)
            row["stage"]="MATCHED_BASELINE"
            dev0=measure(e,rows["dev"],guard);ret0=measure(e,rows["retention"],guard)
            require(abs(dev0["loss"]-BASE_DEV)<1e-5 and abs(ret0["loss"]-BASE_RET)<1e-5
                    and dev0["answer_exact"]==dev0["generated_exact"]==ret0["answer_exact"]==ret0["generated_exact"]==0,
                    "previous fixed baseline parity")
            row.update(dev_before=dev0,retention_before=ret0,baseline_matches_prior=True,
                       rank=rank,answer_only_objective=answer_only,stage="ZERO_INIT")
            x,_=_tensors(rows["train"][0])
            e.model.eval()
            with torch.inference_mode():original=e.model(x)["logits"].clone()
            active=setup(rank)
            e.model.eval()
            with torch.inference_mode():require(torch.equal(original,e.model(x)["logits"]),"zero-init parity")
            del original
            row["stage"]="TRAIN"
            losses=[]
            for j in range(STEPS):
                guard()
                x,y=_tensors(rows["train"][j]);y=loss_labels(y,answer_only)
                r=e.update(lambda m:m(x,labels=y)["loss"],gradient_ram_bytes=2**20)
                require(set(e.opt.count)==set(active) and all(v==j+1 for v in e.opt.count.values()),"scope clocks")
                require(any(r["update"]["changed"].values()) and r["nonzero"]>0,"actual update")
                losses.append(r["loss"]);row["optimizer_steps"]+=1
            row["stage"]="EVALUATE"
            dev=measure(e,rows["dev"],guard);ret=measure(e,rows["retention"],guard)
            row.update(dev_after=dev,retention_after=ret,first_train_loss=losses[0],last_train_loss=losses[-1],
                       eligible=eligible(dev0,dev,ret0,ret),trainable_coefficients=sum(e.opt.params[n].numel() for n in active))
            row["stage"]="SNAPSHOT"
            arm_plan=sha([plan,phase,rank,answer_only]);dest=root/(phase+".snapshot")
            pin=save(e,ref,MANIFEST,arm_plan,e.steps,dest,max_bytes=LIMIT)
            require(pin["stored_tensors"]==2 and pin["referenced_tensors"]==520,"scoped snapshot")
            row["checkpoint_bytes"]=pin["bytes"]
            with (root/(phase+".private.json")).open("x") as f:
                json.dump(dict(pin=pin["sha256"],plan=arm_plan,state=state(),parent=sha(ref)),f,allow_nan=False)
        row["stage"]="PARENT_READBACK"
        row["parent_unchanged"]=inventory(VOLUME)==before
        require(row["parent_unchanged"],"immutable parent")
        row.update(elapsed_s=time.monotonic()-now,stage="COMPLETE",status="COMPLETE")
    finally:e.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("capacity","answer","recover"));p.add_argument("source");p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=dict(phase=a.phase,actual_model=False,optimizer_steps=0,remote_bytes_written=0,persistent_candidate=False,
             scientific_admission=False,acceptance_opened=False,synthetic_development_only=True,promotion_allowed=False,stage="PRIVATE")
    try:main_run(a.root,a.phase,a.source,a.deadline,row)
    except Exception as exc:row["status"]="HOLD_"+row["stage"]+"_"+type(exc).__name__
    finally:
        row["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        with (a.root/(a.phase+".json")).open("x") as f:json.dump(row,f,allow_nan=False,sort_keys=True)


if __name__=="__main__":main()

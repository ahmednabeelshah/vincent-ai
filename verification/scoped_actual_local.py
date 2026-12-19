"""Fresh-process exact next-step continuation on the real native topology.
Synthetic token stress only. No private training dataset, acceptance or export.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import time

SEED=191223
GIB=1024**3
TOTAL=617426443
LIMIT=16*1024**2


def run(root,phase,source,deadline):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    require(root.is_dir() and not root.is_symlink() and root.stat().st_uid==os.geteuid()
        and not root.stat().st_mode&0o077 and root.resolve().is_relative_to(Path("/tmp")),"private scratch")
    from experiments.v9b_round7_pilot.runtime import preflight
    threads=preflight()
    require(threads==4,"CPU threads")
    import random
    import numpy as np
    import torch
    from bridge.private_v9b_bundle import PARENT,MANIFEST,inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import stress,tensors,digest
    from experiments.vincent_unified.engine import Unified
    from experiments.vincent_unified.scoped_snapshot import baseline,save,restore,rng_read,sha

    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"live resource bound")
    now=time.monotonic()
    before=inventory(VOLUME)
    require(len(before)==16,"immutable asset inventory")
    require(shutil.disk_usage(root).free>=12*GIB,"scratch envelope")
    guard(6*GIB)
    model,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
    require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
           if isinstance(p,PeerBlockBank))==56 and len(list(model.parameters()))==395 and
           sum(p.numel() for p in model.parameters())==73586059,"parent topology")
    guard(TOTAL*4+GIB)
    e=Unified(model,root,lr=3e-4,chunk=262144)
    metrics=dict(actual_model=True,optimizer_steps=0,full_parameters=TOTAL,logical_tensors=520,
                 synthetic_stress_only=True,scientific_admission=False,acceptance_opened=False,
                 remote_bytes_written=0,persistent_candidate=False,threads=threads)
    try:
        require(len(e.opt.params)==520 and sum(p.numel() for p in e.opt.params.values())==TOTAL,
                "promoted native topology")
        ref=baseline(e,MANIFEST)
        plan=digest(["scoped-actual-continuation-v1",source,MANIFEST,tok.sha256(),SEED,4,1,12])
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        streams={"sampler":random.Random(SEED+1),"data":np.random.default_rng(SEED+2),
                 "cpu":torch.Generator().manual_seed(SEED+3)}
        e.expand(4)
        active=[n for n in e.opt.params if n.startswith("unified_residual_0.")]
        require(len(active)==2,"adapter topology")
        e.switch("adaptive",active)
        metrics["trainable_coefficients"]=sum(e.opt.params[n].numel() for n in active)
        def state():
            return dict(weights=tensors(e.opt.params.items()),moments=tensors(e.opt.items()),
                        clocks=digest(e.opt.count),rng=sha(rng_read(streams)))
        def step():
            guard()
            k=(random.randrange(10000)+int(np.random.randint(10000))+int(torch.randint(10000,(1,)).item())+
               streams["sampler"].randrange(10000)+int(streams["data"].integers(10000))+
               int(torch.randint(10000,(1,),generator=streams["cpu"]).item()))
            x,y=stress(1,12,k)
            r=e.update(lambda m:m(x,labels=y)["loss"],gradient_ram_bytes=2**20)
            metrics["optimizer_steps"]+=1
            require(set(e.opt.count)==set(active),"adapter clocks")
            return dict(loss=r["loss"],raw=digest(r["raw"]),update=digest(r["update"]),seed=k)
        dest=root/"scoped.snapshot"
        private_receipt=root/"private-reference.json"
        if phase=="reference":
            step()
            cut=state()
            pin=save(e,ref,MANIFEST,plan,1,dest,max_bytes=LIMIT,streams=streams)
            require(pin["stored_tensors"]==2 and pin["referenced_tensors"]==520,"incomplete scope")
            output=step()
            evidence=dict(before=cut,next=output,after=state(),pin=pin["sha256"],plan=plan)
            with private_receipt.open("x") as f: json.dump(evidence,f,sort_keys=True,allow_nan=False)
            metrics.update(checkpoint_bytes=pin["bytes"],stored_tensors=pin["stored_tensors"],
                           referenced_tensors=pin["referenced_tensors"])
        else:
            require(private_receipt.stat().st_size<1024**2,"reference size")
            prior=json.loads(private_receipt.read_text())
            require(prior["plan"]==plan,"plan")
            cursor=restore(e,ref,MANIFEST,plan,dest,prior["pin"],max_bytes=LIMIT,streams=streams)
            s=state();require(cursor==e.steps==1,"cursor")
            for k in ("weights","moments","clocks","rng"):
                metrics[k+"_exact"]=s[k]==prior["before"][k]
                require(metrics[k+"_exact"],"restored "+k)
            metrics["next_update_exact"]=step()==prior["next"]
            metrics["continued_state_exact"]=state()==prior["after"]
            require(metrics["next_update_exact"] and metrics["continued_state_exact"],"exact continuation")
            metrics["checkpoint_bytes"]=dest.stat().st_size
        metrics["parent_unchanged"]=inventory(VOLUME)==before
        require(metrics["parent_unchanged"],"immutable parent")
    finally:
        e.close()
    metrics["elapsed_s"]=time.monotonic()-now
    metrics["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("phase",choices=("reference","restore"))
    p.add_argument("source");p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=run(a.root,a.phase,a.source,a.deadline)
    with (a.root/(a.phase+".json")).open("x") as f:json.dump(row,f,allow_nan=False,sort_keys=True)


if __name__=="__main__":main()

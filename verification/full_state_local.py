"""Actual full-network local continuation probe; PRIVATE CPU only.

Two process-isolated engines, no remote storage, public runner, private dataset,
acceptance, candidate export, automatic promotion or paid compute. The
synthetic token stress objective tests actual native weight/optimizer numerical
continuation; it is not intelligence acquisition or generalized accuracy.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import time

SEED=261218
GIB=1024**3
TOTAL=617426443
STATE_BYTES=12*TOTAL


def write_receipt(root,phase,doc):
    dst=root/(phase+".json");tmp=root/(phase+".tmp")
    with tmp.open("x") as f:
        json.dump(doc,f,sort_keys=True,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,dst)


def run(root,phase,source_binding,deadline,report):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    require(root.is_dir() and not root.is_symlink() and not root.stat().st_mode & 0o077
            and root.stat().st_uid==os.geteuid()
            and root.resolve().is_relative_to(Path("/tmp").resolve()),"private scratch")
    from experiments.v9b_round7_pilot.runtime import preflight
    report["threads"]=preflight()
    require(report["threads"]==4,"four CPU threads")
    import random
    import numpy as np
    import torch
    from bridge.private_v9b_bundle import PARENT,MANIFEST,inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import stress,tensors,digest
    from experiments.v9b_engine.checkpoint import Journal
    from experiments.vincent_unified.engine import Unified
    from experiments.vincent_unified.native_journal import JournalTrainer
    from experiments.vincent_unified.segmented_journal import SegmentedTrainer
    from experiments.vincent_unified import rng_custody as rng

    def guard(min_ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=min_ram,"live resource bound")
    before=inventory(VOLUME)
    require(len(before)==16,"immutable original inventory")
    engine=None
    try:
        report["stage"]="RESOURCE_ADMISSION"
        report["available_ram_initial"]=available_memory()
        report["scratch_free_initial"]=shutil.disk_usage(root).free
        require(report["scratch_free_initial"]>=(24 if phase=="reference" else 12)*GIB,
                "full local scratch bound")
        guard(6*GIB)
        report["stage"]="RESTORE_PARENT"
        m,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers()
             if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395
             and sum(p.numel() for p in m.parameters())==73586059,"native parent topology")
        report["actual_model"]=True
        report["stage"]="PROMOTE_DISPOSABLE"
        guard(TOTAL*4+GIB)
        engine=Unified(m,root,lr=3e-4,chunk=262144)
        require(len(engine.opt.params)==520 and sum(p.numel() for p in engine.opt.params.values())==TOTAL
              and all(p.dtype==torch.float32 for p in engine.opt.params.values()),"full FP32 topology")
        report["full_parameters"]=TOTAL;report["logical_tensors"]=520
        guard(2*GIB)
        schedule=[("full",())]
        trainer=JournalTrainer(engine,schedule)
        training_contract=digest(["full-local-continuation-v1",SEED,"stress",1,12,2,tok.sha256()])
        original=trainer.binding(parent=MANIFEST,curriculum=training_contract,
                                 source=source_binding,seed=SEED)
        segmented=SegmentedTrainer(trainer,segment_elements=1<<20)
        binding=segmented.binding(original)
        report["segments"]=len(segmented.parts);report["binding"]=binding
        require(len(engine.active)==520,"full scope")
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        streams={"sampler":random.Random(SEED+1),"data":np.random.default_rng(SEED+2),
                 "cpu":torch.Generator(device="cpu").manual_seed(SEED+3)}
        draws=[]
        def objective(model):
            # Exercise global and independent RNG streams and cursor on every
            # actual full-model update. No externally sourced/acceptance data.
            k=(random.randrange(10000)+int(np.random.randint(10000))+
               int(torch.randint(10000,(1,)).item())+streams["sampler"].randrange(10000)+
               int(streams["data"].integers(10000))+
               int(torch.randint(10000,(1,),generator=streams["cpu"]).item()))
            draws.append(k)
            x,y=stress(1,12,k)
            return model(x,labels=y)["loss"]
        def state():
            return dict(weights=tensors(engine.opt.params.items()),moments=tensors(engine.opt.items()),
                        counts=digest(engine.opt.count),rng=digest(rng.capture(streams)))
        def step():
            guard()
            r=trainer.update(objective)
            report["optimizer_steps"]+=1
            require(set(engine.opt.count)==set(engine.opt.params)
                 and set(engine.opt.count.values())=={trainer.completed},"full optimizer clocks")
            # Digest private tensor evidence locally only. Do not print it.
            return dict(loss=r["loss"],raw=digest(r["raw"]),update=digest(r["update"]),
                        input_seed=draws[-1],active=len(engine.opt.count))
        with Journal(root/"generation",binding) as log:
            if phase=="reference":
                report["stage"]="STEP_ONE"
                require(rng.recover(segmented,log,streams) is None,"unexpected generation")
                t=time.monotonic();first=step();report["first_step_s"]=time.monotonic()-t
                require(first["active"]==520,"full update")
                report["stage"]="SEGMENTED_SAVE"
                guard();t=time.monotonic()
                p=rng.save(segmented,log,{"cursor":1,"contract":training_contract},streams)
                doc=log.verify(segmented,p)
                report["save_seconds"]=time.monotonic()-t
                report["checkpoint_bytes"]=sum(row[0] for row in doc["files"].values())
                report["checkpoint_shards"]=len(doc["files"])
                require(report["checkpoint_bytes"]>=STATE_BYTES,"incomplete full-state payload")
                cut=state()
                report["stage"]="REFERENCE_NEXT_UPDATE"
                t=time.monotonic();second=step();report["reference_next_s"]=time.monotonic()-t
                report["private_comparison"]=dict(cut=cut,next=second,end=state())
            else:
                report["stage"]="FRESH_RESTORE"
                expected=json.loads((root/"reference.json").read_text())
                require(expected.get("status")=="FULL_LOCAL_REFERENCE_COMPLETE"
                        and expected["binding"]==binding,"reference phase identity")
                t=time.monotonic()
                user=rng.recover(segmented,log,streams)
                report["restore_seconds"]=time.monotonic()-t
                require(user=={"cursor":1,"contract":training_contract}
                        and trainer.completed==1 and len(engine.opt.count)==520
                        and set(engine.opt.count.values())=={1},"cursor/clocks")
                report["stage"]="CUT_VERIFY"
                got=state();want=expected["private_comparison"]
                for key in ("weights","moments","counts","rng"):
                    report[key+"_exact"]=got[key]==want["cut"][key]
                require(all(report[key+"_exact"] for key in ("weights","moments","counts","rng")),
                        "restored full state mismatch")
                report["stage"]="RESTORED_NEXT_UPDATE"
                t=time.monotonic();next_step=step();report["restored_next_s"]=time.monotonic()-t
                report["next_update_exact"]=next_step==want["next"]
                report["continued_state_exact"]=state()==want["end"]
                require(report["next_update_exact"] and report["continued_state_exact"],
                        "full next update mismatch")
        report["stage"]="COMPLETE"
        return "FULL_LOCAL_REFERENCE_COMPLETE" if phase=="reference" else "FULL_LOCAL_CONTINUATION_COMPLETE"
    finally:
        if engine is not None:engine.close()
        report["parent_unchanged"]=inventory(VOLUME)==before
        require(report["parent_unchanged"],"immutable parent changed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("phase",choices=("reference","restore"))
    p.add_argument("source_binding");p.add_argument("deadline",type=float)
    a=p.parse_args();start=time.monotonic()
    report=dict(actual_model=False,optimizer_steps=0,stage="PRIVATE_BOUNDARY",
        persistent_candidate=False,acceptance_opened=False,remote_bytes_written=0)
    # Do not write even a rejection receipt outside private admitted scratch.
    if (os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public"
        or not a.root.resolve().is_relative_to(Path("/tmp").resolve()) or
        not a.root.is_dir() or a.root.is_symlink() or a.root.stat().st_mode & 0o077):
        raise SystemExit(1)
    try:
        report["status"]=run(a.root,a.phase,a.source_binding,a.deadline,report)
    except Exception as exc:
        report["status"]="FULL_LOCAL_HOLD_"+report["stage"]+"_"+type(exc).__name__
    report.update(elapsed_s=time.monotonic()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write_receipt(a.root,a.phase,report)


if __name__=="__main__":main()

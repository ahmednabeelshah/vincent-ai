"""Private native checkpoint evaluation. GPU, training and publication are absent."""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

from .internal_evaluation import DECODE, build_tasks, compare, groups, score_outputs

GIB=1024**3
TOTAL=617426443


def evaluate_model(model, tok, tasks, model_sha256, guard):
    """Reusable adapter for native-compatible model/architecture implementations."""
    import torch
    from torch.nn.functional import cross_entropy
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy

    model.eval()
    device=next(model.parameters()).device
    if device.type!="cpu":raise ValueError("CPU only")
    with torch.inference_mode():
        outputs=batch_greedy(model,tok,[t.prompt for t in tasks],
            max_new_tokens=DECODE["max_new_tokens"],batch_size=DECODE["batch_size"],progress_check=guard)
        stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
        special=set(tok.special_to_id.values())
        rows=[]
        for task,out in zip(tasks,outputs,strict=True):
            ids=out["generated_ids"]
            terminated=bool(ids) and ids[-1] in stop and not any(t in special for t in ids[:-1])
            rows.append(dict(id=task.id,text=out["generated_text"],terminated=terminated))
        total=0.;count=0
        for task in tasks:
            guard()
            row=tok.encode_chat([{"role":"user","content":task.prompt},{"role":"assistant","content":task.answer}],
                                max_length=model.max_seq_len)
            if not row:raise ValueError("complete evaluation exceeds model context")
            x=torch.tensor([row["input_ids"]],dtype=torch.long,device=device)
            y=torch.tensor([row["labels"]],dtype=torch.long,device=device)
            logits=model(x)["logits"][:,:-1]
            n=int((y[:,1:]!=-100).sum())
            loss=float(cross_entropy(logits.reshape(-1,logits.shape[-1]),y[:,1:].reshape(-1),reduction="sum"))
            if n<1 or not math.isfinite(loss):raise ValueError("invalid evaluation CE")
            total+=loss;count+=n
    return score_outputs(tasks,rows,model_sha256=model_sha256,
                         ce=dict(ce=total/count,supervised_tokens=count))


def _private_candidate(path, volume):
    p=Path(path)
    if not p.is_absolute() or not p.resolve().is_relative_to(volume.resolve()) or any(x.is_symlink() for x in (p,*p.parents) if x==volume or volume in x.parents):
        raise ValueError("candidate must be an admitted private volume path")
    return p


def child(root, config, phase, deadline, receipt):
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    root=Path(root)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink() and
            root.resolve().is_relative_to(Path("/tmp")) and root.stat().st_uid==os.geteuid() and
            not root.stat().st_mode&0o077,"private scratch")
    receipt["stage"]="PREFLIGHT"
    from experiments.v9b_round7_pilot.runtime import preflight
    threads=preflight()
    require(threads==4,"locked CPU thread count")
    import torch
    from bridge.private_v9b_bundle import PARENT,MANIFEST,inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint
    from experiments.v9b_engine.resources import available_memory
    from .engine import Unified
    from .scoped_snapshot import baseline,restore
    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"resource envelope")
    receipt["stage"]="INVENTORY"
    before=inventory(VOLUME)
    require(len(before)==16 and shutil.disk_usage(root).free>=12*GIB,"immutable inventory and scratch")
    tasks=build_tasks(config["seed"],config["per_skill"])
    kind=config["kind"] if phase=="candidate" else "parent"
    model_pin=MANIFEST if kind=="parent" else config["sha256"]
    source=VOLUME/PARENT if kind in ("parent","scoped") else _private_candidate(config["path"],VOLUME)
    receipt["stage"]="LOAD"
    guard(6*GIB)
    if kind=="expanded":
        verified_checkpoint(source,model_pin)
    model,tok,_=restore_expanded_checkpoint(source)
    engine=None
    try:
        if kind in ("parent","scoped"):
            require(len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers()
                if isinstance(p,PeerBlockBank))==56 and sum(p.numel() for p in model.parameters())==73586059,"parent topology")
            receipt["stage"]="CONVERSION"
            guard(TOTAL*4+GIB)
            engine=Unified(model,root,lr=config.get("lr",.001),chunk=262144)
            require(len(engine.opt.params)==520 and sum(p.numel() for p in engine.opt.params.values())==TOTAL,"native promoted topology")
            if kind=="scoped":
                ref=baseline(engine,MANIFEST)
                for rank in config["ranks"]:engine.expand(rank)
                receipt["stage"]="RESTORE_CANDIDATE"
                candidate=_private_candidate(config["path"],VOLUME)
                restore(engine,ref,MANIFEST,config["plan_sha256"],candidate,model_pin,max_bytes=config["max_bytes"])
        receipt["stage"]="EVALUATION"
        score=evaluate_model(model,tok,tasks,model_pin,guard)
        require(inventory(VOLUME)==before,"parent or input changed")
        receipt.update(status="COMPLETE",stage="COMPLETE",parent_unchanged=True,
                       full_parameters=sum(p.numel() for p in model.parameters()),
                       tokenizer_sha256=tok.sha256(),threads=threads,score=score)
    finally:
        if engine is not None:engine.close()


def run_private(config, max_seconds=1500):
    """Freeze the panel once, evaluate each model in its own fresh process."""
    from experiments.v9b_round7_pilot.admit import private
    private()
    tasks=build_tasks(config["seed"],config["per_skill"])
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="vincent-internal-evaluation-",dir="/tmp") as tmp:
        root=Path(tmp)
        (root/"config.json").write_text(json.dumps(config,allow_nan=False))
        results={}
        for phase in ("baseline","candidate") if config["kind"]!="parent" else ("baseline",):
            subprocess.run([sys.executable,"-m","experiments.vincent_unified.internal_eval_native","--child",str(root),phase,str(start+max_seconds)],
                           check=True,timeout=max(1,start+max_seconds-time.monotonic()),
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            r=json.loads((root/(phase+".json")).read_text())
            if r["status"]!="COMPLETE":
                return dict(status="HOLD",phase=phase,child_status=r["status"],stage=r["stage"],
                            actual_model=False,optimizer_steps=0,promotion_allowed=False)
            results[phase]=r
        a=results["baseline"]
        summary=dict(status="COMPLETE",actual_model=True,source_kind="synthetic_development",
                     optimizer_steps=0,parent_unchanged=True,full_parameters=a["full_parameters"],
                     panel_sha256=a["score"]["panel_sha256"],decode=a["score"]["decode"],
                     baseline=groups(a["score"]["rows"]),baseline_ce=a["score"]["validation_ce"],
                     elapsed_s=time.monotonic()-start,promotion_allowed=False,
                     acceptance_opened=False,remote_bytes_written=0)
        if "candidate" in results:
            b=results["candidate"]
            if a["tokenizer_sha256"]!=b["tokenizer_sha256"]:
                # Token-level loss is not comparable across different tokenizers.
                a["score"]["validation_ce"]=None;b["score"]["validation_ce"]=None
                summary["baseline_ce"]=None
            summary.update(comparison=compare(tasks,a["score"],b["score"]),
                           candidate_parameters=b["full_parameters"],
                           tokenizer_matched=a["tokenizer_sha256"]==b["tokenizer_sha256"])
        return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=("parent","scoped","expanded"),default="parent")
    p.add_argument("--path");p.add_argument("--sha256");p.add_argument("--plan-sha256")
    p.add_argument("--ranks",type=int,nargs="*",default=[]);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--max-bytes",type=int,default=16*1024**2)
    p.add_argument("--seed",type=int);p.add_argument("--per-skill",type=int,default=6)
    p.add_argument("--child",nargs=3,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.child:
        root,phase,deadline=a.child;root=Path(root)
        r=dict(status="HOLD",stage="CONFIG")
        try:child(root,json.loads((root/"config.json").read_text()),phase,float(deadline),r)
        except Exception as exc:r["status"]="HOLD_"+r["stage"]+"_"+type(exc).__name__
        with (root/(phase+".json")).open("x") as f:json.dump(r,f,allow_nan=False)
        return
    if a.kind!="parent" and (not a.path or not a.sha256):p.error("candidate requires private path and trusted SHA256")
    if a.kind=="scoped" and not a.plan_sha256:p.error("scoped candidate requires plan SHA256 and matching rank/LR options")
    config=vars(a);config.pop("child")
    config["seed"]=a.seed if a.seed is not None else secrets.randbits(128)
    print(json.dumps(run_private(config),sort_keys=True,allow_nan=False))


if __name__=="__main__":main()

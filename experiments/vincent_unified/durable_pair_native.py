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

from .durable_pair_design import paired_rows, pair_indices, diagnostics, choose_policy, eligible, next_research, margin_loss, STEPS, SEED
from .supervised_native import encode_rows, cache_features, replay_features, state

GIB=1024**3
TOTAL=617426443
LIMIT=128*1024**2


def cached_score(model,rows,h,y,y_id,n_id):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        z=model.lm_head(h)
        p=z.argmax(-1)
        pred=["Y" if q==y_id else "N" if q==n_id else "OTHER" for q in p[:,0].tolist()]
        # End prediction at gold answer context is valid only if the first answer is correct.
        complete=((p[:,0]==y[:,0])&(p[:,1]==y[:,1])).tolist()
        binary=["Y" if q else "N" for q in (z[:,0,y_id]>z[:,0,n_id]).tolist()]
        out=diagnostics(rows,pred,complete,binary)
        out["loss"]=float(F.cross_entropy(z.flatten(0,1),y.flatten()))
    return out


def greedy_score(model,tok,rows,guard,y_id,n_id):
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    outputs=batch_greedy(model,tok,[r.prompt for r in rows],max_new_tokens=3,batch_size=4,progress_check=guard)
    end={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    pred=[];complete=[]
    for r,o in zip(rows,outputs,strict=True):
        ids=o["generated_ids"]
        p="Y" if ids and ids[0]==y_id else "N" if ids and ids[0]==n_id else "OTHER"
        pred.append(p);complete.append(p==r.answer and len(ids)==2 and ids[1] in end)
    return diagnostics(rows,pred,complete),complete


def feature_diagnostics(rows,h):
    import torch
    pairs=pair_indices(rows)
    left=h[[i for i,j in pairs],0];right=h[[j for i,j in pairs],0]
    diff=(left-right).norm(dim=-1)
    scale=.5*(left.norm(dim=-1)+right.norm(dim=-1)).clamp_min(1e-12)
    return dict(mean_relative_pair_distance=float((diff/scale).mean()),
                identical_pairs=int((diff==0).sum()),pairs=len(pairs))


def run(root,phase,source,deadline,row):
    from scripts.vincent_private_custody import DirectoryStore,PRIVATE_VOLUME,write_exclusive
    from scripts.vincent_native_bridge import canonical,digest
    grant=json.loads((root/"storage-grant.json").read_text())
    require_grant=(grant.get("source_binding")==source and grant.get("kind")=="native-durable-pairs-v1"
                   and type(grant.get("expires")) is int and int(time.time())<grant["expires"])
    if not require_grant:raise ValueError("private storage grant")
    store=DirectoryStore(PRIVATE_VOLUME,grant=grant)
    def progress(plan,step):return store.root/f"progress-{plan}-{step:04d}.json"
    def read_progress(plan):
        last=None
        gap=False
        for limit in STEPS:
            p=progress(plan,limit)
            if not p.exists():gap=True;continue
            if gap:raise ValueError("progress gap")
            raw=p.read_bytes()
            if len(raw)>512*1024:raise ValueError("progress size")
            doc=json.loads(raw)
            if canonical(doc)!=raw or doc["plan"]!=plan or doc["step"]!=limit:raise ValueError("progress binding")
            if store.manifest(doc["checkpoint"])["step"]!=limit:raise ValueError("progress cursor")
            last=doc
        return last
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
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        e.expand(16)
        active=[n for n in e.opt.params if n=="lm_head.weight" or n.startswith("unified_residual_0.")]
        require(len(active)==3,"adapter/head scope")
        row.update(actual_model=True,full_parameters=TOTAL,trainable_coefficients=sum(e.opt.params[n].numel() for n in active),threads=threads)
        # The complete bounded paired training set contains 192 examples.
        train=paired_rows("train");dev=paired_rows("development")
        y_ids,n_ids=tok.encode("Y"),tok.encode("N")
        require(len(y_ids)==len(n_ids)==1 and y_ids!=n_ids,"answer token identity")
        y_id,n_id=y_ids[0],n_ids[0]
        from .internal_evaluation import build_tasks,compare
        replay=build_tasks(19122923,4)
        replay=[r for r in replay if r.split=="development"]
        row["generated_training_pool"]=len(train)
        require(not ({r.identity for r in train}&{r.identity for r in dev}) and not ({r.pair for r in train}&{r.pair for r in dev}),"split overlap")
        plan=sha([source,MANIFEST,tok.sha256(),SEED,[asdict(r) for r in train+dev],STEPS,.003])
        if phase=="train":
            row["stage"]="CACHE"
            e.switch("adaptive",active)
            started=time.monotonic()
            h,y=cache_features(model,tok,train,guard)
            dh,dy=cache_features(model,tok,dev,guard)
            rh,rp=replay_features(model,tok,replay,guard)
            row.update(train_rows=len(train),dev_rows=len(dev),replay_rows=len(replay),feature_cache_s=time.monotonic()-started)
            row["train_features"]=feature_diagnostics(train,h)
            row["dev_features"]=feature_diagnostics(dev,dh)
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
            base=cached_score(model,dev,dh,dy,y_id,n_id)
            row["dev_before"]=base;current=base
            best_key=(-1,-1,-float("inf"));best_pin=None;best_info=None
            pairs=pair_indices(train)
            history=[]
            prior=read_progress(plan)
            if prior is not None:
                path=root/"resume.snapshot"
                doc=store.restore(prior["checkpoint"],path,plan=plan,parent=MANIFEST)
                cursor=restore(e,ref,MANIFEST,plan,path,doc["sha256"],max_bytes=LIMIT,streams=streams)
                require(cursor==e.steps==prior["step"] and state(e,streams)==prior["engine_state"],"exact durable resume")
                best_info=prior["best"];best_key=tuple(prior["best_key"])
                best_pin=store.manifest(best_info["checkpoint"])
                history=prior["history"];current=history[-1]["dev"]
                row["resumed_from_step"]=e.steps
            start_steps=e.steps
            for limit in STEPS:
                if e.steps>=limit:continue
                policy=choose_policy(current if history else None)
                token_weight=torch.tensor([policy["answer"],policy["end"],1.])
                while e.steps<limit:
                    guard()
                    # Target weak development skills, while retaining balanced whole pairs.
                    weak=min(("arithmetic","logic","instruction","trading"),
                             key=lambda skill:current[skill+"_pair_both"])
                    focused=[pair for pair in pairs if train[pair[0]].skill==weak]
                    chosen=rng.sample(focused,4)
                    remaining=[pair for pair in pairs if pair not in chosen]
                    ids=[i for pair in chosen+rng.sample(remaining,4) for i in pair]
                    hx,yy=h[ids],y[ids]
                    def objective(m):
                        z=m.lm_head(hx)
                        losses=F.cross_entropy(z.flatten(0,1),yy.flatten(),reduction="none").reshape(-1,3)
                        task_loss=(losses*token_weight).sum()/(len(ids)*token_weight.sum())
                        preservation=F.kl_div(m.lm_head(rh).log_softmax(-1),rp,reduction="batchmean")
                        return task_loss+.5*preservation+policy["margin"]*margin_loss(z[:,0],y_id,n_id)
                    step=e.update(objective,gradient_ram_bytes=32*1024**2)
                    require(set(e.opt.count)==set(active) and step["nonzero"]>=1 and step["update"]["changed"]["lm_head.weight"],"actual scoped optimizer update")
                    row["optimizer_steps"]=e.steps-start_steps
                    row["cumulative_optimizer_steps"]=e.steps
                current=cached_score(model,dev,dh,dy,y_id,n_id)
                history.append(dict(step=e.steps,policy=policy,dev=current));row["phases"]=history
                score=(current["pair_both"],current["correct"],-current["loss"])
                path=root/f"stage-{limit}.snapshot"
                pin=save(e,ref,MANIFEST,plan,e.steps,path,max_bytes=LIMIT,streams=streams)
                cid=store.snapshot(path,plan=plan,parent=MANIFEST,step=e.steps,expected=pin["sha256"])
                if score>best_key:
                    best_key=score
                    best_pin=pin;best_info=dict(checkpoint=cid,pin=pin["sha256"],plan=plan,step=e.steps,
                        state=state(e,streams),eligible=eligible(current),dev=current)
                # Immutable commit marker after snapshot has been read back.
                write_exclusive(progress(plan,limit),canonical(dict(plan=plan,step=limit,checkpoint=cid,
                    engine_state=state(e,streams),best=best_info,best_key=list(best_key),history=history)))
                row["checkpoint_committed"]=True
            row["stage"]="LOCAL_CHECKPOINT"
            require(best_pin is not None,"candidate snapshot")
            (root/"candidate.json").write_text(json.dumps(best_info,allow_nan=False))
            row["cumulative_optimizer_steps"]=e.steps
            row.update(best_dev_correct=best_info["dev"]["correct"],best_dev_loss=best_info["dev"]["loss"],best_dev=best_info["dev"],
                       checkpoint_bytes=best_pin["bytes"],best_step=best_info["step"],candidate_dev_eligible=best_info["eligible"])
        else:
            row["stage"]="COLD_EVALUATION"
            selected=json.loads((root/"candidate.json").read_text())
            require(selected["plan"]==plan,"frozen plan")
            # Challenge never participates in training, stage selection or repair.
            challenge=paired_rows("challenge")
            require(not ({r.identity for r in challenge}&{r.identity for r in train+dev}) and not ({r.pair for r in challenge}&{r.pair for r in train+dev}),"challenge overlap")
            base,base_bits=greedy_score(model,tok,challenge,guard,y_id,n_id)
            row["challenge_before"]=base
            from .internal_eval_native import evaluate_model
            retention=[r for r in build_tasks(19122937,4) if r.split=="retention"]
            ra=evaluate_model(model,tok,retention,MANIFEST,guard)
            row["stage"]="RESTORE"
            streams={"sampler":random.Random(SEED)}
            path=root/"selected.snapshot"
            restored=store.restore(selected["checkpoint"],path,plan=plan,parent=MANIFEST)
            require(restored["sha256"]==selected["pin"],"selected durable checkpoint")
            cursor=restore(e,ref,MANIFEST,plan,path,selected["pin"],max_bytes=LIMIT,streams=streams)
            require(cursor==e.steps==selected["step"] and state(e,streams)==selected["state"],"exact cold restored optimizer/model")
            row["weights_moments_clocks_rng_exact"]=True
            row["stage"]="CANDIDATE_EVALUATION"
            result,bits=greedy_score(model,tok,challenge,guard,y_id,n_id)
            wins=sum(b and not a for a,b in zip(base_bits,bits,strict=True))
            losses=sum(a and not b for a,b in zip(base_bits,bits,strict=True))
            rb=evaluate_model(model,tok,retention,selected["pin"],guard)
            rr=compare(retention,ra,rb)
            row.update(challenge_after=result,challenge_wins=wins,challenge_regressions=losses,
                       retention=rr,retention_ce_before=ra["validation_ce"]["ce"],retention_ce_after=rb["validation_ce"]["ce"],retention_regressions=rr["paired"]["overall"]["regressions"],
                       exploratory_eligible=selected["eligible"] and eligible(result) and wins>0 and losses==0
                            and rr["paired"]["overall"]["regressions"]==0 and rb["validation_ce"]["ce"]<=ra["validation_ce"]["ce"]+.05)
            row["next_research"]=next_research(result,row["exploratory_eligible"])
            row["checkpoint_committed"]=True
            require(inventory(VOLUME)==before,"immutable parent before eligibility")
            if row["exploratory_eligible"]:
                # Distinct promotion marker for research only; no production publication.
                accepted=store.snapshot(path,plan=plan,parent=MANIFEST,step=e.steps,
                                        expected=selected["pin"],eligible=True)
                row["persistent_candidate"]=True
            else:row["persistent_candidate"]=False
            # The simple Y/N task is a foundational diagnostic; no historical retention claim.
        require(inventory(VOLUME)==before,"immutable parent")
        row.update(parent_unchanged=True,status="COMPLETE",stage="COMPLETE",elapsed_s=time.monotonic()-now)
    finally:e.close()


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("phase",choices=("train","challenge"));p.add_argument("source");p.add_argument("deadline",type=float)
    a=p.parse_args()
    row=dict(status="HOLD",stage="PRIVATE",actual_model=False,optimizer_steps=0,
             persistent_candidate=False,checkpoint_committed=False,promotion_allowed=False,acceptance_opened=False)
    try:run(a.root,a.phase,a.source,a.deadline,row)
    except Exception as exc:row["status"]="HOLD_"+row["stage"]+"_"+type(exc).__name__
    finally:
        row["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        with (a.root/(a.phase+".json")).open("x") as f:json.dump(row,f,allow_nan=False,sort_keys=True)


if __name__=="__main__":main()

"""CPU-only controlled readout experiment on the actual immutable V9B parent.

No external data or inference, GPU, checkpoint writes, benchmark-answer training,
or promotion. The real private parent and pinned reference inputs must already be
available to the authorized CPU process. No temporary model fallback.
"""
import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.v9b_r3.frozen_parent_diagnostic import MANIFEST,PANEL

def paired_counts(base, candidate):
    if not base or len(base)!=len(candidate) or any(type(x) is not bool for x in base+candidate):
        raise ValueError("Incomplete paired evidence")
    return {"tested":len(base),"correct":sum(candidate),
            "wins":sum(b and not a for a,b in zip(base,candidate)),
            "losses":sum(a and not b for a,b in zip(base,candidate))}

def development_gate(results):
    required={"parent","ce_only","ce_replay_kl","shuffled_replay_kl"}
    if set(results)!=required or any(len(results[x])!=36 for x in required):
        raise ValueError("Missing fixed development arm")
    b=results["parent"]
    candidates={}
    for name in ("ce_only","ce_replay_kl"):
        r=paired_counts(b,results[name])
        # Both trained alternatives must beat the shuffled matched control;
        # candidate selection is only on the diagnostic development set.
        r["beats_shuffled"]=sum(results[name])-sum(results["shuffled_replay_kl"])>=2
        r["eligible"]=r["wins"]>=2 and r["losses"]==0 and r["beats_shuffled"]
        candidates[name]=r
    eligible=[name for name,r in candidates.items() if r["eligible"]]
    if not eligible:
        return None,candidates
    # Fixed tie-break, never choose with historical or sealed evaluation results.
    return sorted(eligible,key=lambda n:(-candidates[n]["correct"],n))[0],candidates

def run(volume,threads=2,max_seconds=14400):
    if type(threads) is not int or not 1<=threads<=8 or type(max_seconds) is not int or not 60<=max_seconds<=14400:
        raise ValueError("CPU budget")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    import torch.nn.functional as F
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint,build_panels,batch_greedy,fresh_tasks
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows,select_pilot_rows,_collate_batch
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from vincent.neural_fusion.build_trading_corpus import normalized
    torch.set_num_threads(threads)
    torch.manual_seed(261220)
    t0=time.monotonic()
    def guard():
        if time.monotonic()-t0>max_seconds: raise RuntimeError("CPU scientific time bound; no partial acceptance")
    volume=Path(volume)
    checkpoint=volume/"native_sampled_recovery_v9b"
    verified_checkpoint(checkpoint,MANIFEST)
    model,tok,_=restore_expanded_checkpoint(checkpoint)
    model.eval().requires_grad_(False).cpu()
    if any(p.device.type!="cpu" for p in model.parameters()): raise ValueError("Non-CPU parameter")
    banks=[p for _,p in model.iter_peers() if isinstance(p,PeerBlockBank)]
    if len(model.peer_ids)!=27 or sum(len(p.blocks) for p in banks)!=56: raise ValueError("Parent graph mismatch")
    inputs=volume/"native_unification_inputs_v2"
    train,train_meta=load_verified_trading_corpus(inputs/"corpus")
    val,_=load_pinned_validation(inputs/"validation")
    partition_pilot_rows(train+val)
    historical,evidence=build_panels(train,val)
    if len(historical)!=176 or evidence["task_sha256"]!=PANEL: raise ValueError("Historical panel identity")
    dev=fresh_tasks(seed=261220,per_family=4)
    forbidden={normalized(x["prompt"]) for x in historical}
    forbidden.update(normalized(x["messages"][0]["content"]) for x in train+val)
    if len(dev)!=36 or any(normalized(x["prompt"]) in forbidden for x in dev): raise ValueError("Development overlap")
    # Fixed approved-train sample. No validation or historical labels used in training.
    encoded,_=select_pilot_rows(tok,train,max_length=192,per_kind=32,seed=261220)
    if len(encoded)!=64: raise ValueError("Expected exactly 64 pinned training rows")
    by_kind={}
    for row in encoded: by_kind.setdefault(row["source_kind"],[]).append(row)
    if len(by_kind)!=2 or any(len(v)!=32 for v in by_kind.values()): raise ValueError("Training source coverage")
    fit_rows=[r for k in sorted(by_kind) for r in by_kind[k][:16]]
    replay_rows=[r for k in sorted(by_kind) for r in by_kind[k][16:]]
    if set(r["row_id"] for r in fit_rows)&set(r["row_id"] for r in replay_rows): raise ValueError("Replay overlap")
    parent_head=model.lm_head
    parent_weight=parent_head.weight.detach().clone()
    if parent_head.bias is not None: raise ValueError("Unexpected parent head")
    def cache(rows):
        hs,ys=[],[]
        with torch.no_grad():
            for start in range(0,len(rows),2):
                guard()
                x,y=_collate_batch(rows[start:start+2],tok.pad_token_id)
                mask=y[:,1:]!=-100
                h=model(x)["hidden"][:,:-1,:][mask].detach().float().clone()
                targets=y[:,1:][mask].clone()
                if not torch.isfinite(h).all() or len(h)!=len(targets): raise ValueError("Cache invalid")
                hs.append(h);ys.append(targets)
        return torch.cat(hs),torch.cat(ys)
    fit_x,fit_y=cache(fit_rows)
    rep_x,rep_y=cache(replay_rows)
    if min(len(fit_y),len(rep_y))<128: raise ValueError("Insufficient supervised tokens")
    gen=torch.Generator().manual_seed(261220)
    batches=[(torch.randint(len(fit_y),(128,),generator=gen),torch.randint(len(rep_y),(128,),generator=gen)) for _ in range(64)]
    perm=torch.randperm(len(fit_y),generator=gen)
    def fit(mode):
        head=torch.nn.Linear(parent_head.in_features,parent_head.out_features,bias=False)
        with torch.no_grad(): head.weight.copy_(parent_weight)
        opt=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=0)
        for i,j in batches:
            guard()
            x=fit_x[perm[i]] if mode=="shuffled_replay_kl" else fit_x[i]
            # Same supervised fit and replay tokens for all trainable arms.
            loss=F.cross_entropy(head(x),fit_y[i])+F.cross_entropy(head(rep_x[j]),rep_y[j])
            if mode!="ce_only":
                with torch.no_grad(): teacher=F.linear(rep_x[j],parent_weight.float()).log_softmax(-1)
                loss=loss+F.kl_div(head(rep_x[j]).log_softmax(-1),teacher.exp(),reduction="batchmean")
            if not torch.isfinite(loss): raise ValueError("Training loss")
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        return head.eval().requires_grad_(False)
    @contextmanager
    def use_head(head):
        try:
            model.lm_head=head
            yield
        finally:
            model.lm_head=parent_head
    def evaluate(rows,head):
        with use_head(head):
            outputs=batch_greedy(model,tok,[r["prompt"] for r in rows],batch_size=4,progress_check=guard)
        return [numeric_answer(out["generated_text"])==Decimal(str(r["expected"])) for r,out in zip(rows,outputs)]
    base=evaluate(dev,parent_head)
    heads={name:fit(name) for name in ("ce_only","ce_replay_kl","shuffled_replay_kl")}
    outcomes={"parent":base,**{name:evaluate(dev,head) for name,head in heads.items()}}
    chosen,criteria=development_gate(outcomes)
    # The historical panel is consumed only after the development decision and
    # frozen in-memory head are fixed. Never use it to select or retrain.
    regression=None
    head_hash=None
    if chosen:
        candidate=heads[chosen]
        head_hash=hashlib.sha256(candidate.weight.detach().contiguous().numpy().tobytes()).hexdigest()
        old=evaluate(historical,parent_head)
        if sum(old)!=12: raise ValueError("Parent historical score mismatch")
        new=evaluate(historical,candidate)
        regression=paired_counts(old,new)
    if model.lm_head is not parent_head or not torch.equal(parent_head.weight,parent_weight):
        raise ValueError("Parent head restoration")
    if evaluate(dev,parent_head)!=base: raise ValueError("Restored generation mismatch")
    verified_checkpoint(checkpoint,MANIFEST)
    return {"status":"ACTUAL_V9B_CPU_HEAD_RESEARCH","execution_device":"cpu","parent_manifest":MANIFEST,
            "tokenizer_sha256":tok.sha256(),"train_corpus":train_meta["corpus_sha256"],
            "fit_rows":len(fit_rows),"replay_rows":len(replay_rows),"fit_tokens":len(fit_y),"replay_tokens":len(rep_y),
            "optimizer_steps_per_arm":64,"development_correct":{k:sum(v) for k,v in outcomes.items()},
            "development_total":36,"development_criteria":criteria,"selected_for_regression":chosen,
            "head_sha256":head_hash,"historical_regression":regression,"parent_restored":True,
            "independent_evaluation_completed":False,"promotion_allowed":False,
            "gpu_submission_authorized":False,"elapsed_seconds":time.monotonic()-t0}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--max-seconds",type=int,default=14400)
    a=p.parse_args()
    print(json.dumps(run(a.volume,a.threads,a.max_seconds),sort_keys=True,allow_nan=False))

if __name__=="__main__": main()

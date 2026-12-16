"""Nonpersistent research-v1 diagnostics. Imported only by the reviewed gated entries."""
from pathlib import Path
from contextlib import contextmanager
from decimal import Decimal
import hashlib, json, time
import numpy as np
from gates import EVIDENCE, INV, DOMAINS, require, digest, design
from curriculum import build
from attribution import resolve, intervene, scan
from adapter import fit, init, ARMS, POSITIVE_ARMS, SEEDS, residual

ROOT=Path("/Volumes/workspace/default/vincent_checkpoints")
CHECKPOINT=ROOT/"native_sampled_recovery_v9b"

def r1_texts():
    # These modules come exclusively from the checksum-pinned R1 archive.
    from panels import build as pilot, SEEDS as seeds
    from holdout import new_panel
    from second_language import panel
    from challenge import make
    for seed in seeds:
        for key,v in pilot(seed).items():
            if key=="reject":
                yield from v
            else:
                for a,b,_ in v:
                    yield a[0]; yield b[0]
    for groups,neg in (new_panel(),panel()):
        yield from neg
        for group in groups:
            for a,b,_ in group:
                yield a[0]; yield b[0]
    for seed in range(710,722):
        for stress in (True,False):
            demos,queries=make(seed+100*stress,stress)
            for bank in [queries,*demos]:
                for q,_ in bank:
                    yield q

def previous():
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, curriculum, make_curriculum
    from vincent.neural_fusion.v8_progressive import training_rows
    from vincent.neural_fusion.v9_retention import traces, transfer
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation, partition_pilot_rows, build_29_dataset_readiness_ledger)
    ledger=build_29_dataset_readiness_ledger()
    require(ledger["total_datasets"]==29 and ledger["general_phase_locked"] is True
            and ledger["admitted_external_datasets"]==0 and sorted(x["repo"] for x in ledger["datasets"])==INV["datasets"]
            and not any(x["admitted_for_training"] for x in ledger["datasets"]),"registry drift")
    root=ROOT/"native_unification_inputs_v2"
    require(not any(p.is_symlink() for p in [ROOT,root,root/"corpus",root/"validation"]),"volume alias")
    train,_=load_verified_trading_corpus(root/"corpus")
    val,_=load_pinned_validation(root/"validation")
    partition_pilot_rows(train+val)
    tasks,meta=build_panels(train,val)
    require(len(tasks)==176 and meta["task_sha256"]==INV["blocked_panel"],"fixed panel identity")
    prior=[t["prompt"] for t in tasks]
    prior.extend(row["messages"][0]["content"] for row in
                 train+val+curriculum()[0]+make_curriculum()[0]+training_rows())
    class Questions:
        def encode_chat(self,messages,**kwargs):
            return messages[0]["content"]
    prior.extend(traces(Questions(),[]))
    class Captured(Exception):
        pass
    def capture(model,tok,prompts):
        require(len(prompts)==24,"transfer identity")
        prior.extend(prompts)
        raise Captured
    try:
        transfer(None,None,[],generate=capture)
    except Captured:
        pass
    else:
        raise ValueError("transfer exclusion missed")
    prior.extend(r1_texts())
    return prior

def tensor_batch(torch,tok,items,device="cuda"):
    # Position j predicts j+1. Never include a supervised prompt, padding or trailing EOS.
    enc=[]
    for row,trace in items:
        text=row["trace"] if trace else "ANSWER: "+str(row["answer"])
        record=tok.encode_chat([dict(role="user",content=row["prompt"]),
                                dict(role="assistant",content=text)],max_length=192)
        require(record is not None,"token bound")
        seq=record["input_ids"]; p=record["prompt_tokens"]
        require(p>=3 and seq[-2:]==[tok.special_to_id["<|vincent_end|>"],tok.eos_token_id]
                and tok.decode(seq[p:-2])==text,"tokenization parity")
        enc.append((seq[:-1],p))
    width=max(len(x) for x,_ in enc)
    ids=torch.tensor([x+[tok.pad_token_id]*(width-len(x)) for x,_ in enc],device=device)
    mask=torch.tensor([[p-1<=j<len(x)-1 for j in range(width)] for x,p in enc],device=device)
    labels=torch.roll(ids,-1,dims=1)
    return ids,mask,labels

def map_study(torch,model,tok,mods,data,guard):
    batches=[tensor_batch(torch,tok,[(x,False) for x in data[k]]) for k in ("map_a","map_b")]
    def measure(keys):
        scores=[]; hits=[]
        with intervene(mods,keys):
            for ids,mask,labels in batches:
                guard()
                z=model(ids)["logits"].float()
                lp=z.log_softmax(-1).gather(-1,labels[...,None]).squeeze(-1)
                scores.append((lp.masked_fill(~mask,0).sum(1)/mask.sum(1)))
                hits.append(((z.argmax(-1)==labels)|~mask).all(1))
        return tuple(torch.stack(v).cpu().numpy().reshape(2,4,4) for v in (scores,hits))
    # Demonstrate that a zeroed bank has native omit_peer semantics.
    ids=batches[0][0]
    name=INV["sources"][0]["repo"]
    reference=model(ids,omit_peer=name)["logits"]
    with intervene(mods,("P01",)):
        require(torch.equal(model(ids)["logits"],reference),"native omission parity")
    return scan(measure)

@contextmanager
def attach(torch,model,params,scratch):
    a,b=[torch.as_tensor(x,device="cuda",dtype=model.lm_head.weight.dtype) for x in params]
    def inner(module,args):
        h=args[0]
        z=torch.tanh(h@a)@b
        return (z if scratch else h+z,)
    hook=model.lm_head.register_forward_pre_hook(inner)
    try:
        yield
    finally:
        hook.remove()

def pilot(torch,model,tok,mods,peer,data,guard):
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    def test(rows):
        guard()
        outputs=batch_greedy(model,tok,[r["prompt"] for r in rows],max_new_tokens=40,batch_size=8,
                             progress_check=guard)
        return np.array([numeric_answer(o["generated_text"])==Decimal(r["answer"])
                         for r,o in zip(rows,outputs,strict=True)])
    valid=test(data["replay"])
    replay=[r for r,ok in zip(data["replay"],valid) if ok]
    require(len(replay)>=8,"HOLD insufficient independently correct replay")
    fit_replay=replay[::2]; audit_replay=replay[1::2]
    train=data["train"]
    rows=[(x,0) for x in train]+[(x,1) for x in train]+[(x,2) for x in fit_replay]
    W=model.lm_head.weight.detach().cpu().numpy().T.astype(np.float64)
    require(model.lm_head.bias is None,"unsupported head")
    X=[];Y=[];role=[];eligible=[];teacher=[]
    for i in range(0,len(rows),8):
        guard()
        batch=rows[i:i+8]
        ids,mask,y=tensor_batch(torch,tok,[(x,k==1) for x,k in batch])
        out=model(ids)
        raw=out["hidden"][mask].cpu().numpy().astype(np.float64)
        targets=y[mask].cpu().numpy()
        lengths=mask.sum(1).cpu().tolist()
        roles=np.repeat([k for x,k in batch],lengths)
        valid=np.repeat([x.get("priority",False) if k==1 else False for x,k in batch],lengths)
        # Only use replay tokens on the actual correct parent trajectory.
        keep=(roles!=2)|((raw@W).argmax(1)==targets)
        if peer:
            with intervene(mods,(peer,),1.25):
                z=model(ids)["logits"]
            verified=((z.argmax(-1)==y)|~mask).all(1).cpu().numpy()
            # Restrict soft targets to answer-bearing tokens, never format-only gains.
            contains_digit=np.array([any(c.isdigit() for c in tok.decode([int(token)],skip_special_tokens=True))
                                     for token in targets])
            valid|=(roles==0)&np.repeat(verified,lengths)&contains_digit
            teacher.append(z[mask].float().cpu().numpy()[keep].astype(np.float64))
        X.append(raw[keep]); Y.append(targets[keep]); role.append(roles[keep]); eligible.append(valid[keep])
    H,y,roles,allow=map(np.concatenate,(X,Y,role,eligible))
    T=np.concatenate(teacher) if peer else None
    reference=test(data["dev"])
    require(test(audit_replay).all(),"unstable replay baseline")
    idx=tensor_batch(torch,tok,[(data["dev"][0],False)])[0]
    original=model(idx)["logits"]
    with attach(torch,model,init(H.shape[1],SEEDS[0]),False):
        require(torch.equal(original,model(idx)["logits"]),"zero start drift")
    results={}
    # No early model selection. All settings and seeds are precommitted.
    for seed in SEEDS:
        for arm in (POSITIVE_ARMS if peer else ARMS):
            guard(); t=time.monotonic()
            params,budget=fit(H,W,y,roles,allow,T,arm,seed,guard)
            is_scratch=arm=="scratch"
            with attach(torch,model,params,is_scratch):
                actual=model(idx)
                cpu=residual(actual["hidden"].cpu().numpy().astype(np.float64),params,scratch=is_scratch)@W
                require(np.allclose(cpu,actual["logits"].float().cpu().numpy(),rtol=.001,atol=.0003),
                        "adapter math parity")
                correct=test(data["dev"])
                lost=int((~test(audit_replay)).sum())
            require(torch.equal(original,model(idx)["logits"]),"adapter disable drift")
            results[f"{seed}/{arm}"]=dict(**budget,seconds=time.monotonic()-t,correct=int(correct.sum()),
                       wins=int((correct&~reference).sum()),losses=int((~correct&reference).sum()),
                       by_domain=dict(zip(DOMAINS,correct.reshape(4,-1).sum(1).tolist())),
                       replay_losses=lost,retention_pass=lost==0)
    require(np.array_equal(test(data["dev"]),reference),"parent decode drift")
    from evaluation import pilot_decision
    advance=pilot_decision(results,int(reference.sum()),len(reference),bool(peer))
    return dict(results=results,pilot_evidence=advance,parent_correct=int(reference.sum()),dev=len(reference),
                replay_fit=len(fit_replay),replay_audit=len(audit_replay),teacher_peer=peer,
                optimizer_steps=sum(x["updates"] for x in results.values()),restored=True,
                complete=True,promotion=False)

def run(stage,receipt,mapping,start):
    route,peer=design(receipt,stage,mapping)
    import torch
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    require(torch.cuda.device_count()==1 and "A10G" in torch.cuda.get_device_name(0)
            and torch.cuda.mem_get_info()[0]>=12*1024**3,"admitted A10G required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    def guard():
        if time.monotonic()-start>=890 or torch.cuda.max_memory_reserved()>19*1024**3:
            raise TimeoutError("science budget exceeded")
    guard()
    prior=previous()
    data=build(prior)
    require(digest(data)==json.loads((EVIDENCE/"exclusion.json").read_text())["development_sha256"],
            "development drift")
    guard()
    require(not any(p.is_symlink() for p in (CHECKPOINT,CHECKPOINT/"VINCent_COMPLETE.json",
            CHECKPOINT/"provenance_manifest.json")),"checkpoint alias")
    manifest=verified_checkpoint(CHECKPOINT,INV["parent"])
    require(json.loads((CHECKPOINT/"VINCent_COMPLETE.json").read_text())["bytes"]==839101658,"parent bytes")
    config=json.loads((CHECKPOINT/"config.json").read_text())
    require(config.get("rope_yarn_scale",1.)==1 and
            {s["kind"] for v in config["peer_expansion"].values() for s in v}==
            {"linear_projection_slice","kimi_situ_expert","swiglu_expert"},"unexpected import or branch")
    model,tok,loaded=restore_expanded_checkpoint(CHECKPOINT)
    require(loaded==manifest and tok.sha256()==receipt["report"]["tokenizer"],"tokenizer or manifest drift")
    model=model.cuda().eval().requires_grad_(False)
    mods,ids=resolve(model)
    if stage=="pilot":
        require(mapping["block_identity"]==ids,"mapping block mismatch")
    def fingerprint():
        acc=hashlib.sha256()
        for k,v in model.state_dict().items():
            guard()
            acc.update(k.encode());acc.update(v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        return acc.hexdigest()
    before=fingerprint()
    with torch.no_grad():
        out=(map_study(torch,model,tok,mods,data,guard) if stage=="map"
             else pilot(torch,model,tok,mods,peer,data,guard))
    require(fingerprint()==before and verified_checkpoint(CHECKPOINT,INV["parent"])==manifest
            and all(not p.requires_grad and p.grad is None for p in model.parameters()),"parent changed")
    guard()
    return dict(stage=stage,parent=INV["parent"],route=route,r1=digest(receipt),data=digest(data),
                block_identity=ids,excluded=len(prior),torch=str(torch.__version__),peak=torch.cuda.max_memory_reserved(),
                seconds=time.monotonic()-start,external_rows=0,quality_acceptance=False,**out)

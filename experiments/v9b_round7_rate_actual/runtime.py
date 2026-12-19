"""Staged actual V9B rate calibration, pending a separate reviewed notebook.
Only original admitted training records; no held-out data used for selection.
"""
import gc,time,tempfile,shutil,math
from pathlib import Path
from .selection import select_rows
from experiments.v9b_round7_foundation_next.rates import RATES,schedule,choose_training_rate
from experiments.v9b_round7_foundation.design import partition
from experiments.v9b_round7_prerequisites.gradient import gradient_report,UpdateMeter

def run(root,guard,report,*,representation):
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_round7_disposable.design import qualification,new_tasks
    from bridge.private_v9b_bundle import inventory,PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy,numeric_answer
    from decimal import Decimal
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.resources import MIB,memory,available_memory
    from experiments.v9b_round5.learning import objective,ARMS
    from experiments.v9b_round8.engine import weights,Plan,compatible
    import torch
    from torch.nn import functional as F
    private();require(source_exact(root),"native source pins")
    require(representation in ("full","answer_only"),"fixed reviewed representation")
    require(shutil.disk_usage("/tmp").free>=3*1024**3,"scratch capacity")
    compatible()
    require(representation=="answer_only","direct-answer calibration only")
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    report.update(actual_model=True,scientific_admission=False,sealed_clearance=False,acceptance_opened=False,persistent_candidate=False,promotion_allowed=False,representation=representation,optimizer_steps=0,parity_steps=0,stage="DATA")
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    hist,ident=build_panels(train,val)
    require(ident["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    old,_,_=curriculum();structured,_=make_curriculum()
    known={r["messages"][0]["content"] for r in train+val}|{r["prompt"] for r in hist}
    dev=new_tasks();pool=qualification(old,structured,known|{r["prompt"] for r in dev})
    require(len(pool)==90,"qualification identity")
    protected=hist+fresh_tasks(seed=261219,per_family=4)+dev+pool
    require(len(protected)<=512,"protected bounds")
    def model():
        guard();m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059 and len(list(m.buffers()))==256,"native inventory")
        return m
    @torch.inference_mode()
    def value_nll(m,items):
        m.eval();n=0;total=0.;hits=0
        for _,_,task in items:
            guard();ids,p=answer_span(tok,task["prompt"],"ANSWER: "+task["expected"],512)
            tags=partition(tok,ids,p);x=torch.tensor([ids])
            z=m(x)["logits"][0,p-1:-1];y=x[0,p:]
            require(len(z)==len(y)==len(tags) and torch.isfinite(z).all(),"causal target")
            mask=torch.tensor([v in ("mixed","value") for v in tags],dtype=torch.bool)
            z,y=z[mask],y[mask]
            require(len(y)>0,"numeric target")
            total+=float(F.cross_entropy(z.float(),y,reduction="sum"));n+=len(y)
            hits+=int((z.argmax(-1)==y).sum())
        require(n>0 and math.isfinite(total),"numeric nll")
        return dict(n=n,hits=hits,mean_nll=total/n)
    def decode_probe(m,tasks,cap,*,audit_logits=True):
        guard();m.eval();proof=[];info={}
        def hook(mod,args,out):
            proof.append(tensors([("logits",out["logits"])]))
        h=m.register_forward_hook(hook) if audit_logits else None;tic=time.monotonic()
        try:
            with weights(m,Plan(cache_bytes=cap),info,3072*MIB):
                out=batch_greedy(m,tok,[t["prompt"] for t in tasks],batch_size=3,max_new_tokens=64,progress_check=guard)
        finally:
            if h is not None:h.remove()
        return proof,out,dict(seconds=time.monotonic()-tic,weights=info["weights"],forwards=len(proof),process_peak_rss=memory()["peak_rss"])
    def arm(rate,steps,cap,fit,scratch,parent_hash,frozen,*,audit=False,parity=False):
        m=model().train().requires_grad_(True)
        require(tensors(m.state_dict().items())==parent_hash,"matched original")
        torch.manual_seed(410);params=dict(m.named_parameters());cache={}
        opt=Adam(m,rate,storage="paged",scratch=scratch)
        losses=[];norms=[];proof=[]
        a=dict(rate=rate,updates=0);report["parity_arm" if parity else "active_rate"]=a
        index=0 if representation=="full" else 1
        t=time.monotonic()
        try:
            with weights(m,Plan(cache_bytes=cap),cache,3072*MIB):
                for i,lr in enumerate(schedule(rate)[:steps]):
                    guard();opt.lr=lr;row=fit[i%4][index]
                    m.train();m.zero_grad(set_to_none=True)
                    loss,ce=objective(m,row,ARMS["control"],i+row.phase,(0,1,2),reference=True)
                    require(torch.isfinite(loss),"finite loss");loss.backward()
                    require(all(p.grad is not None for p in params.values()),"complete gradient")
                    raw=tensors((n,p.grad) for n,p in params.items()) if audit and i<2 else None
                    if i in (0,steps-1) and not parity:
                        a["gradient_first" if i==0 else "gradient_last"]=gradient_report(params)
                    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                    clipped=tensors((n,p.grad) for n,p in params.items()) if raw else None
                    if i==steps-1 and not parity:
                        meter=UpdateMeter();meter.begin("lm_head.weight",params["lm_head.weight"])
                    opt.step(list(params))
                    report["parity_steps" if parity else "optimizer_steps"]+=1;a["updates"]+=1
                    require(tensors(m.named_buffers())==frozen,"frozen drift")
                    if i==steps-1 and not parity:a["readout_update"]=meter.finish("lm_head.weight",params["lm_head.weight"])
                    losses.append(float(ce));norms.append(float(norm))
                    if raw:
                        proof.append(dict(raw=raw,clipped=clipped,weights=tensors(m.state_dict().items()),moments=tensors(opt.items()),rng=tensors([("rng",torch.random.get_rng_state())]),loss=float(loss.detach()),ce=float(ce),norm=float(norm),clocks=sorted(opt.count.values())))
                    if i==1:a["first_two_seconds"]=time.monotonic()-t
                require(len(opt.count)==395 and set(opt.count.values())=={steps},"optimizer coverage")
                require(tensors(m.state_dict().items())!=parent_hash,"weight change")
            a.update(seconds=time.monotonic()-t,mean_gradient_norm=sum(norms)/len(norms),mean_ce=sum(losses)/len(losses),weights_changed=True,cache=cache["weights"])
        finally:opt.close()
        return m,a,proof
    with tempfile.TemporaryDirectory(prefix="vincent-r7-rate-") as tmp:
        scratch=Path(tmp);rawpath=scratch/"raw";rawpath.mkdir(mode=0o700)
        report["stage"]="TRAINING_ONLY_SELECTION"
        raw,custody=acquire(rawpath,guard);report["source_custody"]=custody
        fit,cal=select_rows(tok,train,val,protected,raw,guard,report)
        if not fit:
            require(inventory(VOLUME)==before,"parent drift");report["parent_unchanged"]=True
            return "R7_RATE_HOLD_CAPACITY"
        del train,val,old,structured,known,hist,protected,raw;gc.collect()
        report["stage"]="BASELINE_TRAINING_CALIBRATION"
        m=model();parent_hash=tensors(m.state_dict().items());frozen=tensors(m.named_buffers())
        baseline=value_nll(m,cal);report["baseline_calibration"]=baseline
        report["baseline_fit"]=value_nll(m,fit)
        del m;gc.collect()
        report["rates"]={}
        records=[];reference_proof=None;reference_time=None
        best_key=None;best_state=None;best_digest=None
        report["snapshot_scope"]="bounded_ephemeral_ram_only"
        for rate in RATES:
            report["stage"]="TRAIN_RATE_"+str(rate)
            d=scratch/("adam-"+str(rate));d.mkdir(mode=0o700)
            m,a,proof=arm(rate,8,0,fit,d,parent_hash,frozen,audit=rate==RATES[0])
            if rate==RATES[0]:reference_proof=proof;reference_time=a["first_two_seconds"]
            report["rates"][str(rate)]=a
            report["stage"]="RATE_CALIBRATION_"+str(rate)
            a["fit"]=value_nll(m,fit);a["calibration"]=value_nll(m,cal)
            require(a["calibration"]["n"]==baseline["n"],"target count drift")
            rel=a["readout_update"]["relative_norm"];require(rel is not None,"readout norm")
            records.append(dict(rate=rate,calibration_id="same_original_training_only_four",scope="training_calibration",updates=8,parent_unchanged=inventory(VOLUME)==before,before_value_nll=baseline["mean_nll"],after_value_nll=a["calibration"]["mean_nll"],gradient_norm=a["mean_gradient_norm"],relative_update_norm=rel))
            # Keep exactly one temporary trainable-state snapshot in RAM, never
            # a file or recovery candidate. Selection uses only training calibration.
            row=records[-1]
            if row["after_value_nll"]<row["before_value_nll"] and row["gradient_norm"]>0 and row["relative_update_norm"]>0:
                key=(row["after_value_nll"],rate)
                if best_key is None or key<best_key:
                    best_state=None;best_digest=None;gc.collect()
                    size=sum(p.nbytes for p in m.parameters())
                    require(size<=300*MIB,"snapshot size")
                    if available_memory()>=size+3072*MIB:
                        best_state={n:p.detach().clone() for n,p in m.named_parameters()}
                        best_digest=tensors(m.state_dict().items())
                    best_key=key
            del m;gc.collect()
        report["rate_decision"]=choose_training_rate(records)
        require(best_key is None or report["rate_decision"].get("rate")==best_key[1],"rate selection identity")
        report["selected_snapshot_available"]=best_state is not None
        # Prioritize actual learning. Run cache audit only after all three rate arms.
        report["stage"]="ACTUAL_CACHE_PARITY"
        cap=512*MIB
        d=scratch/"cache-audit";d.mkdir(mode=0o700)
        m,a,proof=arm(RATES[0],2,cap,fit,d,parent_hash,frozen,audit=True,parity=True)
        require(reference_proof==proof,"actual training parity")
        report["cache_training"]=dict(steps=2,exact=True,reference_seconds=reference_time,cached_seconds=a["first_two_seconds"],weights=a["cache"],cache_used=a["cache"]["hits"]>0)
        del m;gc.collect()
        report["stage"]="ACTUAL_FIRST_PASS_CACHE"
        m=model();require(tensors(m.state_dict().items())==parent_hash,"matched parent")
        tasks=[t for _,_,t in cal[:2]]
        p1,o1,a1=decode_probe(m,tasks,0)
        require(len(o1)==2,"baseline generation complete")
        base=[numeric_answer(o["generated_text"])==Decimal(t["expected"]) for o,t in zip(o1,tasks,strict=True)]
        report["generated_calibration_baseline"]=dict(n=2,correct=sum(base),seconds=a1["seconds"],limit_reached=sum(o["generated_ids"][-1] not in {tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]} for o in o1))
        # Measure selected trained model before the optional second inference pass.
        # These two training-only calibration cases never select a rate.
        if best_state is not None:
            report["stage"]="SELECTED_RATE_GENERATION"
            try:
                with torch.no_grad():
                    for name,p in m.named_parameters():p.copy_(best_state[name])
                require(tensors(m.state_dict().items())==best_digest,"selected snapshot identity")
                del best_state;best_state=None;gc.collect()
                _,got,meas=decode_probe(m,tasks,0,audit_logits=False)
                bits=[numeric_answer(o["generated_text"])==Decimal(t["expected"]) for o,t in zip(got,tasks,strict=True)]
                require(len(bits)==2,"selected generation complete")
                report["generated_calibration_selected"]=dict(n=2,correct=sum(bits),wins=sum(not a and b for a,b in zip(base,bits,strict=True)),losses=sum(a and not b for a,b in zip(base,bits,strict=True)),seconds=meas["seconds"],limit_reached=sum(o["generated_ids"][-1] not in {tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]} for o in got))
            finally:
                del m;gc.collect()
            m=model();require(tensors(m.state_dict().items())==parent_hash,"matched parent after selection")
        report["stage"]="ACTUAL_FIRST_PASS_CACHE"
        p2,o2,a2=decode_probe(m,tasks,cap)
        require(p1==p2 and o1==o2 and len(o1)==2,"actual first-pass parity")
        require(tensors(m.state_dict().items())==parent_hash,"read-only parent")
        report["cache_inference"]=dict(exact=True,cases=2,reference=a1,cached=a2,cache_used=a2["weights"]["hits"]>0,order="native_then_cache",certificate_used=False)
        del m;gc.collect()
    require(inventory(VOLUME)==before,"original parent changed")
    report.update(parent_unchanged=True,stage="COMPLETE")
    return "R7_RATE_CALIBRATION_AND_CACHE_AUDIT_COMPLETE"

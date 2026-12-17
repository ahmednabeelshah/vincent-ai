"""A repeated-exposure mastery diagnostic: four passes on the same screened fit set.
One exploratory balanced arm, no claim of objective superiority. No protected
panel evaluation, private persistence, external data, or promotion."""
import gc,math,shutil,time,tempfile
from pathlib import Path
from decimal import Decimal

def exposure_order(fit):
    """Interleave four families, preserving the already reviewed selection order."""
    if len(fit)!=16:
        raise ValueError("fit capacity")
    return [fit[4*f+i] for i in range(4) for f in range(4)]


def numeric_groups(tags):
    numeric=[i for i,t in enumerate(tags) if t in ("value","mixed")]
    if not numeric:
        raise ValueError("numeric coverage")
    return numeric[:1],numeric[1:]


def _run(root,guard,report):
    import torch
    from torch.nn import functional as F
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_round7_disposable.design import qualification,new_tasks
    from bridge.private_v9b_bundle import inventory,PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy,numeric_answer
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from experiments.v9b_round7_foundation.design import partition
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.resources import memory,available_memory
    from experiments.v9b_round7_binding.selection import select_binding
    from experiments.v9b_round7_binding.binding import objective,divergence,NUMERIC
    from experiments.v9b_engine.workload import digest
    private();require(source_exact(root),"native source")
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    report.update(actual_model=True,scientific_admission=False,acceptance_opened=False,persistent_candidate=False,promotion_allowed=False,stage="DATA",optimizer_steps=0,milestones={},rate=3e-4,source_run=360355049196977,max_passes=4,objective="balanced_exploratory")
    require(shutil.disk_usage("/tmp").free>=3*1024**3,"scratch capacity")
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
        guard();require(available_memory()>=3*1024**3,"restore headroom")
        m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059 and len(list(m.buffers()))==256,"native inventory")
        return m
    @torch.inference_mode()
    def teacher(m,rows):
        m.eval()
        stats={k:[0,0,0.] for k in ("first_numeric","later_numeric","all_numeric","format")}
        for row in rows:
            guard();x=torch.tensor([row.ids]);tags=partition(tok,row.ids,row.prompt)
            z=m(x)["logits"][0,row.prompt-1:-1];y=x[0,row.prompt:]
            require(len(z)==len(y)==len(tags) and torch.isfinite(z).all(),"causal target")
            first,later=numeric_groups(tags)
            losses=F.cross_entropy(z.float(),y,reduction="none")
            hits=z.argmax(-1)==y
            for k,idx in (("first_numeric",first),("later_numeric",later),("all_numeric",first+later),("format",[i for i,t in enumerate(tags) if t not in NUMERIC])):
                if idx:
                    stats[k][0]+=len(idx);stats[k][1]+=int(hits[idx].sum());stats[k][2]+=float(losses[idx].sum())
        require(stats["first_numeric"][0]==len(rows),"first numeric coverage")
        require(all(math.isfinite(s[2]) and 0<=s[1]<=s[0] for s in stats.values()),"finite teacher statistics")
        return {k:dict(n=n,hits=h,mean_nll=v/n if n else None) for k,(n,h,v) in stats.items()}
    def generate(m,tasks):
        guard();m.eval();t=time.monotonic()
        out=batch_greedy(m,tok,[a["prompt"] for a in tasks],batch_size=2,max_new_tokens=32,progress_check=guard)
        require(len(out)==len(tasks),"complete decode")
        return [numeric_answer(o["generated_text"])==Decimal(a["expected"]) for o,a in zip(out,tasks,strict=True)],time.monotonic()-t
    with tempfile.TemporaryDirectory(prefix="vincent-a-binding-") as tmp:
        scratch=Path(tmp);rawpath=scratch/"raw";rawpath.mkdir(mode=0o700)
        report["stage"]="TRAIN_ONLY_SELECTION"
        raw,custody=acquire(rawpath,guard);report["source_custody"]=custody
        fit,cal=select_binding(tok,train,val,protected,raw,guard,report)
        require(len(fit)==16 and len(cal)==8,"screened binding capacity")
        # Select fixed fit-generation probes before dropping the admitted source rows.
        bykey={digest(r["id"]):r["messages"][0]["content"] for r in train}
        fit_tasks=[dict(family=fit[4*f][0].domain,prompt=bykey[fit[4*f][0].key],expected=tok.decode(fit[4*f][0].ids[fit[4*f][0].prompt:-2])[8:]) for f in range(4)]
        del bykey,train,val,hist,old,structured,known,dev,pool,protected,raw;gc.collect()
        require(all(divergence(tok,row,foil) is not None for row,foil in fit),"foil binding")
        order=exposure_order(fit)
        fitrows=[r for r,_ in fit];calrows=[r for r,_ in cal]
        tasks=[cal[2*f][1] for f in range(4)]
        report["supervised_tokens_per_pass"]=sum(len(r.ids)-r.prompt for r,_ in order)
        report["max_fit_width"]=max(len(r.ids) for r,_ in order)
        report["generation_cap"]=32
        report["stage"]="BASELINE_NEW_DIAGNOSTICS"
        m=model();parent_hash=tensors(m.state_dict().items());frozen=tensors(m.named_buffers())
        report["baseline_fit"]=teacher(m,fitrows);report["baseline_calibration"]=teacher(m,calrows)
        bits,seconds=generate(m,fit_tasks);report["baseline_fit_generated"]=dict(n=len(bits),correct=sum(bits),seconds=seconds)
        report["historical_calibration_generated"]=dict(source_run=360355049196977,n=4,correct=0)
        m.train().requires_grad_(True);torch.manual_seed(410);params=dict(m.named_parameters())
        require(tensors(m.state_dict().items())==parent_hash,"baseline parent drift")
        d=scratch/"balanced_replay";d.mkdir(mode=0o700);opt=Adam(m,3e-4,storage="paged",scratch=d)
        report["steps"]=[]
        try:
            t=time.monotonic()
            for i in range(64):
                report["stage"]="TRAIN_PASS_"+str(i//16+1)
                guard();m.train();m.zero_grad(set_to_none=True)
                row,foil=order[i%16]
                loss,ce,detail=objective(m,row,tok,"balanced",foil)
                require(bool(torch.isfinite(loss)),"finite loss");loss.backward()
                require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()),"complete finite gradients")
                nonzero=sum(bool(torch.count_nonzero(p.grad)) for p in params.values())
                norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                changed=opt.step(list(params),audit=True)
                require(tensors(m.named_buffers())==frozen,"frozen drift")
                report["optimizer_steps"]+=1
                report["steps"].append(dict(step=i+1,ce=float(ce),value_ce=float(detail["value"]),format_ce=float(detail["format"]),margin=float(detail["margin"]),gradient_norm=float(norm),nonzero=nonzero,changed=len(changed)))
                if (i+1) in (32,64):
                    require(len(opt.count)==395 and set(opt.count.values())=={i+1} and tensors(m.state_dict().items())!=parent_hash,"optimizer coverage")
                    report["stage"]="TEACHER_MILESTONE_"+str(i+1)
                    report["milestones"][str(i+1)]=dict(fit=teacher(m,fitrows),calibration=teacher(m,calrows))
            report["train_and_teacher_seconds"]=time.monotonic()-t
            report["stage"]="GENERATED_FIT"
            after,seconds=generate(m,fit_tasks)
            report["fit_generated"]=dict(n=len(after),correct=sum(after),wins=sum(not x and y for x,y in zip(bits,after,strict=True)),losses=sum(x and not y for x,y in zip(bits,after,strict=True)),seconds=seconds)
            report["stage"]="GENERATED_CALIBRATION"
            after,seconds=generate(m,tasks)
            report["calibration_generated"]=dict(n=len(after),correct=sum(after),seconds=seconds)
            report["process_peak_rss"]=memory()["peak_rss"]
        finally:opt.close()
        del opt,m;gc.collect()
    require(inventory(VOLUME)==before,"immutable parent")
    report["parent_unchanged"]=True;report["stage"]="COMPLETE"
    return "VINCENT_A_ACTUAL_REPEATED_EXPOSURE_DIAGNOSTIC_COMPLETE"


def run(root,guard,report):
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from bridge.private_v9b_bundle import inventory
    private();before=inventory(VOLUME)
    try:return _run(root,guard,report)
    finally:
        same=inventory(VOLUME)==before
        report["parent_unchanged"]=same
        if not same:report["stage"]="PARENT_INTEGRITY"
        require(same,"immutable parent")

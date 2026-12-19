"""Private actual model, disposable weights only. No durable write or sealed panel.
All training rows are from the existing original corpus, not new exposures."""
import gc,time,tempfile,shutil
from pathlib import Path
from collections import Counter
from decimal import Decimal
from .design import new_tasks,qualification,lock_retention,cohort,compare,gate,DOMAINS

def run(root,guard,report):
    import torch
    from bridge.private_v9b_bundle import inventory,PARENT
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_round7_complete.audit import audit
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_round5.learning import objective,ARMS
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy,numeric_answer
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from experiments.v9b_round6.data import _normalize,_Protected
    from experiments.v9b_r3.round45_data_boundary import signatures
    private();require(source_exact(root),"native source pins")
    require(shutil.disk_usage("/tmp").free>=3*1024**3,"scratch capacity")
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    report.update(actual_model=True,parent_kind="original_v9b",sealed_clearance=False,acceptance_opened=False,persistent_candidate=False,stage="DATA")
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    report["stage"]="HISTORICAL_IDENTITY"
    hist,ident=build_panels(train,val)
    require(ident["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    old,oldval,_=curriculum();structured,structval=make_curriculum()
    known={r["messages"][0]["content"] for r in train+val}|{r["prompt"] for r in hist}
    report["stage"]="QUALIFICATION_POOL"
    tests=new_tasks();pool=qualification(old,structured,known|{r["prompt"] for r in tests})
    report.update(qualification_pool_size=len(pool),stage="PROTECTED_BOUNDS")
    protected=hist+fresh_tasks(seed=261219,per_family=4)+tests+pool
    require(len(protected)<=512 and 12<=len(pool)<=96,"protected bounds")
    report["stage"]="DEVELOPMENT_OVERLAP"
    exposed={_normalize(r["messages"][0]["content"]) for r in train+val+old+structured+oldval+structval}|{_normalize(r["prompt"]) for r in hist}
    require(not any(_normalize(t["prompt"]) in exposed for t in tests),"new development exact overlap")
    require(all(len(tok.encode(tok.render_chat([{"role":"user","content":t["prompt"]}],add_generation_prompt=True)))+64<=512 for t in tests+pool),"context bound")
    report["stage"]="FIREWALL"
    firewall=_Protected([t["prompt"] for t in protected])
    with tempfile.TemporaryDirectory(prefix="vincent-r7-disposable-") as tmp:
        scratch=Path(tmp);rawpath=scratch/"raw";rawpath.mkdir(mode=0o700)
        report["stage"]="SOURCE_ACQUIRE"
        raw,source=acquire(rawpath,guard);report["source_custody"]=source
        report["stage"]="SEMANTIC_AUDIT"
        audited,eligible=audit(tok,train,val,protected,raw,guard)
        require(audited["scanned"]==audited["verified"]==30509 and audited["statuses"]=={"verified":30509},"actual corpus audit")
        # Independent recheck of protected prompt signatures at cohort selection.
        safe=[]
        for row,d in eligible:
            q=_normalize(row["messages"][0]["content"])
            k,ok=signatures(q)
            if ok and not firewall.hits(q,k):safe.append((row,d))
        report["stage"]="MATCHED_COHORT"
        schedule,counts=cohort(tok,safe,guard,report)
        report.update(pilot_eligible_by_domain=counts,paired_records=audited["paired_records"],train_rows_verified=30509,validation_rows_verified=2069)
        if not schedule:
            require(inventory(VOLUME)==before,"parent changed")
            report["parent_unchanged"]=True
            return "R7_DISPOSABLE_HOLD_COHORT_CAPACITY"
        require(len(schedule)==4,"cohort size")
        report["row_exposure"]={mode:dict(updates=4,current=4,replay=4,supervised_tokens=sum(len(p[index].ids)-p[index].prompt+len(r.ids)-r.prompt for p,r in schedule),max_width=max(max(len(p[index].ids),len(r.ids)) for p,r in schedule)) for mode,index in (("full",0),("compact",1))}
        del train,val,eligible,safe,audited,old,oldval,structured,structval,known,exposed
        gc.collect()
        def model():
            guard();m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
            require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059 and len(list(m.buffers()))==256,"native inventory")
            return m
        def evaluate(m,rows):
            guard()
            outs=batch_greedy(m,tok,[r["prompt"] for r in rows],max_new_tokens=64,batch_size=3,progress_check=guard)
            return [numeric_answer(o["generated_text"])==Decimal(t["expected"]) for t,o in zip(rows,outs,strict=True)]
        report["stage"]="PARENT_QUALIFICATION";tic=time.monotonic()
        m=model();parent_hash=tensors(m.state_dict().items());frozen=tensors(m.named_buffers())
        q=evaluate(m,pool);ret=lock_retention(pool,q)
        report["qualification"]=dict(tested=len(pool),correct=sum(q),by_family=dict(Counter(r["family"] for r,ok in zip(pool,q) if ok)),locked=len(ret),seconds=time.monotonic()-tic)
        if len(ret)!=12:
            require(inventory(VOLUME)==before,"parent changed");report["parent_unchanged"]=True
            return "R7_DISPOSABLE_HOLD_PARENT_QUALIFICATION"
        tasks=ret+tests
        report["stage"]="PARENT_DEVELOPMENT"
        base=[True]*12+evaluate(m,tests)
        report["parent"]=compare(base,base)
        del m;gc.collect()
        results={};report["arms"]={}
        for name,index in (("full",0),("compact",1)):
            report["stage"]="TRAIN_"+name
            m=model().train().requires_grad_(True)
            require(tensors(m.state_dict().items())==parent_hash,"matched parent")
            params=dict(m.named_parameters());torch.manual_seed(410)
            report["stage"]="OPTIMIZER_SETUP_"+name
            adam_dir=scratch/(name+"-adam")
            adam_dir.mkdir(mode=0o700)
            opt=Adam(m,1e-5,storage="paged",scratch=adam_dir)
            report["stage"]="TRAIN_"+name
            loss_total=0.;tic=time.monotonic()
            try:
                for i,(pair,replay) in enumerate(schedule):
                    guard();m.train();m.zero_grad(set_to_none=True)
                    for r in (pair[index],replay):
                        loss,_=objective(m,r,ARMS["control"],i+r.phase,(0,1,2),reference=True)
                        require(torch.isfinite(loss),"finite objective")
                        loss_total+=float(loss.detach())
                        (loss/2).backward()
                    require(all(p.grad is not None for p in params.values()),"complete gradient")
                    torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                    opt.step(list(params));report["optimizer_steps"]+=1
                    require(tensors(m.named_buffers())==frozen,"frozen mutation")
                require(len(opt.count)==395 and set(opt.count.values())=={4},"optimizer coverage")
                require(tensors(m.state_dict().items())!=parent_hash,"no weight update")
            finally:opt.close()
            train_s=time.monotonic()-tic
            report["stage"]="EVAL_"+name;tic=time.monotonic()
            results[name]=evaluate(m,tasks)
            report["arms"][name]=dict(vs_parent=compare(base,results[name]),training_seconds=train_s,evaluation_seconds=time.monotonic()-tic,mean_row_loss=loss_total/8,updates=4,weights_changed=True,frozen_unchanged=True)
            del m,opt,params;gc.collect()
        report["compact_vs_full"]=compare(results["full"],results["compact"])
        report["development_gate"]=gate(report["arms"]["compact"]["vs_parent"],report["compact_vs_full"])
    require(inventory(VOLUME)==before,"original parent changed")
    report.update(parent_unchanged=True,stage="COMPLETE")
    return "R7_DISPOSABLE_ACTUAL_COMPARISON_COMPLETE"

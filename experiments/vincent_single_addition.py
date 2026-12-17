"""Matched disposable single-operation addition diagnostic on original actual parent.
Public generated references, private split screening, no acceptance/persistence."""
import gc, math, shutil, tempfile, time
from decimal import Decimal
from pathlib import Path
from experiments.v9b_round7_prerequisites.curriculum import build, render

STEPS=16
RATE=3e-4
def select_tasks(deny, forbidden, masked, normalize, signature, firewall):
    selected={}
    used=set()
    for split, size in (("train",8),("calibration",4)):
        candidates=[render(t) for t in build(split,1) if t.family=="add"]
        # Fixed identity order, not model loss or correctness.
        for row in sorted(candidates,key=lambda r:r["id"]):
            q=normalize(row["prompt"])
            keys,ok=signature(q)
            if not ok or keys&(deny|used) or masked(q) in forbidden or firewall(q,keys):
                continue
            selected.setdefault(split,[]).append(row)
            used.update(keys)
            if len(selected[split])==size:break
        if len(selected.get(split,[]))!=size:
            raise ValueError("insufficient screened generated references")
    return selected["train"],selected["calibration"]

def run(root,guard,report,lineage):
    import torch
    from torch.nn import functional as F
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from bridge.private_v9b_bundle import inventory,PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy,numeric_answer
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from experiments.v9b_round7_disposable.design import qualification,new_tasks
    from experiments.v9b_round6.data import _Protected,_masked,_normalize
    from experiments.v9b_r3.round45_data_boundary import signatures
    from experiments.v9b_round5.curriculum import make_row
    from experiments.v9b_round5.learning import objective,ARMS
    from experiments.v9b_round7_foundation.design import partition
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.resources import available_memory,memory
    from experiments.v9b_engine.workload import tensors,digest
    GIB=1024**3
    private();require(lineage in ("A","B") and source_exact(root),"source/lane binding")
    before=inventory(VOLUME);require(len(before)==16,"immutable parent inventory")
    report.update(lineage=lineage,scientific_admission=False,acceptance_opened=False,
                  persistent_candidate=False,stage="SCREEN",planned_updates=STEPS,
                  rate=RATE,optimizer_steps=0,generated_reference_diagnostic=True)
    try:
        require(shutil.disk_usage("/tmp").free>=(3*GIB if lineage=="A" else 7409117316+GIB),"scratch capacity")
        tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
        train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
        val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
        hist,ident=build_panels(train,val)
        require(ident["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
        old,_,_=curriculum();structured,_=make_curriculum();dev=new_tasks()
        known={r["messages"][0]["content"] for r in train+val}|{r["prompt"] for r in hist}
        pool=qualification(old,structured,known|{r["prompt"] for r in dev})
        require(len(pool)==90,"qualification identity")
        protected=hist+fresh_tasks(seed=261219,per_family=4)+dev+pool
        firewall=_Protected([t["prompt"] for t in protected])
        deny=set();forbidden=set()
        for i,r in enumerate(train+val):
            if i%32==0:guard()
            q=_normalize(r["messages"][0]["content"])
            keys,ok=signatures(q);deny.update(keys)
            if ok and r["provenance"]["split"]=="validation":forbidden.add(_masked(q))
        fit,cal=select_tasks(deny,forbidden,_masked,_normalize,signatures,firewall.hits)
        def encode(t):
            row=make_row(tok,dict(id=t["id"],messages=[dict(role="user",content=t["prompt"]),dict(role="assistant",content=t["answer"])],
                                 provenance=dict(split="train",source_kind="generated_reference",family="addition")),256)
            require(row is not None,"native sequence")
            return row
        rows=[encode(t) for t in fit];cal_rows=[encode(t) for t in cal]
        require(len({r.key for r in rows+cal_rows})==12 and len({r.ids[:r.prompt] for r in rows+cal_rows})==12,"disjoint identity")
        report["cohort_digest"]=digest([t["id"] for t in fit+cal])
        report["fit_rows"]=8;report["diagnostic_rows"]=4
        del train,val,hist,old,structured,dev,known,pool,protected,deny,forbidden,firewall;gc.collect()
        report["stage"]="RESTORE_CAPACITY";guard()
        report["available_before_restore"]=available_memory()
        require(available_memory()>=(3 if lineage=="A" else 5)*GIB,"restore headroom")
        m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56
                and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059
                and len(list(m.buffers()))==256,"native inventory")
        if lineage=="B":
            from experiments.vincent_b.convert import promote_disposable
            from experiments.vincent_b.stream import GradientSpool
            report["stage"]="CONVERSION_CAPACITY"
            require(available_memory()>=2469705772+GIB,"conversion headroom")
            names={n[:-2] for n,b in m.named_buffers() if n.endswith("_q")}
            c=promote_disposable(m)
            require(c["total"]==617426443 and len(names)==125 and len(list(m.parameters()))==520,"B inventory")
        else:names=set()
        m.requires_grad_(True)
        frozen=tensors(m.named_buffers());params=dict(m.named_parameters());nparams=len(params)
        report["parameters"]=sum(p.numel() for p in params.values());report["trainable_tensors"]=nparams
        @torch.inference_mode()
        def measure(items):
            m.eval();hits=0;n=0;total=0.
            for row in items:
                guard();x=torch.tensor([row.ids]);tags=partition(tok,row.ids,row.prompt)
                z=m(x)["logits"][0,row.prompt-1:-1];y=x[0,row.prompt:]
                require(len(z)==len(y)==len(tags) and torch.isfinite(z).all(),"causal target")
                mask=torch.tensor([v in ("mixed","value") for v in tags],dtype=torch.bool)
                z,y=z[mask],y[mask];require(len(y)>0,"numeric target")
                total+=float(F.cross_entropy(z.float(),y,reduction="sum"));n+=len(y);hits+=int((z.argmax(-1)==y).sum())
            require(n>0 and math.isfinite(total),"numeric metric")
            return dict(n=n,hits=hits,mean_nll=total/n)
        @torch.inference_mode()
        def generate(tasks):
            guard();m.eval();start=time.monotonic()
            outputs=batch_greedy(m,tok,[r["prompt"] for r in tasks],batch_size=2,max_new_tokens=32,progress_check=guard)
            require(len(outputs)==len(tasks),"generation completeness")
            return dict(n=len(tasks),correct=sum(numeric_answer(o["generated_text"])==Decimal(r["expected"]) for o,r in zip(outputs,tasks,strict=True)),seconds=time.monotonic()-start)
        report["stage"]="BASELINE"
        report["before_fit"]=measure(rows);report["before_calibration"]=measure(cal_rows)
        report["before_generated_fit"]=generate(fit[:4]);report["before_generated_calibration"]=generate(cal)
        torch.manual_seed(410)
        with tempfile.TemporaryDirectory(prefix="vincent-single-add-"+lineage+"-") as tmp:
            scratch=Path(tmp);opt=Adam(m,RATE,storage="paged",scratch=scratch)
            spool=None
            try:
                if lineage=="B":spool=GradientSpool(m,scratch)
                report["steps"]=[]
                for i in range(STEPS):
                    report["stage"]="TRAIN"
                    guard();require(available_memory()>=GIB,"step headroom")
                    m.train();m.zero_grad(set_to_none=True);row=rows[i%len(rows)]
                    def backward():
                        loss,ce=objective(m,row,ARMS["control"],i+row.phase,(0,1,2),reference=True)
                        require(bool(torch.isfinite(loss)),"finite objective")
                        loss.backward();return float(ce)
                    start=time.monotonic()
                    if spool is not None:
                        with spool.capture():ce=backward()
                    else:ce=backward()
                    forward_backward=time.monotonic()-start;start=time.monotonic()
                    if spool is not None:
                        nonzero=sum(spool.nonzero.values())
                        former_nonzero=sum(spool.nonzero[k] for k in names)
                        result=spool.step(opt,audit=True);changed=sum(result["changed"].values())
                        former_changed=sum(result["changed"][k] for k in names);norm=result["norm"]
                    else:
                        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()),"complete gradients")
                        nonzero=sum(bool(torch.count_nonzero(p.grad)) for p in params.values())
                        norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True))
                        changed=len(opt.step(list(params),audit=True));former_nonzero=former_changed=0
                    require(len(opt.count)==nparams and set(opt.count.values())=={i+1},"optimizer clocks")
                    require(tensors(m.named_buffers())==frozen,"buffer drift")
                    report["optimizer_steps"]+=1
                    report["steps"].append(dict(step=i+1,ce=ce,norm=norm,nonzero=nonzero,changed=changed,
                        formerly_frozen_nonzero=former_nonzero,formerly_frozen_changed=former_changed,
                        forward_backward_s=forward_backward,optimizer_s=time.monotonic()-start,rss=memory()["rss"]))
                report["stage"]="POST_TRAIN_DIAGNOSTIC"
                report["after_fit"]=measure(rows);report["after_calibration"]=measure(cal_rows)
                report["after_generated_fit"]=generate(fit[:4]);report["after_generated_calibration"]=generate(cal)
            finally:
                if spool is not None:spool.close()
                opt.close()
        report["stage"]="COMPLETE"
        return "VINCENT_"+lineage+"_ACTUAL_SINGLE_ADDITION_DIAGNOSTIC_COMPLETE"
    finally:
        same=inventory(VOLUME)==before;report["parent_unchanged"]=same
        if not same:report["stage"]="PARENT_INTEGRITY"
        require(same,"immutable parent")

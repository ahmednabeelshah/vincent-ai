"""Actual-model foundational diagnostic and disposable four-row microfit.
No sealed data, no external data admission, no durable candidate, no promotion.
"""
import gc,time,tempfile,shutil,hashlib
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from .design import probes,partition,paired,summarize_teacher

def selected_rows(tok,train,val,protected,raw,guard,report):
    # Only selection safety and targeted revalidation; do not repeat the
    # completed 30,509-record semantic audit or real-data reconstruction.
    from experiments.v9b_round7_complete.audit import asset,rows,SYNTH
    from experiments.v9b_round7_complete.semantics import verify
    from experiments.v9b_round7_revision.source_join import key
    from experiments.v9b_round7_learning.semantic import quarantine
    from experiments.v9b_round6.data import _Protected,_masked,_normalize
    from experiments.v9b_r3.round45_data_boundary import signatures
    from experiments.v9b_round5.curriculum import make_row
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from experiments.v9b_round7_pilot.admit import require
    from experiments.v9b_round7_disposable.design import DOMAINS
    firewall=_Protected([t["prompt"] for t in protected])
    deny=set();templates=set()
    for r in val:
        q=r["messages"][0]["content"];deny.update(signatures(q)[0]);templates.add(_masked(_normalize(q)))
    sigs=[];answers=[]
    for i,r in enumerate(train):
        if i%32==0:guard()
        q,a=[x["content"] for x in r["messages"]]
        require(r["provenance"]["split"]=="train" and r["id"]==key(q),"original identity")
        k,ok=signatures(_normalize(q))
        if not ok or "<|vincent_" in q or "<|vincent_" in a:k=set()
        if k&deny or _masked(_normalize(q)) in templates or firewall.hits(_normalize(q),k):deny.update(k)
        sigs.append(k);answers.append(_normalize(a))
    keep,quarantined=quarantine(sigs,answers,deny)
    require(len(keep)+sum(quarantined.values())==len(train),"quarantine conservation")
    report["selection_quarantine"]=quarantined
    source={}
    for s in rows(asset(raw,"data/quant/corpus_v1/train.jsonl.gz",SYNTH),29990):
        k=key(s["prompt"]);require(k not in source,"source ambiguity");source[k]=s
    pools={f:[] for f in DOMAINS}
    # Preselect by complete native width, not outcome, then exact source
    # verification of the shortlisted rows only.
    for i in keep:
        guard();r=train[i]
        if r["provenance"]["source_kind"]!="synthetic_reference":continue
        s=source.get(r["id"])
        if s is None:continue
        f=s.get("family")
        if f not in pools or s.get("meta",{}).get("variant") not in ("funding.single","funding.notional_bps","margin.initial","pnl.taker_fees","pnl.maker_taker","sizing.fixed_fractional","sizing.with_fees"):continue
        q,a=[x["content"] for x in r["messages"]]
        if s["split"]!="train" or s["prompt"]!=q or s["reference"]!=a:raise ValueError("source mismatch")
        answer=s["answer"]
        if not isinstance(answer,str) or numeric_answer("ANSWER: "+answer) is None:continue
        full=deepcopy(r);full["provenance"]["family"]=f
        short=deepcopy(full);short["messages"][1]["content"]="ANSWER: "+answer
        x,y=make_row(tok,full,384),make_row(tok,short,384)
        if x is None or y is None:continue
        require(x.key==y.key and x.ids[:x.prompt]==y.ids[:y.prompt],"matched identity")
        pools[f].append((max(len(x.ids),len(y.ids)),hashlib.sha256(("r7-foundation:"+x.key).encode()).hexdigest(),x,y,s))
    report["selection_capacity"]={f:len(p) for f,p in pools.items()}
    if min(map(len,pools.values()))<1:return []
    selected=[]
    for f in DOMAINS:
        _,_,x,y,s=min(pools[f],key=lambda p:p[:2])
        status,d=verify(s)
        require(status=="verified" and d is not None and d["compact"] is not None and d["answer"]==s["answer"],"targeted independent oracle")
        task=dict(family=f,prompt=s["prompt"],expected=s["answer"])
        selected.append((x,y,task))
    require(len({x.key for x,y,t in selected})==4,"unique microfit")
    report["selected_verified"]=4
    report["selected_width"]=max(len(x.ids) for x,y,t in selected)
    return selected

def run(root,guard,report):
    import torch
    from torch.nn import functional as F
    from bridge.private_v9b_bundle import inventory,PARENT
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_round5.learning import objective,ARMS
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span,classify
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy,numeric_answer
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from experiments.v9b_round7_disposable.design import qualification,new_tasks
    private();require(source_exact(root),"native source pins")
    require(shutil.disk_usage("/tmp").free>=3*1024**3,"scratch capacity")
    before=inventory(VOLUME);require(len(before)==16,"original parent inventory")
    report.update(actual_model=True,scientific_admission=False,sealed_clearance=False,acceptance_opened=False,persistent_candidate=False,stage="DATA")
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    hist,ident=build_panels(train,val)
    require(ident["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    old,oldval,_=curriculum();structured,structval=make_curriculum()
    known={r["messages"][0]["content"] for r in train+val}|{r["prompt"] for r in hist}
    dev=new_tasks();pool=qualification(old,structured,known|{r["prompt"] for r in dev})
    require(len(pool)==90,"failed qualification identity")
    diagnostic=probes(pool);tests=[a for a,b in diagnostic]
    protected=hist+fresh_tasks(seed=261219,per_family=4)+dev+pool
    require(len(protected)<=512,"protected bounds")
    report["diagnostic_n"]=len(tests)
    def model():
        guard();m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059 and len(list(m.buffers()))==256,"native inventory")
        return m
    @torch.inference_mode()
    def measure(m,tasks):
        m.eval();guard()
        out=batch_greedy(m,tok,[t["prompt"] for t in tasks],batch_size=3,max_new_tokens=64,progress_check=guard)
        stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
        counts=Counter();bits=[]
        for t,o in zip(tasks,out,strict=True):
            text=o["generated_text"];cat=classify(text,t["expected"],numeric_answer)
            bits.append(cat=="correct");counts[cat]+=1
            counts["limit_reached"]+=int(o["generated_ids"][-1] not in stop)
            counts["parsed"]+=int(numeric_answer(text) is not None)
        return dict(n=len(bits),correct=sum(bits),categories=dict(counts)),bits
    @torch.inference_mode()
    def teacher(m,task,foreign=None):
        guard();m.eval()
        q=task["prompt"] if foreign is None else foreign["prompt"]
        ids,p=answer_span(tok,q,"ANSWER: "+task["expected"],512)
        names=partition(tok,ids,p)
        x=torch.tensor([ids])
        z=m(x)["logits"][0,p-1:-1];y=x[0,p:]
        require(len(z)==len(y)==len(names) and torch.isfinite(z).all(),"causal target")
        logp=F.log_softmax(z.float(),-1).gather(1,y[:,None]).flatten()
        hit=z.argmax(-1)==y
        d={}
        for i,name in enumerate(names):
            a=d.setdefault(name,dict(n=0,hits=0,nll=0.))
            a["n"]+=1;a["hits"]+=int(hit[i]);a["nll"]-=float(logp[i])
        value=[i for i,n in enumerate(names) if n in ("mixed","value")]
        return d,float(-logp[value].mean())
    with tempfile.TemporaryDirectory(prefix="vincent-r7-foundation-") as tmp:
        scratch=Path(tmp)
        report["stage"]="PARENT_DIAGNOSTIC";m=model();parent_hash=tensors(m.state_dict().items());frozen=tensors(m.named_buffers())
        tic=time.monotonic();g,base=measure(m,tests);report["parent_generation"]=g
        correct=[];wrong=[];sensitivity=[]
        for a,b in diagnostic:
            d,v=teacher(m,a);_,w=teacher(m,a,b)
            correct.append(d);wrong.append(w);sensitivity.append(w-v)
        report["parent_teacher"]=summarize_teacher(correct)
        report["prompt_conditioning"]=dict(n=len(sensitivity),mean_nll_advantage=sum(sensitivity)/len(sensitivity),positive=sum(v>0 for v in sensitivity),nonpositive=sum(v<=0 for v in sensitivity))
        report["parent_diagnostic_seconds"]=time.monotonic()-tic
        require(tensors(m.state_dict().items())==parent_hash,"read-only diagnostic mutation")
        del m;gc.collect()
        report["stage"]="TARGETED_SELECTION";rawpath=scratch/"raw";rawpath.mkdir(mode=0o700)
        raw,source=acquire(rawpath,guard);report["source_custody"]=source
        selected=selected_rows(tok,train,val,protected,raw,guard,report)
        if not selected:
            require(inventory(VOLUME)==before,"parent mutation");report["parent_unchanged"]=True
            return "R7_FOUNDATION_HOLD_TARGETED_CAPACITY"
        del train,val,old,oldval,structured,structval,known,hist,protected;gc.collect()
        train_tasks=[t for x,y,t in selected]
        report["stage"]="PARENT_MICROFIT_BASELINE";m=model()
        require(tensors(m.state_dict().items())==parent_hash,"matched parent")
        g,train_base=measure(m,train_tasks);report["parent_fit_generation"]=g
        report["parent_fit_teacher"]=summarize_teacher([teacher(m,t)[0] for t in train_tasks])
        del m;gc.collect()
        report["arms"]={}
        for name,index in (("full",0),("answer_only",1)):
            report["stage"]="TRAIN_"+name;m=model().train().requires_grad_(True)
            require(tensors(m.state_dict().items())==parent_hash,"matched parent")
            params=dict(m.named_parameters());torch.manual_seed(410)
            adam_dir=scratch/(name+"-adam");adam_dir.mkdir(mode=0o700)
            opt=Adam(m,1e-5,storage="paged",scratch=adam_dir)
            losses=[];norms=[];changed=[];nonzero=[];tic=time.monotonic()
            a=report["arms"][name]=dict(updates=0)
            try:
                for step in range(8):
                    guard();row=selected[step%4][index]
                    m.train();m.zero_grad(set_to_none=True)
                    loss,ce=objective(m,row,ARMS["control"],step+row.phase,(0,1,2),reference=True)
                    require(torch.isfinite(loss),"finite objective");loss.backward()
                    require(all(p.grad is not None for p in params.values()),"complete gradient")
                    nonzero.append(sum(bool(p.grad.count_nonzero()) for p in params.values()))
                    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                    norms.append(float(norm));losses.append(float(ce))
                    changed.append(len(opt.step(list(params),audit=True)))
                    report["optimizer_steps"]+=1;a["updates"]+=1
                    require(tensors(m.named_buffers())==frozen,"frozen mutation")
                require(len(opt.count)==395 and set(opt.count.values())=={8},"optimizer coverage")
                require(tensors(m.state_dict().items())!=parent_hash,"weight update")
            finally:opt.close()
            a.update(first_pass_ce=sum(losses[:4])/4,second_pass_ce=sum(losses[4:])/4,min_nonzero_gradients=min(nonzero),min_changed_tensors=min(changed),mean_preclip_norm=sum(norms)/len(norms),training_seconds=time.monotonic()-tic,weights_changed=True,frozen_unchanged=True)
            report["stage"]="POST_FIT_"+name
            g,got=measure(m,train_tasks);a["fit_generation"]=g;a["fit_paired"]=paired(train_base,got)
            a["fit_teacher"]=summarize_teacher([teacher(m,t)[0] for t in train_tasks])
            report["stage"]="POST_DIAGNOSTIC_"+name
            g,got=measure(m,tests);a["diagnostic_generation"]=g;a["diagnostic_paired"]=paired(base,got)
            a["diagnostic_teacher"]=summarize_teacher([teacher(m,t)[0] for t in tests])
            del m,opt,params;gc.collect()
    require(inventory(VOLUME)==before,"original parent changed")
    report.update(parent_unchanged=True,stage="COMPLETE")
    return "R7_FOUNDATION_DIAGNOSTIC_MICROFIT_COMPLETE"

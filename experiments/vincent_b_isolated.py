"""Process-isolated actual B numerical parity. Two sequential child processes.
Only bounded digest proofs travel via private ephemeral scratch. Original
capacity, numerical, data and parent checks remain authoritative."""
import gc,math,shutil,time,tempfile,json,os,subprocess,sys,resource
from pathlib import Path
from decimal import Decimal

def _run(root,guard,report,phase,proof_path):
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
    from experiments.v9b_round7_rate_actual.selection import select_rows
    from experiments.v9b_round7_foundation.design import partition
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.resources import memory,available_memory
    from experiments.v9b_round5.learning import objective,ARMS
    from experiments.vincent_b.convert import promote_disposable
    from experiments.vincent_b.stream import GradientSpool,digest
    from experiments.v9b_engine.workload import digest as identity_digest
    GIB=1024**3
    private();require(source_exact(root),"native source binding")
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    report.update(actual_model=True,scientific_admission=False,acceptance_opened=False,persistent_candidate=False,promotion_allowed=False,stage="DATA",optimizer_steps=0,reference_steps=0)
    require(shutil.disk_usage("/tmp").free>=7409117316+GIB,"scratch capacity")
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
    def model(prefix):
        report["stage"]=prefix+"_RESTORE_CAPACITY"
        guard();report["available_before_restore"]=available_memory()
        require(report["available_before_restore"]>=5*GIB,"restore headroom")
        report["stage"]=prefix+"_RESTORE"
        m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56 and len(list(m.parameters()))==395,"native inventory")
        report["stage"]=prefix+"_CONVERSION_CAPACITY"
        report["available_before_conversion"]=available_memory()
        require(report["available_before_conversion"]>=2469705772+GIB,"conversion headroom")
        report["stage"]=prefix+"_CONVERSION"
        names={n[:-2] for n,b in m.named_buffers() if n.endswith("_q")}
        c=promote_disposable(m)
        require(c["total"]==617426443 and len(names)==125 and len(list(m.parameters()))==520,"B inventory")
        return m,names
    @torch.inference_mode()
    def measure(m,items):
        m.eval();n=0;total=0.;hits=0
        for _,_,task in items:
            guard();ids,p=answer_span(tok,task["prompt"],"ANSWER: "+task["expected"],512)
            tags=partition(tok,ids,p);x=torch.tensor([ids])
            z=m(x)["logits"][0,p-1:-1];y=x[0,p:]
            require(len(z)==len(y)==len(tags) and torch.isfinite(z).all(),"causal target")
            mask=torch.tensor([v in ("mixed","value") for v in tags],dtype=torch.bool)
            z,y=z[mask],y[mask];require(len(y)>0,"numeric target")
            total+=float(F.cross_entropy(z.float(),y,reduction="sum"));n+=len(y)
            hits+=int((z.argmax(-1)==y).sum())
        require(n>0 and math.isfinite(total),"numeric nll")
        return dict(n=n,hits=hits,mean_nll=total/n)
    def generate(m,tasks):
        guard();m.eval();t=time.monotonic()
        out=batch_greedy(m,tok,[a["prompt"] for a in tasks],batch_size=2,max_new_tokens=64,progress_check=guard)
        require(len(out)==len(tasks),"complete decode")
        return [numeric_answer(o["generated_text"])==Decimal(a["expected"]) for o,a in zip(out,tasks,strict=True)],time.monotonic()-t
    def one(m,opt,row,i,spool,names,audit):
        prefix="REFERENCE" if spool is None else "SPOOL"
        report["stage"]=prefix+"_GRADIENT_CAPACITY"
        guard();m.train();m.zero_grad(set_to_none=True)
        report["available_before_backward"]=available_memory()
        if spool is None:
            require(available_memory()>=2469705772+GIB,"dense gradient reference capacity")
        else:require(available_memory()>=GIB,"spool capacity")
        def backward():
            loss,ce=objective(m,row,ARMS["control"],i+row.phase,(0,1,2),reference=True)
            require(bool(torch.isfinite(loss)),"finite loss");loss.backward()
            return float(loss.detach()),float(ce)
        report["stage"]=prefix+"_BACKWARD_CAPTURE"
        t=time.monotonic()
        if spool is None:loss,ce=backward()
        else:
            with spool.capture():loss,ce=backward()
        btime=time.monotonic()-t;rss=memory()["rss"]
        report["stage"]=prefix+"_GRADIENT_AUDIT"
        params=dict(m.named_parameters())
        if spool is None:
            require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()),"reference gradients")
            raw={n:digest(p.grad) for n,p in params.items()}
            nonzero=sum(bool(torch.count_nonzero(p.grad)) for p in params.values())
            former=sum(bool(torch.count_nonzero(params[n].grad)) for n in names)
            report["stage"]=prefix+"_CLIP_OPTIMIZER"
            t=time.monotonic()
            norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True))
            clipped={n:digest(p.grad) for n,p in params.items()}
            changed=opt.step(list(params),audit=True);count=len(changed);former_changed=len(set(changed)&names)
        else:
            raw=dict(spool.hashes) if audit else {}
            nonzero=sum(spool.nonzero.values());former=sum(spool.nonzero[n] for n in names)
            report["stage"]=prefix+"_CLIP_OPTIMIZER"
            t=time.monotonic();r=spool.step(opt,audit=True)
            norm=r["norm"];clipped=r["clipped"] if audit else {}
            count=sum(r["changed"].values());former_changed=sum(r["changed"][n] for n in names)
        stime=time.monotonic()-t
        report["stage"]=prefix+"_CLOCKS"
        require(len(opt.count)==520 and set(opt.count.values())=={i+1},"optimizer clocks")
        report["stage"]=prefix+"_PROOF_READBACK"
        proof=dict(loss=loss,ce=ce,norm=norm,raw=raw,clipped=clipped,weights=tensors(m.state_dict().items()),moments=tensors(opt.items()),clocks=dict(opt.count),rng=tensors([("rng",torch.random.get_rng_state())])) if audit else None
        return proof,dict(step=i+1,ce=ce,norm=norm,nonzero=nonzero,formerly_frozen_nonzero=former,changed=count,formerly_frozen_changed=former_changed,forward_backward_s=btime,optimizer_s=stime,rss_after_backward=rss)
    with tempfile.TemporaryDirectory(prefix="vincent-b-learning-") as tmp:
        scratch=Path(tmp);rawpath=scratch/"raw";rawpath.mkdir(mode=0o700)
        report["stage"]="TRAIN_ONLY_SELECTION"
        raw,custody=acquire(rawpath,guard);report["source_custody"]=custody
        fit,cal=select_rows(tok,train,val,protected,raw,guard,report)
        require(len(fit)==len(cal)==4,"screened training capacity")
        del train,val,hist,old,structured,known,dev,pool,protected,raw;gc.collect()
        report["fit_tokens_per_pass"]=sum(len(x[1].ids)-x[1].prompt for x in fit)
        report["max_fit_width"]=max(len(x[1].ids) for x in fit)
        fit_identity=identity_digest([[x[1].key,list(x[1].ids),x[1].prompt] for x in fit])
        tasks=[x[2] for x in cal[:2]]
        report["baseline_source_run"]=82693068350132
        if phase=="reference":
            report["stage"]="DENSE_REFERENCE"
            m,names=model("REFERENCE");parent_hash=tensors(m.state_dict().items())
            torch.manual_seed(410)
            d=scratch/"ref";d.mkdir(mode=0o700);opt=Adam(m,3e-4,storage="paged",scratch=d)
            proofs=[];report["reference"]=[]
            try:
                for i in range(2):
                    p,r=one(m,opt,fit[i][1],i,None,names,True)
                    proofs.append(p);report["reference"].append(r);report["reference_steps"]+=1
            finally:opt.close()
            del opt,m;gc.collect();shutil.rmtree(d)
            require(inventory(VOLUME)==before,"immutable reference parent")
            write_json(proof_path,dict(parent_hash=parent_hash,fit_identity=fit_identity,proofs=proofs))
            report["parent_unchanged"]=True;report["stage"]="REFERENCE_COMPLETE"
            return "REFERENCE_COMPLETE"
        report["stage"]="REFERENCE_PROOF_READ"
        proof=read_json(proof_path)
        require(set(proof)=={"parent_hash","fit_identity","proofs"} and proof["fit_identity"]==fit_identity and len(proof["proofs"])==2,"reference proof identity")
        proofs=proof["proofs"]
        report["stage"]="SPOOL_PARENT_MATCH"
        m,names=model("SPOOL")
        require(tensors(m.state_dict().items())==proof["parent_hash"],"matched B parent")
        torch.manual_seed(410)
        report["stage"]="SPOOL_INIT"
        d=scratch/"spill";d.mkdir(mode=0o700);opt=Adam(m,3e-4,storage="paged",scratch=d);spool=GradientSpool(m,d)
        report["steps"]=[]
        try:
            for i in range(8):
                p,r=one(m,opt,fit[i%4][1],i,spool,names,i<2)
                report["steps"].append(r);report["optimizer_steps"]+=1
                if i<2:
                    report["stage"]="SPOOL_PARITY"
                    mismatches=[k for k in proofs[i] if p[k]!=proofs[i][k]]
                    if mismatches:report["stage"]="SPOOL_PARITY_"+mismatches[0].upper()
                    require(not mismatches,"actual gradient spool parity")
                if i==1:report["actual_two_step_exact"]=True;report["stage"]="B_LEARNING"
            report["stage"]="TRAINING_ONLY_CALIBRATION"
            report["after_fit"]=measure(m,fit);report["after_calibration"]=measure(m,cal)
            after,seconds=generate(m,tasks)
            report["after_generated"]=dict(n=len(after),correct=sum(after),seconds=seconds)
        finally:spool.close();opt.close()
        del opt,spool,m;gc.collect()
    require(inventory(VOLUME)==before,"immutable parent")
    report["parent_unchanged"]=True;report["stage"]="COMPLETE"
    return "VINCENT_B_ACTUAL_TRAIN_ONLY_LEARNING_COMPLETE"


# A worker cannot write a public or persistent candidate. This bounded scratch
# transport contains only hashes and scalar numerical evidence.
CAP=2*1024**2
def write_json(path,value):
    data=json.dumps(value,sort_keys=True,allow_nan=False).encode()
    if not 0<len(data)<=CAP:raise ValueError("proof size")
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())

def read_json(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,"rb") as f:
        data=f.read(CAP+1)
    if not 0<len(data)<=CAP:raise ValueError("proof size")
    return json.loads(data)

def invoke_worker(root,phase,proof_path,result_path,deadline):
    if phase not in ("reference","spool"):raise ValueError("worker phase")
    remain=deadline-time.monotonic()
    if remain<=0:raise TimeoutError("application bound")
    cmd=[sys.executable,"-m","experiments.vincent_b_isolated",phase,str(proof_path),str(result_path),str(deadline)]
    p=subprocess.run(cmd,cwd=root,timeout=remain,check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if p.returncode!=0 or not result_path.is_file():
        raise RuntimeError("worker failed before receipt")
    obj=read_json(result_path)
    if set(obj)!={"phase","status","metrics"} or obj["phase"]!=phase or not isinstance(obj["metrics"],dict):
        raise ValueError("worker receipt identity")
    return obj

def worker(phase,proof_path,result_path,deadline):
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from bridge.private_v9b_bundle import inventory
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics=dict(actual_model=True,optimizer_steps=0,reference_steps=0,stage="WORKER_PRIVATE_BOUNDARY",promotion_allowed=False,acceptance_opened=False,persistent_candidate=False)
    def guard():
        if time.monotonic()>=deadline:raise TimeoutError("application bound")
    start=time.monotonic()
    try:
        private();before=inventory(VOLUME)
        try:
            metrics["stage"]="WORKER_PREFLIGHT"
            metrics["cpu_threads"]=preflight()
            status=_run(Path.cwd(),guard,metrics,phase,proof_path)
        finally:
            same=inventory(VOLUME)==before
            metrics["parent_unchanged"]=same
            if not same:metrics["stage"]="PARENT_INTEGRITY"
            require(same,"immutable parent")
    except Exception as e:
        status="VINCENT_B_ISOLATED_HOLD_"+metrics["stage"]+"_"+type(e).__name__
    metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write_json(result_path,dict(phase=phase,status=status,metrics=metrics))

def run(root,guard,report,deadline):
    from experiments.v9b_round7_pilot.admit import VOLUME,require,private
    from bridge.private_v9b_bundle import inventory
    private();before=inventory(VOLUME)
    try:
        with tempfile.TemporaryDirectory(prefix="vincent-b-isolated-") as tmp:
            p=Path(tmp);proof=p/"proof.json"
            report["stage"]="REFERENCE_CHILD"
            guard();ref=invoke_worker(root,"reference",proof,p/"reference.json",deadline)
            report["reference_worker"]=ref["metrics"]
            report["reference_steps"]=ref["metrics"].get("reference_steps",0)
            if ref["status"]!="REFERENCE_COMPLETE":return ref["status"]
            require(report["reference_steps"]==2 and ref["metrics"].get("parent_unchanged") is True,"reference completion")
            # subprocess.run has waited for the child to exit; its entire
            # address space is gone before we admit the second model.
            report["stage"]="SPOOL_CHILD"
            guard();spool=invoke_worker(root,"spool",proof,p/"spool.json",deadline)
            report["spool_worker"]=spool["metrics"]
            report["optimizer_steps"]=spool["metrics"].get("optimizer_steps",0)
            report["actual_two_step_exact"]=spool["metrics"].get("actual_two_step_exact",False)
            report["stage"]=spool["metrics"].get("stage","SPOOL_CHILD")
            return spool["status"]
    finally:
        same=inventory(VOLUME)==before
        report["parent_unchanged"]=same
        if not same:report["stage"]="PARENT_INTEGRITY"
        require(same,"immutable parent")

if __name__=="__main__":
    if len(sys.argv)!=5 or sys.argv[1] not in ("reference","spool"):
        raise SystemExit(2)
    worker(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),float(sys.argv[4]))

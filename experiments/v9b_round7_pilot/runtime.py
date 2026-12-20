"""Bounded actual pilot, gated by authenticated approval and a reviewed exact
Round8 adapter. Reference objective, native Adam and DurableJournal authoritative.
No public access or automatic submission."""
import gc,json,resource,tempfile,time,uuid,shutil
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from .admit import VOLUME,PARENT_ID,RECOVERY_SOURCE,require,digest

def preflight():
    import os
    from experiments.v9b_r3.cpu_runtime import available_threads,preflight
    n=available_threads(4)
    if hasattr(os,"sched_setaffinity"):os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:n])
    os.environ.update(CUDA_VISIBLE_DEVICES="",NUMBA_THREADING_LAYER="workqueue",OMP_NUM_THREADS=str(n),MKL_NUM_THREADS=str(n),NUMBA_NUM_THREADS=str(n),OPENBLAS_NUM_THREADS="1")
    require(preflight()==n,"CPU preflight")
    import torch,numpy,numba,llvmlite,safetensors
    torch.use_deterministic_algorithms(True);numba.set_num_threads(n)
    require((torch.__version__.split("+")[0],numpy.__version__,numba.__version__,llvmlite.__version__,safetensors.__version__)==("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"),"dependency drift")
    return n

def preflight_unified_actual():
    """Minimal deterministic CPU admission for unified_native_child.

    Do not call the broad Round3 preflight here: it imports the retired
    vincent.fusion_research.quant_adapters package, which this isolated
    LM-head baseline does not use.
    """
    import os
    from experiments.v9b_r3.cpu_runtime import available_threads

    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        NUMBA_THREADING_LAYER="workqueue",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        NUMBA_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    threads = available_threads(4)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:threads])
    require(threads == 4, "unified baseline requires four CPU threads")

    import torch
    import numpy
    import numba
    import llvmlite
    import safetensors

    require(torch.version.cuda is None and not torch.cuda.is_available(), "CPU-only PyTorch build required")
    require(
        (
            torch.__version__.split("+")[0],
            numpy.__version__,
            numba.__version__,
            llvmlite.__version__,
            safetensors.__version__,
        ) == ("2.11.0", "2.2.6", "0.61.2", "0.44.0", "0.7.0"),
        "unified baseline dependency drift",
    )
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    numba.set_num_threads(threads)
    return threads


def run(dbutils,g,lease,root,report):
    from .data import load
    report["stage"]="CPU_PREFLIGHT"
    threads=preflight()
    import torch
    from bridge import checkpoint_custody as c
    from bridge.private_v9b_bundle import PARENT,inventory
    from experiments.v9b_engine.checkpoint import Journal
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.durable_fit import DurableJournal
    from experiments.v9b_engine.workload import tensors,digest as native_digest
    from experiments.v9b_round5.learning import objective,ARMS
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy,numeric_answer
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from decimal import Decimal
    # Explicit native-reference mode uses the byte-pinned recovered objective.
    # The Round8 optimized profile remains held; no automatic fallback.
    from experiments.v9b_round7_pilot.round8_adapter import exact_session,verify_adapter
    require(verify_adapter(g,root) is True,"unverified exact adapter")
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    require(shutil.disk_usage("/tmp").free>=6*1024**3,"scratch")
    tok=VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
    audit,schedule,tasks=load(tok,g,lease)
    def make_tr(m,scratch):
        params=dict(m.named_parameters())
        return SimpleNamespace(m=m,params=params,opt=Adam(m,1e-5,storage="paged",scratch=scratch),
                               groups=[list(params)],policy=SimpleNamespace(schedule="full"),completed=0,ready=True,bad=False)
    def model():
        lease();m,t,_=restore_expanded_checkpoint(VOLUME/PARENT)
        require(t.sha256()==tok.sha256() and len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56
                and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059 and len(list(m.buffers()))==256,"model inventory")
        return m.train().requires_grad_(True)
    def evaluate(m):
        lease()
        out=batch_greedy(m,tok,[t["prompt"] for t in tasks],max_new_tokens=64,batch_size=3,progress_check=lease)
        return [numeric_answer(o["generated_text"])==Decimal(t["expected"]) for t,o in zip(tasks,out,strict=True)]
    def compare(a,b):
        out={}
        for i,k in enumerate(("retention","transfer","composition")):
            x=a[12*i:12*(i+1)];y=b[12*i:12*(i+1)]
            out[k]=dict(correct=sum(y),wins=sum(not p and q for p,q in zip(x,y)),losses=sum(p and not q for p,q in zip(x,y)),n=12)
        return out
    report.update(actual_model=True,optimizer_steps=0,cpu_threads=threads,audit=audit,arms={},promotion_allowed=False,stage="RESTORE",execution_profile=g["plan"].get("execution_profile","round8_exact"))
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="vincent-r7-pilot-") as tmp:
        scratch=Path(tmp)
        # Read exact original native recovery state once into owner-only scratch.
        cdoc=c.verify(c.VolumeStore(),PARENT_ID)
        require(cdoc["source"]==RECOVERY_SOURCE and cdoc["step"]==1,"recovered identity")
        saved=scratch/"source"
        c.restore(c.VolumeStore(),PARENT_ID,saved)
        recovered=json.loads((saved/"manifest.json").read_text())
        recovery_binding=recovered["identity"]
        def fork(tag):
            lease();m=model()
            tr=make_tr(m,scratch/(tag+"-restore"))
            try:
                with Journal(scratch/(tag+"-old"),recovery_binding) as log:
                    dest=log.path/("g-000000000001-"+uuid.uuid4().hex)
                    shutil.copytree(saved,dest)
                    require(log.restore(tr) is not None and tr.completed==1 and len(tr.opt.count)==395,"native restore")
                identity=tensors(m.state_dict().items())
            finally:tr.opt.close()
            # New scientific fork intentionally uses fresh matched optimizer.
            return m,identity
        report["stage"]="PARENT_EVAL"
        m,parent_hash=fork("parent");t=time.monotonic();parent=evaluate(m)
        report["parent"]=compare(parent,parent);report["parent_eval_s"]=time.monotonic()-t
        require(all(parent[:12]),"parent retention qualification")
        frozen=tensors(m.named_buffers());del m;gc.collect()
        remaining=g["github_admission"]["remaining_transfer_bytes"];capacity=g["volume_admission"]["remaining_bytes"]
        answers={}
        for name,index in (("full",0),("compact",1)):
            report["stage"]="FORK_"+name
            m,got=fork(name);require(got==parent_hash,"matched parent")
            torch.manual_seed(410);tr=make_tr(m,scratch/(name+"-adam"))
            binding=native_digest(["round7-curriculum-v1",PARENT_ID,parent_hash,g["source"],g["plan"]["experiment_digest"],name,g["plan"]["curriculum_digest"],tok.sha256(),410,"paged-reference"])
            gh=dict(g["github_admission"],remaining_transfer_bytes=remaining)
            vol=dict(g["volume_admission"],remaining_bytes=capacity)
            try:
                t=time.monotonic()
                with DurableJournal(scratch/(name+"-journal"),binding,g["source"],vol,github_admission=gh,secret_reader=dbutils.secrets.get) as log:
                    require(log.restore(tr) is None,"existing fork; reconcile, never repeat")
                    report["stage"]="TRAIN_"+name
                    with exact_session(m,g,root):
                        for pair,replay in schedule:
                            lease();m.train();m.zero_grad(set_to_none=True)
                            for row in (pair[index],replay):
                                loss,_=objective(m,row,ARMS["control"],tr.completed+row.phase,(0,1,2),reference=True)
                                require(torch.isfinite(loss),"loss")
                                (loss/2).backward()
                            require(all(p.grad is not None for p in tr.params.values()),"missing grad")
                            torch.nn.utils.clip_grad_norm_(list(tr.params.values()),1.,foreach=False,error_if_nonfinite=True)
                            tr.opt.step(list(tr.params));tr.completed+=1;report["optimizer_steps"]+=1
                            require(tensors(m.named_buffers())==frozen,"buffer drift")
                    report["stage"]="EVAL_"+name
                    train_s=time.monotonic()-t;t=time.monotonic();answers[name]=evaluate(m);eval_s=time.monotonic()-t
                    require(tr.completed==4 and len(tr.opt.count)==395 and set(tr.opt.count.values())=={4},"optimizer coverage")
                    report["stage"]="PUBLISH_"+name
                    lease();t=time.monotonic()
                    log.save(tr,{"experiment":"round7-curriculum-v1","arm":name,"step":4})
                    require(len(log.github_published)==1 and len(log.published)==1,"durability")
                    remaining=log.github.remaining;capacity=log.remaining
                    report["arms"][name]=dict(vs_parent=compare(parent,answers[name]),train_s=train_s,eval_s=eval_s,checkpoint_s=time.monotonic()-t,
                        release_id=log.github.rel["id"],updates=4)
            finally:tr.opt.close()
            del tr,m;gc.collect()
        report["stage"]="COMPARE"
        report["compact_vs_full"]=compare(answers["full"],answers["compact"])
        v=report["arms"]["compact"]["vs_parent"];w=report["compact_vs_full"]
        report["scientific_gate"]=v["retention"]["losses"]==w["retention"]["losses"]==0 and v["transfer"]["correct"]>report["parent"]["transfer"]["correct"] and w["transfer"]["wins"]>w["transfer"]["losses"] and v["composition"]["losses"]==w["composition"]["losses"]==0
        report["transfer_bytes_charged"]=g["github_admission"]["remaining_transfer_bytes"]-remaining
    require(inventory(VOLUME)==before,"original parent changed")
    report.update(parent_unchanged=True,elapsed_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    report["stage"]="COMPLETE"
    return report

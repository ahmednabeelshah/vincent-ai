# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Private disposable actual B first engineering step. No quality claim, no candidate."""
import gc,hashlib,json,os,resource,shutil,sys,tempfile,time
from pathlib import Path
PINS={"experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","experiments/vincent_b/inventory.py":"bd5dab2d72475a6df4a2542aa8c08b7961592cd7","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/v9b_round5/learning.py":"a62fcc3789f523866bf31880419fe5d4291417f5","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/runtime.py":"d66875ea8f1a46c23beb68f235757d4a1131ff16","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","vincent/neural_fusion/expanded_fusion.py":"4a9e863115766f34bdee95b14a821bebe194781d","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f"}
GIB=1024**3
start=time.monotonic()
metrics=dict(actual_model=True,optimizer_steps=0,persistent_candidate=False,acceptance_opened=False,stage="PRIVATE_BOUNDARY")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def guard():
    require(time.monotonic()-start<1800,"application bound")
before=None
try:
    require(os.getenv("GITHUB_ACTIONS")!="true" and os.getenv("VINCENT_CPU_PROFILE")!="github-public","private only")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/vincent_b/stream.py").is_file())
    metrics["stage"]="SOURCE"
    for name,want in PINS.items():
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),"source path")
        b=p.read_bytes()
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()==want,"source binding")
    metrics["verified_source_files"]=len(PINS)
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import private,VOLUME
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics["cpu_threads"]=preflight()
    import torch
    from torch.nn import functional as F
    from bridge.private_v9b_bundle import PARENT,inventory,MANIFEST
    from experiments.v9b_engine.resources import available_memory,memory
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import stress
    from experiments.v9b_round5.learning import layers
    from experiments.vincent_b.convert import promote_disposable
    from experiments.vincent_b.stream import GradientSpool
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    before=inventory(VOLUME)
    require(len(before)==16,"parent inventory")
    metrics["parent_manifest_sha256"]=MANIFEST
    metrics["stage"]="CAPACITY_RESTORE"
    metrics["initial_available_bytes"]=available_memory()
    metrics["initial_scratch_bytes"]=shutil.disk_usage("/tmp").free
    require(available_memory()>=5*GIB,"restore headroom")
    guard();t=time.monotonic()
    m,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
    metrics["restore_seconds"]=time.monotonic()-t
    require(len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56,"native topology")
    require(len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059,"A inventory")
    x,y=stress(1,12,261217)
    m.eval()
    def logits():
        with torch.no_grad():
            h,_=layers(m,x,(),False)
            return m.lm_head(h)
    metrics["stage"]="CONVERSION"
    baseline=logits()
    formerly={n[:-2] for n,b in m.named_buffers() if n.endswith("_q")}
    metrics["available_before_conversion"]=available_memory()
    require(available_memory()>=2469705772+GIB,"conversion headroom")
    guard();t=time.monotonic()
    converted=promote_disposable(m)
    metrics["conversion_seconds"]=time.monotonic()-t
    metrics["conversion"]=converted
    require(converted["total"]==617426443 and converted["added_tensors"]==125 and len(list(m.parameters()))==520,"B inventory")
    require(len(formerly)==125 and formerly.issubset(dict(m.named_parameters())),"promoted identity")
    metrics["initial_logits_exact"]=bool(torch.equal(baseline,logits()))
    require(metrics["initial_logits_exact"],"initial parity")
    del baseline;gc.collect()
    metrics["native_banks"]=27;metrics["native_expansion_blocks"]=56
    metrics["stage"]="CAPACITY_UPDATE"
    metrics["available_after_conversion"]=available_memory()
    metrics["resident_after_conversion"]=memory()["rss"]
    require(available_memory()>=2*GIB,"activation and optimizer headroom")
    require(shutil.disk_usage("/tmp").free>=7409117316+GIB,"scratch headroom")
    guard();m.train()
    with tempfile.TemporaryDirectory(prefix="vincent-b-step-") as d:
        opt=Adam(m,3e-4,storage="paged",scratch=d)
        spool=GradientSpool(m,d)
        try:
            metrics["stage"]="BACKWARD"
            t=time.monotonic()
            with spool.capture():
                h,aux=layers(m,x,(0,1,2),True)
                z=m.lm_head(h)[:,:-1]
                loss=F.cross_entropy(z.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))+.01*aux/len(m.layers)
                require(bool(torch.isfinite(loss)),"loss")
                loss.backward()
            metrics["forward_backward_spill_seconds"]=time.monotonic()-t
            metrics["before_loss"]=float(loss.detach())
            del h,aux,z,loss
            metrics["gradient_tensors"]=len(spool.hashes)
            metrics["nonzero_gradient_tensors"]=sum(spool.nonzero.values())
            metrics["formerly_frozen_nonzero"]=sum(spool.nonzero[n] for n in formerly)
            metrics["gradient_scratch_bytes"]=spool.size
            metrics["rss_after_backward"]=memory()["rss"]
            guard();metrics["stage"]="OPTIMIZER"
            require(available_memory()>=GIB,"optimizer headroom")
            t=time.monotonic();r=spool.step(opt)
            metrics["optimizer_seconds"]=time.monotonic()-t
            metrics["optimizer_steps"]=1
            metrics["optimizer_tensor_updates"]=len(opt.count)
            metrics["changed_tensors"]=sum(r["changed"].values())
            metrics["formerly_frozen_changed"]=sum(r["changed"][n] for n in formerly)
            metrics["gradient_norm"]=r["norm"]
            metrics["clip_coefficient"]=r["coef"]
            metrics["paged_moment_bytes"]=opt.max_state
            metrics["moment_readback_tensors"]=sum(1 for _ in opt.items())
            require(set(opt.count.values())=={1} and len(opt.count)==520 and metrics["moment_readback_tensors"]==1040,"optimizer coverage")
        finally:
            spool.close();opt.close()
    guard();metrics["stage"]="POST_STEP";m.eval()
    with torch.no_grad():
        h,aux=layers(m,x,(),False)
        z=m.lm_head(h)[:,:-1]
        metrics["after_loss"]=float(F.cross_entropy(z.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))+.01*aux/len(m.layers))
    metrics["full_gradient_and_displacement_gate"]=metrics["nonzero_gradient_tensors"]==metrics["changed_tensors"]==520 and metrics["formerly_frozen_nonzero"]==metrics["formerly_frozen_changed"]==125
    status="VINCENT_B_ACTUAL_STEP_COMPLETE" if metrics["full_gradient_and_displacement_gate"] else "VINCENT_B_ACTUAL_STEP_HOLD_COVERAGE"
except Exception as exc:
    status="VINCENT_B_HOLD_"+metrics["stage"]+"_"+type(exc).__name__
finally:
    if before is not None:
        try:metrics["parent_unchanged"]=inventory(VOLUME)==before
        except Exception:metrics["parent_unchanged"]=False
        if not metrics["parent_unchanged"]:status="VINCENT_B_HOLD_PARENT_VERIFICATION"
metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))

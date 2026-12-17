# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Actual V9B private CPU engineering parity only. No candidate publication.
Admission requires native tokenizer and all CPU kernel contract tests."""
import gc
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from contextlib import nullcontext

os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["NUMBA_THREADING_LAYER"]="workqueue"
start=time.monotonic()
stage="ADMISSION"
metrics={"promotable":False,"optimizer_steps":0}
def guard():
    if time.monotonic()-start>1500:
        raise TimeoutError("bounded engineering run")

try:
    if os.environ.get("GITHUB_ACTIONS")=="true":
        raise RuntimeError("private execution denied")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"bridge/private_v9b_bundle.py").is_file()
              and (p/"experiments/v9b_r3/private_cpu_parity.py").is_file())
    sys.path.insert(0,str(root))
    from experiments.v9b_r3.cpu_runtime import preflight
    threads=preflight()
    import torch
    import numpy,numba,llvmlite,safetensors
    if (torch.__version__.split("+")[0],numpy.__version__,numba.__version__,
        llvmlite.__version__,safetensors.__version__)!=("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"):
        raise RuntimeError("dependency drift")
    torch.use_deterministic_algorithms(True)
    numba.set_num_threads(threads)
    from bridge.private_v9b_bundle import inventory,PARENT
    from experiments.v9b_r3.private_cpu_parity import paired_decode,parity_fields
    from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy,fused_dequant
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_r3.round45_data_boundary import select_rows, deny_keys, remaining_prompts
    from experiments.v9b_round5.learning import objective,ARMS
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks,batch_greedy
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    volume=Path("/Volumes/workspace/default/vincent_checkpoints")
    stage="CHECKPOINT"
    before=inventory(volume)
    if len(before)!=16:
        raise ValueError("checkpoint inventory")
    metrics["parent_files_verified"]=len(before)
    metrics["cpu_threads"]=threads
    def load():
        guard()
        m,t,_=restore_expanded_checkpoint(volume/PARENT)
        if (len(m.peer_ids)!=27 or sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))!=56
            or len(list(m.parameters()))!=395 or sum(p.numel() for p in m.parameters())!=73586059
            or len(list(m.buffers()))!=256 or len(m.state_dict())!=645):
            raise ValueError("model inventory")
        return m,t
    stage="RESTORE_INFERENCE"
    model,tok=load()
    dev=fresh_tasks(seed=261219,per_family=4)
    prompts=remaining_prompts(dev)
    # Run the independent untouched 27 cases first. No historical nine repeated.
    stage="DECODE_REMAINING"
    original=tensors(model.state_dict().items())
    with torch.inference_mode():
        # Three groups of nine keep the prior proven memory envelope.
        reports=[]
        for i in range(0,len(prompts),9):
            report={}
            paired_decode(model,tok,prompts[i:i+9],batch_greedy,exact_batch_greedy,guard,report=report)
            reports.append(report)
        decode=dict(exact=all(x["exact"] for x in reports),
                    incremental_used=all(x["incremental_used"] for x in reports),
                    exact_cases=sum(x["exact_cases"] for x in reports),
                    cases=sum(x["cases"] for x in reports),
                    reference_seconds=sum(x["reference_seconds"] for x in reports),
                    incremental_seconds=sum(x["incremental_seconds"] for x in reports),
                    fallback_count=sum(x["fallback_count"] for x in reports))
    metrics["decode"]=decode
    if tensors(model.state_dict().items())!=original:
        raise ValueError("inference mutation")
    del model
    gc.collect()
    # Distinct failure stages; all pinned identities and private split guards remain.
    stage="CORPUS_LOAD"
    train,receipt=load_verified_trading_corpus(volume/"native_unification_inputs_v2/corpus")
    metrics["train_rows_verified"]=len(train)
    stage="VALIDATION_LOAD"
    val,_=load_pinned_validation(volume/"native_unification_inputs_v2/validation")
    metrics["validation_rows_verified"]=len(val)
    stage="HISTORICAL_PANEL"
    historical,identity=build_panels(train,val)
    if identity["task_sha256"]!="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec":
        raise ValueError("historical identity")
    metrics["historical_identity_verified"]=True
    stage="DENY_KEYS"
    deny=deny_keys(historical+dev,val)
    stage="MATCHED_ROWS"
    row_stats={}
    metrics["row_selection"]=row_stats
    rows=select_rows(tok,train,deny,guard,stats=row_stats)
    metrics["matched_training_rows"]=len(rows)
    metrics["semantic_screen_applied"]=True
    del tok,train,val,historical,dev,deny
    gc.collect()
    stage="TRAINING_PARITY"
    # Use identical reentrant FP32 objective for all three arms. Only the
    # dequantization kernel or optimizer storage changes, one variable at a time.
    def arm(mode,expected=None):
        m,tok=load()
        m.train().requires_grad_(True)
        params=dict(m.named_parameters())
        frozen=tensors(m.named_buffers())
        initial=tensors(params.items())
        torch.manual_seed(261220)
        results=[]
        times=[]
        setup=0.
        active=True
        exact=True
        with tempfile.TemporaryDirectory(prefix="vincent-private-parity-") as scratch:
            paged=Adam(m,1e-5,storage="paged",scratch=scratch) if mode=="paged" else None
            opt=None if paged else torch.optim.AdamW(list(params.values()),lr=1e-5,
                        weight_decay=.01,foreach=False,fused=False)
            try:
                t=time.monotonic()
                ctx=fused_dequant(m,threads=threads) if mode=="fused" else nullcontext({"enabled":True})
                with ctx as info:
                    setup=time.monotonic()-t
                    active=bool(info["enabled"])
                    wrapped_methods=int(info.get("wrapped_methods",0))
                    compile_seconds=float(info.get("compile_seconds",0.0))
                    if active:
                        for i,row in enumerate(rows):
                            guard()
                            m.zero_grad(set_to_none=True)
                            t=time.monotonic()
                            loss,_=objective(m,row,ARMS["control"],i+row.phase,
                                             (0,1,2),reference=True)
                            if not torch.isfinite(loss):
                                raise ValueError("nonfinite loss")
                            loss.backward()
                            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                            train_seconds=time.monotonic()-t
                            if not all(p.grad is not None for p in params.values()):
                                raise ValueError("disconnected gradient")
                            grad=tensors((n,p.grad) for n,p in params.items())
                            t=time.monotonic()
                            if paged:
                                paged.step(list(params))
                            else:
                                opt.step()
                            opt_seconds=time.monotonic()-t
                            if paged:
                                mean=tensors((n,paged.read(n)[0]) for n in params)
                                variance=tensors((n,paged.read(n)[1]) for n in params)
                                steps=[paged.count[n] for n in params]
                            else:
                                mean=tensors((n,opt.state[p]["exp_avg"]) for n,p in params.items())
                                variance=tensors((n,opt.state[p]["exp_avg_sq"]) for n,p in params.items())
                                steps=[int(opt.state[p]["step"]) for p in params.values()]
                            record=dict(loss=float(loss.detach()),gradient=grad,weight=tensors(params.items()),
                                        mean=mean,variance=variance,steps=steps,frozen=tensors(m.named_buffers()),
                                        rng=tensors([("rng",torch.random.get_rng_state())]))
                            if record["frozen"]!=frozen or any(k!=i+1 for k in steps):
                                raise ValueError("state mutation")
                            results.append(record)
                            times.append(train_seconds+opt_seconds)
                            metrics["optimizer_steps"]+=1
                            if expected is not None and not parity_fields(expected[i],record):
                                exact=False
                                break
                            del loss,norm
            finally:
                if paged:
                    paged.close()
        out=dict(enabled=active,exact=exact and active and len(results)==len(rows),
                 updates=len(results),seconds=sum(times),setup_seconds=setup,
                 wrapped_methods=wrapped_methods,compile_seconds=compile_seconds,
                 frozen_unchanged=tensors(m.named_buffers())==frozen)
        del opt,paged,params,m,tok
        gc.collect()
        return results,out,initial
    stage="REFERENCE_TRAIN"
    reference,metrics["reference_train"],initial=arm("reference")
    if len(reference)!=3:
        raise ValueError("reference incomplete")
    for mode in ("fused","paged"):
        guard()
        stage=mode.upper()+"_TRAIN"
        result,report,parent=arm(mode,reference)
        if parent!=initial:
            raise ValueError("unmatched parent")
        metrics[mode+"_train"]=report
        del result
    stage="IMMUTABILITY"
    metrics["parent_unchanged"]=inventory(volume)==before
    if not metrics["parent_unchanged"]:
        raise ValueError("parent mutation")
    status="ROUND45_TRAINING_PARITY_COMPLETE"
except Exception as exc:
    status="ROUND45_CPU_FAILED_"+stage+"_"+type(exc).__name__
metrics["elapsed_seconds"]=time.monotonic()-start
metrics["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "quality_claim_allowed":False,"promotion_allowed":False,
    "quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))

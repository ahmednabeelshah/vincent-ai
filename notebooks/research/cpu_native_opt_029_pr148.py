# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
# COMMAND ----------
# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0
# COMMAND ----------
if __name__ == "__main__" and "dbutils" in globals():
    dbutils.library.restartPython()
# COMMAND ----------
"""Paired native CPU optimization screening; weights change in RAM only."""
import contextlib
import gc
import json
import math
import os
import sys
import time
import resource
from pathlib import Path
from decimal import Decimal

METHOD = "OPT-029"
SEEDS = (131, 151, 173, 193, 211)
STEPS = 8
LR = 1e-4

def run():
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise PermissionError("Native data cannot run on public CI")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "experiments/v9b_r3/cpu_runtime.py").is_file())
    sys.path.insert(0, str(root))
    from notebooks.research.cpu_four_source_native_benchmark_v1 import (
        PARENT_PATH, CANDIDATE_PATH, PARENT_SHA256, CANDIDATE_SHA256, INPUT_PATH,
        PANEL_SHA256, verified_runtime_principal, verify_checkpoint_integrity)
    from pyspark.sql import SparkSession
    principal = verified_runtime_principal(SparkSession.getActiveSession())
    from experiments.v9b_r3.cpu_runtime import preflight, frozen_cache
    # Four-thread registry contract; enforce before importing Torch.
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["NUMBA_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("CPU affinity enforcement unavailable")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) > 4:
        os.sched_setaffinity(0, set(affinity[:4]))
    threads = preflight()
    if not 1 <= threads <= 4:
        raise RuntimeError("CPU thread admission violated")
    import torch, numpy, numba, llvmlite, safetensors
    if torch.version.cuda is not None or (torch.__version__.split("+")[0], numpy.__version__, numba.__version__, llvmlite.__version__, safetensors.__version__) != ("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"):
        raise RuntimeError("Unexpected CPU dependencies")
    # Serverless provider cgroup must bound native working memory before training.
    limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    if limit == "max" or not 0 < int(limit) <= 16 * 1024**3:
        raise RuntimeError("Unverified or excessive per-job memory limit")
    from torch.utils.checkpoint import checkpoint
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation, partition_pilot_rows,
        select_pilot_rows, _collate_batch)
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks, batch_greedy
    from vincent.neural_fusion.build_trading_corpus import normalized
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
    from vincent.optimization_engine.native_executors import _step_int8_adamw
    start = time.monotonic()
    def guard():
        if time.monotonic() - start > 14400:
            raise RuntimeError("Scientific time limit; no partial acceptance")
    def verify():
        verify_checkpoint_integrity(PARENT_PATH, expected_manifest_sha=PARENT_SHA256)
        verify_checkpoint_integrity(CANDIDATE_PATH, expected_manifest_sha=CANDIDATE_SHA256)
    verify()
    corpus, _ = load_verified_trading_corpus(INPUT_PATH / "corpus")
    val, _ = load_pinned_validation(INPUT_PATH / "validation")
    historical, evidence = build_panels(corpus, val)
    if len(historical) != 176 or evidence["task_sha256"] != PANEL_SHA256:
        raise ValueError("Historical panel mismatch")
    fresh = fresh_tasks(seed=261219, per_family=4)
    forbidden = {normalized(r["messages"][0]["content"]) for r in corpus + val}
    forbidden.update(normalized(r["prompt"]) for r in historical)
    if len(fresh) != 36 or any(normalized(r["prompt"]) in forbidden for r in fresh):
        raise ValueError("Diagnostic overlap")
    train, dev = partition_pilot_rows(corpus)
    def arm(seed, treated):
        guard()
        torch.manual_seed(seed)
        restore = time.perf_counter()
        model, tok, _ = load_vincent_checkpoint(CANDIDATE_PATH)
        restore = time.perf_counter()-restore
        params = [p for p in model.parameters() if p.requires_grad]
        if sum(p.numel() for p in params) != 73586059 or any(p.device.type != "cpu" for p in params):
            raise ValueError("Unexpected trainable inventory")
        answer_span(tok, "Boundary check", "ANSWER: -1.25", 512)
        rows, _ = select_pilot_rows(tok, train, max_length=192, per_kind=48, seed=seed)
        validation, _ = select_pilot_rows(tok, dev, max_length=192, per_kind=8, seed=seed+1)
        if len(rows) < STEPS*2 or len(validation)<4:
            raise ValueError("Insufficient training or validation rows")
        def score():
            model.eval()
            ce=0.; tokens=0
            with torch.inference_mode():
                for k in range(0,len(validation),2):
                    guard()
                    x,y=_collate_batch(validation[k:k+2],tok.pad_token_id)
                    n=int((y[:,1:]!=-100).sum())
                    ce+=float(model(x,labels=y)["ce_loss"])*n
                    tokens+=n
            if not tokens or not math.isfinite(ce):
                raise ValueError("Invalid held-out CE")
            return ce/tokens
        before=score()
        opt=None if treated and METHOD=="OPT-029" else torch.optim.AdamW(params,lr=LR,weight_decay=.01,foreach=False)
        state={}
        model.train()
        original=None
        if treated and METHOD=="OPT-016":
            layer=model.layers[0]
            original=layer.forward
            def wrapped(*args,**kwargs):
                return checkpoint(original,*args,use_reentrant=False,**kwargs)
            layer.forward=wrapped
        if treated and METHOD=="OPT-012":
            flags=Path("/proc/cpuinfo").read_text()
            if not any(flag in flags.split() for flag in ("avx512_bf16","amx_bf16")):
                raise RuntimeError("Hardware BF16 unavailable")
        times=[]; losses=[]; state_bytes=0
        try:
            for step in range(STEPS):
                guard()
                t=time.perf_counter()
                for p in params: p.grad=None
                x,y=_collate_batch(rows[2*step:2*step+2],tok.pad_token_id)
                n=int((y[:,1:]!=-100).sum())
                if n<1: raise ValueError("Empty labels")
                micro=treated and METHOD=="OPT-018"
                pairs=[(x[i:i+1],y[i:i+1]) for i in range(2)] if micro else [(x,y)]
                step_ce=0.
                for xx,yy in pairs:
                    nt=int((yy[:,1:]!=-100).sum())
                    if nt<1: raise ValueError("Empty microbatch")
                    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=treated and METHOD=="OPT-012"):
                        out=model(xx,labels=yy)
                        # Same tokens/update; auxiliary routing remains sample-weighted.
                        loss=out["ce_loss"]*(nt/n)+.01*out["aux_loss"]*(len(xx)/2)
                    if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
                    loss.backward()
                    step_ce+=float(out["ce_loss"].detach())*nt/n
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not math.isfinite(float(norm)): raise ValueError("Nonfinite gradient norm")
                if opt is None:
                    state_bytes=_step_int8_adamw(torch,params,state,step_idx=step+1,lr=LR)
                else:
                    opt.step()
                    state_bytes=sum(v.numel()*v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
                times.append(time.perf_counter()-t); losses.append(step_ce)
        finally:
            if original is not None: layer.forward=original
        after=score()
        del opt,state
        for p in params: p.grad=None
        model.eval()
        model.requires_grad_(False)
        # Real reference generation parity before cached, batched evaluation.
        probe=torch.tensor([tok.encode("Vincent")],dtype=torch.long)
        outcomes={}
        for name,panel in (("historical",historical),("diagnostic",fresh)):
            prompts=[r["prompt"] for r in panel]
            with torch.inference_mode(), frozen_cache(model,probe) as cache:
                ref=[model.generate(tok,p,max_new_tokens=64,temperature=0.)["generated_ids"] for p in prompts[:2]]
                trial=batch_greedy(model,tok,prompts[:2],max_new_tokens=64,batch_size=4)
                if [r["generated_ids"] for r in trial]!=ref: raise ValueError("Generation parity")
                outputs=batch_greedy(model,tok,prompts,max_new_tokens=64,batch_size=4,progress_check=guard)
            if len(outputs)!=len(panel): raise ValueError("Incomplete panel")
            outcomes[name]=[numeric_answer(o["generated_text"])==Decimal(str(r["expected"])) for o,r in zip(outputs,panel)]
        result=dict(seed=seed,treated=treated,steps=STEPS,restore_seconds=restore,step_seconds=times,
                    cold_step_s=times[0],warm_step_s=sum(times[1:])/len(times[1:]),train_ce=losses,
                    before_ce=before,after_ce=after,optimizer_state_bytes=state_bytes,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    outcomes=outcomes)
        del params,model,tok
        gc.collect()
        return result
    pairs=[]
    for seed in SEEDS:
        a,b=arm(seed,False),arm(seed,True)
        forget={k:sum(x and not y for x,y in zip(a["outcomes"][k],b["outcomes"][k])) for k in a["outcomes"]}
        pairs.append(dict(control=a,treatment=b,forgetting=forget))
    verify()
    return dict(status="NATIVE_OPTIMIZATION_SCREEN_COMPLETE",method=METHOD,actual_model=True,
                pairs=pairs,screening_only=True,independent_external_acceptance=False,
                runtime_principal_uuid=principal,threads=threads,checkpoint_readback=True,
                quality_gate={"status":"HOLD","failed":["INDEPENDENT_VALIDATION_REQUIRED"]},
                elapsed_s=time.monotonic()-start,original_checkpoint_writes=0,paid_compute=False,
                promotion_allowed=False,quality_claim_allowed=False,promoted=False)

if __name__ == "__main__":
    try:
        result=run()
    except Exception as exc:
        result=dict(status="NATIVE_OPTIMIZATION_HOLD",method=METHOD,stopped_reason=type(exc).__name__,
                    quality_gate={"status":"HOLD","failed":[type(exc).__name__]},original_checkpoint_writes=0,
                    promotion_allowed=False,quality_claim_allowed=False,promoted=False)
    payload=json.dumps(result,allow_nan=False,sort_keys=True,separators=(",",":"))
    if "dbutils" in globals(): dbutils.notebook.exit(payload)
    else: print(payload)

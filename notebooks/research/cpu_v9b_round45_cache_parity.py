# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Bounded actual-parent cache parity; no training, upload, or promotion."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
start = time.monotonic()
stage = "ADMISSION"
metrics = {"promotable": False, "optimizer_steps": 0}
def guard():
    if time.monotonic() - start > 1200:
        raise TimeoutError("bounded evaluation")

try:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise RuntimeError("private execution prohibited")
    root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p/"bridge/private_v9b_bundle.py").is_file()
                and (p/"experiments/v9b_r3/cpu_inference_acceleration.py").is_file())
    sys.path.insert(0, str(root))
    from experiments.v9b_r3.cpu_runtime import preflight
    threads = preflight()
    import torch
    import numpy, numba, llvmlite, safetensors
    if (torch.__version__.split("+")[0],numpy.__version__,numba.__version__,
        llvmlite.__version__,safetensors.__version__) != ("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"):
        raise RuntimeError("dependency drift")
    torch.use_deterministic_algorithms(True)
    metrics["cpu_threads"] = threads
    from bridge.private_v9b_bundle import inventory, PARENT, MANIFEST
    from experiments.v9b_r3.cpu_inference_acceleration import weight_cache, exact_batch_greedy
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks, batch_greedy
    from experiments.v9b_engine.workload import tensors
    volume = Path("/Volumes/workspace/default/vincent_checkpoints")
    stage = "CHECKPOINT_INTEGRITY"
    before = inventory(volume)
    if len(before) != 16:
        raise ValueError("parent inventory")
    metrics["parent_files_verified"] = len(before)
    # Only check known candidate names in bounded, fixed locations; never export names or bytes.
    receipt = json.loads((root/"docs/research/local_round4_retention_reconstructed_10_custody.json").read_text())
    expected = receipt["parts"]
    if len(expected) != 3 or sum(x["bytes"] for x in expected) != receipt["bytes"]:
        raise ValueError("candidate receipt")
    metrics["retention_parts_found"] = 0
    metrics["retention_candidate_verified"] = False
    for folder in (volume, volume/"round4", volume/"local_round4"):
        files = [folder/x["name"] for x in expected]
        found = sum(p.is_file() and not p.is_symlink() for p in files)
        metrics["retention_parts_found"] = max(metrics["retention_parts_found"],found)
        if found != 3:
            continue
        total = hashlib.sha256()
        for p,x in zip(files,expected):
            if p.stat().st_size != x["bytes"]:
                raise ValueError("candidate size")
            part = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda:f.read(1024*1024),b""):
                    guard()
                    total.update(chunk)
                    part.update(chunk)
            if part.hexdigest() != x["manifest_declared_sha256"]:
                raise ValueError("candidate hash")
        if total.hexdigest() != receipt["manifest_declared_sha256"]:
            raise ValueError("assembled hash")
        metrics["retention_candidate_verified"] = True
        break
    stage = "RESTORE"
    model,tok,_ = restore_expanded_checkpoint(volume/PARENT)
    params = list(model.parameters())
    if (len(model.peer_ids)!=27 or sum(len(p.blocks) for _,p in model.iter_peers()
            if isinstance(p,PeerBlockBank))!=56 or len(params)!=395 or
            sum(p.numel() for p in params)!=73586059 or len(list(model.buffers()))!=256
            or len(model.state_dict())!=645):
        raise ValueError("model inventory")
    model.eval()
    state = tensors(model.state_dict().items())
    cases = fresh_tasks(seed=261219,per_family=4)
    first = {}
    for row in cases:
        first.setdefault(row["family"],row["prompt"])
    prompts = list(first.values())
    if len(prompts)!=9:
        raise ValueError("development families")
    metrics["cases"] = len(prompts)
    options = dict(max_new_tokens=64,batch_size=3,progress_check=guard)
    stage = "REFERENCE"
    with torch.inference_mode():
        t = time.monotonic()
        reference = batch_greedy(model,tok,prompts,**options)
        metrics["reference_seconds"] = time.monotonic()-t
        probe = torch.tensor([tok.encode(tok.render_chat(
            [{"role":"user","content":prompts[0]}],add_generation_prompt=True))])
        stage = "CACHE_PARITY"
        t = time.monotonic()
        with weight_cache(model,max_bytes=512*1024**2,probe=probe) as info:
            metrics["cache_setup_seconds"] = time.monotonic()-t
            metrics["cache_enabled"] = bool(info["enabled"])
            metrics["logits_exact"] = info["exact_probe"] is True
            if metrics["cache_enabled"] and metrics["logits_exact"]:
                t = time.monotonic()
                cached = batch_greedy(model,tok,prompts,**options)
                metrics["cached_seconds"] = time.monotonic()-t
                metrics["cache_exact_cases"] = sum(a["generated_ids"]==b["generated_ids"]
                                                   for a,b in zip(reference,cached))
                metrics["cached_bytes"] = info["cached_bytes"]
                metrics["cache_exact"] = cached == reference
        stage = "INCREMENTAL_PARITY"
        report = {}
        t = time.monotonic()
        accelerated = exact_batch_greedy(model,tok,prompts,report=report,**options)
        metrics["incremental_seconds"] = time.monotonic()-t
        metrics["incremental_exact_cases"] = sum(a["generated_ids"]==b["generated_ids"]
                                                 for a,b in zip(reference,accelerated))
        metrics["incremental_exact"] = accelerated == reference
        metrics["incremental_used"] = report.get("mode") == "incremental"
        metrics["fallback_count"] = len(report.get("fallbacks",[]))
    stage = "IMMUTABILITY"
    metrics["model_unchanged"] = state == tensors(model.state_dict().items())
    metrics["parent_unchanged"] = inventory(volume) == before
    if not metrics["model_unchanged"] or not metrics["parent_unchanged"]:
        raise ValueError("mutation")
    status = "ROUND45_ACTUAL_CACHE_PARITY_COMPLETE"
except Exception as exc:
    status = "ROUND45_CPU_FAILED_"+stage+"_"+type(exc).__name__
metrics["elapsed_seconds"] = time.monotonic()-start
metrics["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "quality_claim_allowed":False,"promotion_allowed":False,
    "quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))

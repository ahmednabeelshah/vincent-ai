# Databricks notebook source
"""Bounded device validation of the new native contextual bridge.
Two previously verified sampled GLM cores; not a hardware-only preflight.
No private checkpoint, volume access, external inference, persistent writes,
production promotion or full-model intelligence claim.
"""
import copy
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "vincent/neural_fusion/native_contextual_research.py").is_file()), None)
if ROOT is None:
    raise RuntimeError("Pinned Vincent repository required")
sys.path.insert(0, str(ROOT))
from vincent.neural_fusion.native_contextual_research import (
    ContextualCandidate, capture_native_context, retention_loss)
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model

def acquire():
    from vincent.neural_fusion.real_glm_expansion import load_batch
    receipt = json.loads((ROOT / "vincent/neural_fusion/ALL_PEER_CPU_LIVE_RECEIPT.json").read_text())
    specs, tensors, records = load_batch()
    prior = {(r["repo"], r["revision"]): r["source_hashes"]
             for r in receipt["report"]["source_evidence"]
             if r["repo"] in specs and r.get("kind") == "swiglu_expert"}
    if len(records) != len(prior) or len(prior) != 2:
        raise ValueError("Source count mismatch")
    if sum(r["source_bytes"] for r in records) != 94371840:
        raise ValueError("Source byte budget mismatch")
    payloads = []
    for r in records:
        if r["source_hashes"] != prior[(r["repo"], r["revision"])]:
            raise ValueError("Prior source hash mismatch")
        spec = specs[r["repo"]][0]
        payloads.append(SimpleNamespace(repo=r["repo"], revision=r["revision"],
            kind="swiglu_expert", quant_format="BF16_LOSSLESS_FP32",
            tensors=tensors[(r["repo"], spec["block_id"])], source_hashes=r["source_hashes"],
            rights={"resolution_category":"PINNED_MIT_DECLARATION_PRIVATE_RESEARCH"}))
    return payloads, records

def fixture():
    g = torch.Generator().manual_seed(261214)
    return [SimpleNamespace(repo=f"fixture/{i}", revision="a"*40, kind="matrix_proj",
            quant_format="F32", tensors={"weight":torch.randn(16,16,generator=g)},
            source_hashes={"weight":"a"*64}, rights={"resolution_category":"FIXTURE"})
            for i in range(2)]

def panel(payloads, device, steps=8):
    if steps != 8:
        raise ValueError("Fixed bounded optimizer budget")
    torch.set_num_threads(2)
    torch.manual_seed(261214)
    model,_ = build_vincent_native_model(payloads, vocab_size=32,d_model=16,
        num_heads=2,kv_latent_dim=8,num_layers=1,max_seq_len=32,
        use_int8_peer_weights=True,seed=261214)
    model.eval()
    gen = torch.Generator().manual_seed(42)
    old = torch.randint(0,32,(2,16),generator=gen)
    new = torch.randint(0,32,(2,16),generator=gen)
    held = torch.randint(0,32,(2,16),generator=gen)
    assert not torch.equal(old,new) and not torch.equal(new,held) and not torch.equal(old,held)
    with torch.no_grad():
        cpu_logits = model(held)["logits"].clone()
    model = model.to(device)
    old,new,held = (v.to(device) for v in (old,new,held))
    parent_logits,ctx,capture = capture_native_context(model,held)
    if capture["peers_captured"] != 2:
        raise ValueError("Peer capture incomplete")
    device_logits = parent_logits["logits"]
    if not torch.allclose(cpu_logits,device_logits.detach().cpu(),atol=2e-3,rtol=2e-3):
        raise ValueError("Cross-device FP32 logit parity failed")
    # Only compare frozen base tensors with their original state on device.
    frozen = {k:v.detach().clone() for k,v in model.state_dict().items()}
    candidate = ContextualCandidate(model,rank=4).eval()
    if not torch.equal(candidate(held)["logits"],device_logits):
        raise ValueError("Zero-gain parity failed")
    opt = torch.optim.AdamW(candidate.bridges.parameters(),lr=.01)
    losses=[]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss,parts = retention_loss(candidate,model,new,new,old,old)
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in candidate.bridges.parameters()):
            raise ValueError("Bridge gradient missing or nonfinite")
        if any(p.grad is not None for p in candidate.base.parameters()):
            raise ValueError("Frozen base received a gradient")
        opt.step()
        losses.append(float(loss.detach()))
    if not all(torch.equal(frozen[k],v) for k,v in model.state_dict().items()):
        raise ValueError("Parent changed")
    if not all(torch.equal(frozen[k],v) for k,v in candidate.base.state_dict().items()):
        raise ValueError("Copied base changed")
    with torch.no_grad():
        trained = candidate(held)["logits"].clone()
        delta = float((trained-device_logits).abs().max())
        if delta <= 0 or not torch.isfinite(trained).all():
            raise ValueError("Bridge produced no finite change")
        stream=io.BytesIO()
        torch.save(candidate.bridges.state_dict(),stream)
        size=stream.tell()
        if not 0<size<1024*1024:
            raise ValueError("Bridge checkpoint byte bound")
        stream.seek(0)
        clone=ContextualCandidate(model,rank=4).eval()
        clone.bridges.load_state_dict(torch.load(stream,map_location=device,weights_only=True),strict=True)
        if not torch.equal(clone(held)["logits"],trained):
            raise ValueError("Bridge reload parity failed")
    return {"peer_context_count":capture["peers_captured"],"cpu_device_max_abs_delta":
            float((device_logits.detach().cpu()-cpu_logits).abs().max()),
            "zero_gain_parity":True,"parent_unchanged":True,"frozen_base_unchanged":True,
            "bridge_reload_exact":True,"bridge_bytes":size,"steps":steps,
            "losses":losses,"held_logit_change":delta,"quality_accepted":False,
            "publisher_context_verified":False,"private_checkpoint_used":False}

def run_gpu():
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("One admitted GPU required")
    if "A10G" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Only reviewed A10G device permitted")
    if torch.cuda.mem_get_info()[0] < 4*1024**3:
        raise RuntimeError("Insufficient headroom")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    payloads,records=acquire()
    out=panel(payloads,torch.device("cuda"))
    torch.cuda.synchronize()
    out.update(status="NATIVE_CONTEXT_BRIDGE_DEVICE_VALIDATION",gpu=torch.cuda.get_device_name(0),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),
               source_elements=sum(r["decoded_elements"] for r in records),source_hashes_verified=True,
               source_bytes=sum(r["source_bytes"] for r in records),
               elapsed_seconds=time.monotonic()-start,paid_compute=False,storage_written=False)
    return out

if __name__=="__main__":
    if "dbutils" not in globals() or "spark" not in globals():
        raise RuntimeError("Registered Databricks notebook execution only")
    report=run_gpu()
    principal=spark.sql("SELECT current_user() AS runner").first()["runner"]
    report["effective_runner_sha256"]=hashlib.sha256(principal.encode()).hexdigest()
    dbutils.notebook.exit(json.dumps(report,allow_nan=False))

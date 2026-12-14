# Databricks notebook source
"""One bounded private CPU expansion, preserving the existing 27-peer parent.
No production promotion, source weight publication, or full-fusion claim.
"""
import hashlib,json,sys,tempfile,time
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/kimi_situ_expansion.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.real_glm_expansion import PARENT_SHA,load_batch,diagnostic_batch
from vincent.neural_fusion.expanded_fusion import install_blocks,verify_expansion,restore_expanded_checkpoint,PeerBlockBank
from vincent.neural_fusion.kimi_situ_expansion import load_blocks,branch_factory
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint,save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha,preserve_private_checkpoint
torch.set_num_threads(2)
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
parent_path=volume/"native_sampled_peer_a10_structured_v3"
dest=volume/"native_sampled_peer_combined_expansion_v6"
if dest.exists():raise FileExistsError("Preserve existing candidate")
if sha(parent_path/"provenance_manifest.json")!=PARENT_SHA:raise ValueError("Parent manifest mismatch")
t0=time.monotonic()
parent,tok,_=load_vincent_checkpoint(parent_path)
if len(parent.peer_ids)!=27:raise ValueError("Parent peer coverage drift")
base=root/"vincent/neural_fusion"
ks,kw=load_blocks(json.loads((base/"kimi_expert_receipt_2026-12-13.json").read_text()),json.loads((base/"unresolved_recovery_receipt_2026-12-13.json").read_text()))
gs,gw,glm_evidence=load_batch()
if set(ks)&set(gs):raise ValueError("Duplicate expansion peer")
specs={**ks,**gs}
weights={**kw,**gw}
expanded=install_blocks(parent,specs,branch_factory,tensors=weights)
del kw,gw,weights
ids,labels=diagnostic_batch(tok)
report=verify_expansion(parent,expanded,ids,labels)
if report["blocks_verified"]!=6 or report["peers"]!=27:raise RuntimeError("Incomplete expansion")
with torch.no_grad():
    for _,peer in expanded.iter_peers():
        if isinstance(peer,PeerBlockBank):peer.gains.fill_(0.125)
    expected=expanded(ids)["logits"]
    ce0=parent(ids,labels=labels)["ce_loss"].item()
    ce1=expanded(ids,labels=labels)["ce_loss"].item()
    if not torch.isfinite(expected).all() or not torch.isfinite(torch.tensor([ce0,ce1])).all():raise ValueError("Nonfinite outputs")
with tempfile.TemporaryDirectory(prefix="vincent-combined-expansion-") as tmp:
    local=Path(tmp)/"candidate"
    save_vincent_checkpoint(expanded,tok,local,extra_provenance={"parent_manifest_sha256":PARENT_SHA,"private_research_only":True,"full_fusion":False,"promoted":False,"kimi_scope":"latent expert core only"})
    restored,_,_=restore_expanded_checkpoint(local)
    restored.eval()
    with torch.no_grad():
        if not torch.equal(expected,restored(ids)["logits"]):raise ValueError("Checkpoint reload mismatch")
    report["private_volume"]=preserve_private_checkpoint(local,dest)
report.update(parent_ce=ce0,candidate_ce=ce1,reload_exact=True,active_blocks=6,glm_evidence=glm_evidence,kimi_scope="latent expert core, not publisher MoE graph",elapsed_seconds=round(time.monotonic()-t0,3),promoted=False,quality_acceptance=False,gpu_used=False)
report["manifest_sha256"]=sha(dest/"provenance_manifest.json")
p=dest/"expansion_report.json"
with p.open("x") as f:f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
report["report_sha256"]=sha(p)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))

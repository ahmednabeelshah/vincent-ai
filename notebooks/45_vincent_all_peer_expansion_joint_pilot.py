# Databricks notebook source
"""Single A10G private continuation: all retained peers, one unified model.

Use only a separately registered immutable workload in the verified Free
Edition workspace. No paid fallback, public weights, or full-fusion claim.
"""
import gc,hashlib,json,math,sys,tempfile,time
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/all_peer_expansion.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.all_peer_expansion import PARENT_SHA,PRIOR_SHA,load_all_expansions,expand,short_probe,activate,save_reload,summarize
from vincent.neural_fusion.expanded_fusion import verify_expansion,PeerBlockBank
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha,preserve_private_checkpoint
from vincent.neural_fusion.vincent_native.functional_verification import verify_peer_functional_contributions
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows,select_pilot_rows,
    _collate_batch,run_trading_finetune_pilot,build_29_dataset_readiness_ledger)
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
parent_path=volume/"native_sampled_peer_a10_structured_v3"
inputs=volume/"native_unification_inputs_v2"
dest=volume/"native_sampled_all_peer_expansion_v7"
if dest.exists():raise FileExistsError("Preserve candidate; reconcile existing run")
if sha(parent_path/"provenance_manifest.json")!=PARENT_SHA or sha(inputs/"expert-chunks.json")!=PRIOR_SHA:
    raise ValueError("Immutable input drift")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):
    raise RuntimeError("One authorized A10G required")
free,total=torch.cuda.mem_get_info()
if free<12*1024**3:raise RuntimeError("Insufficient bounded pilot headroom")
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats()
t0=time.monotonic()
train,train_meta=load_verified_trading_corpus(inputs/"corpus")
validation,validation_meta=load_pinned_validation(inputs/"validation")
corpus=train+validation
train_split,val=partition_pilot_rows(corpus)
ledger=build_29_dataset_readiness_ledger()
if ledger["total_datasets"]!=29 or len(train)!=30509 or len(validation)!=2069:
    raise ValueError("Corpus or dataset registry drift")
parent,tok,_=load_vincent_checkpoint(parent_path)
# Previous live V3 validation used the full 512-token parent context.
# Check each registered source before any network weight acquisition.
max_len=parent.max_seq_len
if max_len!=512:raise ValueError("Unexpected parent context")
selected_train,train_counts=select_pilot_rows(tok,train_split,max_length=max_len,per_kind=256,seed=261213)
val_rows,val_counts=select_pilot_rows(tok,val,max_length=max_len,per_kind=32,seed=261214)
expected_sources={"synthetic_reference","verified_real_reference"}
if set(train_counts)!=expected_sources or set(val_counts)!=expected_sources or any(v["selected"]<=0 for v in (*train_counts.values(),*val_counts.values())):
    raise ValueError("Registered source coverage missing")
if len(selected_train)<2 or len(val_rows)<4:raise ValueError("Insufficient encodable examples")
del selected_train
ids,labels=short_probe(parent)
specs,weights,evidence=load_all_expansions(inputs/"expert-chunks.json")
receipt=json.loads((root/"vincent/neural_fusion/ALL_PEER_CPU_LIVE_RECEIPT.json").read_text())
prior=receipt["report"]
if receipt["run_id"]!=49184897485 or receipt["conclusion"]!="success" or prior["peers"]!=27 or prior["blocks_verified"]!=29 or prior["reload_exact"] is not True:
    raise ValueError("Unverified CPU integration receipt")
def canonical_rows(rows):
    return sorted(json.dumps(r,sort_keys=True,separators=(",",":")) for r in rows)
if canonical_rows(evidence)!=canonical_rows(prior["source_evidence"]):
    raise ValueError("Real source expansion differs from verified CPU receipt")
candidate=expand(parent,specs,weights)
del weights;gc.collect()
report=verify_expansion(parent,candidate,ids,labels)
if report["peers"]!=27 or report["blocks_verified"]!=sum(map(len,specs.values())):
    raise RuntimeError("Incomplete all-peer expansion")
activate(candidate)
def eval_ce(model):
    model.eval();dev=next(model.parameters()).device;total=0.0;n=0
    with torch.no_grad():
        for start in range(0,len(val_rows),2):
            x,y=(t.to(dev) for t in _collate_batch(val_rows[start:start+2],tok.pad_token_id))
            count=int((y[:,1:]!=-100).sum())
            loss=float(model(x,labels=y)["ce_loss"].item())
            if count<1 or not math.isfinite(loss):raise ValueError("Invalid validation output")
            total+=loss*count;n+=count
    return total/n
parent=parent.cuda();parent_ce=eval_ce(parent)
del parent;gc.collect();torch.cuda.empty_cache()
candidate=candidate.cuda()
expanded_ce=eval_ce(candidate)
# Joint training of the native network and all peer bridges/gates, not 27
# individual fine-tunes. Frozen source tensors remain immutable.
training=run_trading_finetune_pilot(candidate,tok,corpus,steps=128,batch_size=2,max_length=max_len,lr=3e-4,train_per_kind=256,validation_per_kind=32)
trained_ce=eval_ce(candidate)
x=ids.cuda();y=labels.cuda()
original_peer_verification=verify_peer_functional_contributions(candidate,x,y)
candidate.zero_grad(set_to_none=True)
candidate(x,labels=y)["loss"].backward()
new_grads=[]
for _,p in candidate.iter_peers():
    if not isinstance(p,PeerBlockBank):continue
    for i,b in enumerate(p.blocks):
        g=b.in_bridge.weight.grad
        v=float(g.norm()) if g is not None else 0.0
        if not math.isfinite(v) or v<=0:raise ValueError("Disconnected trained block")
        new_grads.append({"repo":p.repo,"block":i,"gradient_norm":v,"gain":float(p.gains[i].detach())})
candidate.zero_grad(set_to_none=True)
candidate.eval()
with torch.no_grad():
    full=candidate(x)["logits"]
    for d in new_grads:
        p=next(p for _,p in candidate.iter_peers() if p.repo==d["repo"])
        i=d["block"];old=p.gains[i].clone();p.gains[i]=0
        try:d["logit_delta"]=float((candidate(x)["logits"]-full).norm())
        finally:p.gains[i]=old
        if not math.isfinite(d["logit_delta"]) or d["logit_delta"]<=0:raise ValueError("Inactive trained expansion block")
if len(new_grads)!=report["blocks_verified"] or original_peer_verification["peer_count_verified"]!=27:
    raise RuntimeError("Post-training coverage mismatch")
candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
with tempfile.TemporaryDirectory(prefix="vincent-all-peer-") as tmp:
    local=Path(tmp)/"candidate"
    saved=save_reload(candidate,tok,local,ids,{"parent_manifest_sha256":PARENT_SHA,"private_research_only":True,"full_fusion":False,"promoted":False,"joint_pilot_steps":128})
    persisted=preserve_private_checkpoint(local,dest,max_bytes=1024**3)
report.update(summarize(specs,evidence),**saved,private_volume=persisted,
    status="A10G_ALL_PEER_EXPANSION_COMPLETED",parent_manifest_sha256=PARENT_SHA,source_cpu_run=49184897485,
    source_evidence_exact=True,promotion_allowed=False,
    training=training,trained=True,original_peer_verification=original_peer_verification,
    max_length=max_len,preflight_training_sources=train_counts,preflight_validation_sources=val_counts,
    post_training_blocks=new_grads,parent_validation_ce=parent_ce,expanded_validation_ce=expanded_ce,
    trained_validation_ce=trained_ce,training_rows_staged=train_meta["row_count"],validation_rows_staged=validation_meta["row_count"],
    retained_datasets=ledger["total_datasets"],external_datasets_admitted=ledger["admitted_external_datasets"],
    general_phase_locked=True,full_fusion=False,quality_acceptance=False,production_ready=False,
    gpu=torch.cuda.get_device_name(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    elapsed_seconds=round(time.monotonic()-t0,3))
report["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
p=dest/"all-peer-report.json"
with p.open("x") as f:f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
report["report_sha256"]=sha(p)
summary={k:report[k] for k in ("status","parent_manifest_sha256","source_cpu_run","source_evidence_exact","peers","peers_expanded","new_blocks","blocks_verified","complete_sampled_expert_blocks","projection_slices","decoded_elements","parent_parity","reload_exact","generated_tokens","checkpoint_manifest_sha256","checkpoint_payload_bytes","trained","parent_validation_ce","expanded_validation_ce","trained_validation_ce","training_rows_staged","validation_rows_staged","retained_datasets","external_datasets_admitted","general_phase_locked","full_fusion","quality_acceptance","production_ready","promotion_allowed","gpu","peak_reserved_bytes","elapsed_seconds","report_sha256","effective_runner_sha256")}
summary["max_length"]=max_len
summary["preflight_training_sources"]={k:v["selected"] for k,v in train_counts.items()}
summary["preflight_validation_sources"]={k:v["selected"] for k,v in val_counts.items()}
summary["training_steps"]=training["steps"]
summary["unique_train_examples_visited"]=training["unique_train_examples_visited"]
summary["post_training_peer_count"]=original_peer_verification["peer_count_verified"]
summary["post_training_blocks"]=len(new_grads)
summary["checkpoint"]={k:persisted[k] for k in ("status","path","bytes","manifest_sha256","public_distribution")}
dbutils.notebook.exit(json.dumps(summary,allow_nan=False))

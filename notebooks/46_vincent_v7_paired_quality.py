# Databricks notebook source
"""Read-only paired V3/V7 evaluation using the verified private checkpoints.
No training, source-weight download, model promotion, or publication.
"""
import gc,hashlib,json,sys,time
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/paired_checkpoint_eval.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.paired_checkpoint_eval import V3_MANIFEST,V7_MANIFEST,verified_checkpoint,build_panels,verified_generation,score_pairs,additional_validation,validation_ce,canonical_hash
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
v3=volume/"native_sampled_peer_a10_structured_v3"
v7=volume/"native_sampled_all_peer_expansion_v7"
inputs=volume/"native_unification_inputs_v2"
dest=volume/"native_sampled_v7_paired_quality_v1"
if dest.exists():raise FileExistsError("Preserve prior evaluation; reconcile before retry")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):raise RuntimeError("One authorized A10G required")
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
for p,h in ((v3,V3_MANIFEST),(v7,V7_MANIFEST)):verified_checkpoint(p,h)
receipt=json.loads((root/"vincent/neural_fusion/ALL_PEER_A10G_V7_LIVE_RECEIPT.json").read_text())["provider"]
if receipt["run_id"]!=906575135843923 or not receipt["all_peer_verified"] or receipt["report"]["checkpoint_manifest_sha256"]!=V7_MANIFEST:
    raise ValueError("V7 receipt drift")
train,_=load_verified_trading_corpus(inputs/"corpus")
val,_=load_pinned_validation(inputs/"validation")
partition_pilot_rows(train+val)
tasks,provenance=build_panels(train,val)
if len(tasks)!=176:raise ValueError("Evaluation panel count drift")
reports={};outputs={};peer_ids=None;tokenizer_hash=None;registered_rows=None;coverage=None
for name,path,loader in (("v3",v3,load_vincent_checkpoint),("v7",v7,restore_expanded_checkpoint)):
    model,tok,_=loader(path)
    if model.config["source_backbone"] is not None or model.max_seq_len!=512 or len(model.peer_ids)!=27:raise ValueError("Checkpoint scope drift")
    if name=="v3":
        peer_ids=model.peer_ids;tokenizer_hash=tok.sha256()
        registered_rows,coverage=additional_validation(tok,val)
    elif model.peer_ids!=peer_ids or tok.sha256()!=tokenizer_hash or sum(len(x) for x in model.config["peer_expansion"].values())!=29:
        raise ValueError("V7 peer, expansion or tokenizer drift")
    model=model.cuda()
    outputs[name],n=verified_generation(model,tok,tasks,batch_size=4)
    reports[name]={"registered_validation":validation_ce(model,tok,registered_rows),"unbatched_generation_parity_checks":n}
    del model,tok;gc.collect();torch.cuda.empty_cache()
paired=score_pairs(tasks,outputs["v3"],outputs["v7"])
report={**paired,"schema":"vincent-v3-v7-paired-quality-v1","status":"A10G_V7_PAIRED_EVALUATION_COMPLETED","v3_manifest_sha256":V3_MANIFEST,"v7_manifest_sha256":V7_MANIFEST,"source_v7_run":906575135843923,"provenance":provenance,"registered_validation_coverage":coverage,"models":reports,"peers":27,"new_blocks":29,"trained":False,"full_fusion":False,"gpu":torch.cuda.get_device_name(0),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"elapsed_seconds":round(time.monotonic()-t0,3),"effective_runner_sha256":hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()}
# Persist individual scores, not raw user or reference corpus data.
dest.mkdir(parents=True,exist_ok=False)
p=dest/"paired-report.json"
with p.open("x") as f:f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
if json.loads(p.read_text())!=report:raise ValueError("Report readback mismatch")
summary={k:v for k,v in report.items() if k!="details"}
summary["private_report_path"]=str(p);summary["report_sha256"]=sha(p)
dbutils.notebook.exit(json.dumps(summary,allow_nan=False))

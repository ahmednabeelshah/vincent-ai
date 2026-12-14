# Databricks notebook source
"""Private V9: deferred sampled blocks + 1,280 joint training presentations.
Read-only parent, fixed source revision, no external inference or paid fallback.
"""
import gc,hashlib,json,math,sys,tempfile,time
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/v8_progressive.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.v8_progressive import prepare_replay,training_rows,score_against_v7
from vincent.neural_fusion.v9_deferred_wave import acquire_deferred
from vincent.neural_fusion.v9_retention import train_joint,compare,traces,transfer
from vincent.neural_fusion.paired_checkpoint_eval import V7_MANIFEST,verified_checkpoint,build_panels,verified_generation,additional_validation,validation_ce
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
from vincent.neural_fusion.all_peer_expansion import short_probe,save_reload
from vincent.fusion_research.progressive_fusion import graft_progressive_wave
from vincent.neural_fusion.vincent_native.functional_verification import verify_peer_functional_contributions
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows,build_29_dataset_readiness_ledger
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint,sha
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
v7_path=volume/"native_sampled_all_peer_expansion_v7"
parent_path=volume/"native_sampled_progressive_v8"
dest=volume/"native_sampled_retention_v9"
manifest="d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1"
verified_checkpoint(parent_path,manifest)
v8_file=parent_path/"v8-report.json"
if sha(v8_file)!="1062b503408146c2e9f5c1c9ec839cb83ecfc8953d794428f9d5d9fe72b08a77":raise ValueError("V8 evidence drift")
v8=json.loads(v8_file.read_text())
prior_report_path=volume/"native_sampled_v7_paired_quality_v1/paired-report.json"
inputs=volume/"native_unification_inputs_v2"
if dest.exists():raise FileExistsError("Preserve existing V9; reconcile before retry")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):raise RuntimeError("One authorized A10G required")
if torch.cuda.mem_get_info()[0]<12*1024**3:raise RuntimeError("Insufficient bounded pilot headroom")
torch.set_num_threads(2);torch.manual_seed(261218);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
verified_checkpoint(v7_path,V7_MANIFEST)
if sha(prior_report_path)!="83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa":raise ValueError("Paired evidence drift")
prior_quality=json.loads(prior_report_path.read_text())
live=json.loads((root/"vincent/neural_fusion/ALL_PEER_A10G_V7_LIVE_RECEIPT.json").read_text())["provider"]
if live["run_id"]!=906575135843923 or not live["all_peer_verified"] or live["report"]["checkpoint_manifest_sha256"]!=V7_MANIFEST:raise ValueError("Parent receipt drift")
train,_=load_verified_trading_corpus(inputs/"corpus");val,_=load_pinned_validation(inputs/"validation")
partition_pilot_rows(train+val)
parent,tok,_=restore_expanded_checkpoint(parent_path)
if len(parent.peer_ids)!=27 or parent.config["source_backbone"] is not None or parent.max_seq_len!=512:raise ValueError("Parent architecture drift")
groups,generated,coverage,excluded=prepare_replay(tok,train,val)
tasks,provenance=build_panels(train,val)
held,held_coverage=additional_validation(tok,val)
if len(held)!=57 or excluded!=256 or len(tasks)!=176:raise ValueError("Unexpected fixed replay/evaluation coverage")
forbidden=[r["messages"][0]["content"] for r in train+val+training_rows()]+[t["prompt"] for t in tasks]
reasoning=traces(tok,forbidden)
teacher,teacher_tok,_=restore_expanded_checkpoint(v7_path)
if teacher_tok.encode("ANSWER: 123")!=tok.encode("ANSWER: 123"):raise ValueError("Tokenizer mismatch")
specs,weights,evidence=acquire_deferred(parent)
ids,labels=short_probe(parent)
candidate,pre=graft_progressive_wave(parent,specs,weights,ids,labels)
del weights
if pre["blocks_verified"]!=9 or not pre["parent_parity"] or sum(map(len,candidate.config["peer_expansion"].values()))!=56:raise ValueError("V9 graft coverage")
with torch.no_grad():
    for _,bank in candidate.iter_peers():
        if bank.repo in specs:bank.gains[-len(specs[bank.repo]):].fill_(0.125)
teacher=teacher.cuda()
extra={"v7":transfer(teacher,tok,forbidden),"v8":transfer(parent.cuda(),tok,forbidden)}
del parent;gc.collect()
candidate=candidate.cuda()
pre_ce=validation_ce(candidate,tok,held)
training=train_joint(candidate,teacher,tok,groups,generated,reasoning)
del teacher
extra["v9"]=transfer(candidate,tok,forbidden)
post_ce=validation_ce(candidate,tok,held)
outputs,parity=verified_generation(candidate,tok,tasks,batch_size=4)
quality=compare(score_against_v7(tasks,outputs,prior_quality)["details"],v8["quality"]["details"])
x=ids.cuda();y=labels.cuda()
peer_audit=verify_peer_functional_contributions(candidate,x,y)
candidate.zero_grad(set_to_none=True)
candidate.eval();out=candidate(x,labels=y)
if not torch.isfinite(out["loss"]):raise ValueError("Nonfinite probe")
out["loss"].backward();full=out["logits"].detach()
blocks=[]
for _,p in candidate.iter_peers():
    if not isinstance(p,PeerBlockBank):continue
    for i,b in enumerate(p.blocks):
        g=b.in_bridge.weight.grad;v=float(g.norm()) if g is not None else 0.
        if not math.isfinite(v) or v<=0:raise ValueError("Disconnected trained block")
        with torch.no_grad():
            old=p.gains[i].clone();p.gains[i]=0
            try:delta=float((candidate(x)["logits"]-full).norm())
            finally:p.gains[i]=old
        if not math.isfinite(delta) or delta<=0:raise ValueError("Inactive trained block")
        blocks.append(dict(repo=p.repo,block_id=candidate.config["peer_expansion"][p.repo][i]["block_id"],gradient_norm=v,logit_delta=delta,gain=float(old)))
candidate.zero_grad(set_to_none=True);del out,full
if len(blocks)!=56 or peer_audit["peer_count_verified"]!=27:raise ValueError("Post-training peer coverage")
ledger=build_29_dataset_readiness_ledger()
if ledger["total_datasets"]!=29 or ledger["admitted_external_datasets"]!=0:raise ValueError("Dataset scope drift")
candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
with tempfile.TemporaryDirectory(prefix="vincent-v9-") as tmp:
    cp=Path(tmp)/"candidate"
    saved=save_reload(candidate,tok,cp,ids,{"parent_manifest_sha256":manifest,"private_research_only":True,"full_fusion":False,"promoted":False,"joint_steps":256})
    private=preserve_private_checkpoint(cp,dest,max_bytes=1024**3)
report=dict(status="A10G_V9_RETENTION_COMPLETED",source_v8_run=326076677643233,transfer_diagnostics=extra,source_v7_run=906575135843923,source_quality_run=523821585112837,parent_manifest_sha256=manifest,
    peers=27,prior_blocks=47,new_blocks=9,post_training_blocks=len(blocks),post_training_peers=peer_audit["peer_count_verified"],parent_parity=pre["parent_parity"],
    source_evidence=evidence,deferred=[],new_decoded_elements=sum(e["decoded_elements"] for e in evidence),new_payload_bytes=sum(e["source_bytes"] for e in evidence),
    source_range_bytes=sum(e["range_bytes"] for e in evidence) if all("range_bytes" in e for e in evidence) else None,training=training,registered_replay_coverage=coverage,excluded_previous_v7_train=excluded,
    additional_validation_before=pre_ce,additional_validation_after=post_ce,validation_coverage=held_coverage,quality=quality,task_provenance=provenance,unbatched_generation_parity_checks=parity,
    block_verification=blocks,peer_verification=peer_audit,**saved,checkpoint=private,retained_datasets=29,external_datasets_admitted=0,
    full_fusion=False,quality_acceptance=False,general_phase_locked=True,promotion_allowed=False,production_ready=False,gpu=torch.cuda.get_device_name(0),
    peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_seconds=round(time.monotonic()-t0,3),effective_runner_sha256=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest())
p=dest/"v9-report.json"
raw=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)
with p.open("x") as f:f.write(raw)
if p.read_text()!=raw:raise ValueError("Report readback mismatch")
summary={k:v for k,v in report.items() if k not in ("source_evidence","block_verification","peer_verification","quality","checkpoint")}
summary["checkpoint"]={k:private[k] for k in ("status","path","bytes","manifest_sha256","public_distribution")}
summary["quality"]={k:v for k,v in quality.items() if k!="details"}
summary["report_sha256"]=sha(p)
dbutils.notebook.exit(json.dumps(summary,allow_nan=False))


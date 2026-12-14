# Databricks notebook source
"""Private V10: functional fusion corrections on the V9B parent, one A10G, Free Edition.

Read-only parents (V7 through V9B), fixed source revision, no external inference or paid
fallback. Preserves every earlier checkpoint; writes only a new V10 directory.

Corrections versus V9B (see docs/research/v10_bottleneck_diagnosis.md):
* bridges and gains train at their own rate (3e-4) while the trunk trains at 2e-5;
* KL to the parent applies only to registered replay rows (weight 0.5);
* an 11-operation curriculum with multistep traces replaces the 2-template traces;
* operation and operand auxiliary heads supervise the residual stream (training only);
* acceptance uses a fresh, screened 168-task V10 panel scored for V10 and V7 through V9B with
  paired exact McNemar tests and Wilson intervals, plus causal ablations.
"""
import copy,gc,hashlib,json,math,random,secrets,sys,tempfile,time
from math import comb
from pathlib import Path
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/v10_joint.py").is_file()),None)
if root is None:raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
import torch
from vincent.neural_fusion.v8_progressive import prepare_replay,training_rows,score_against_v7
from vincent.neural_fusion.v9_retention import transfer
from vincent.neural_fusion.v10_curriculum import training_curriculum
from vincent.neural_fusion.v10_fresh_eval import fresh_v10_tasks,score as fresh_score
from vincent.neural_fusion.v10_acceptance import correctness,majority_report,paired,temporary_zero
from vincent.neural_fusion.v10_joint import encode_curriculum_row,train_v10_joint,router_entropy
from vincent.neural_fusion.paired_checkpoint_eval import V7_MANIFEST,verified_checkpoint,build_panels,verified_generation,additional_validation,validation_ce,batch_greedy
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
from vincent.neural_fusion.all_peer_expansion import short_probe,save_reload
from vincent.neural_fusion.vincent_native.functional_verification import verify_peer_functional_contributions
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows,build_29_dataset_readiness_ledger
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint,sha
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
v7_path=volume/"native_sampled_all_peer_expansion_v7"
parent_path=volume/"native_sampled_recovery_v9b"
dest=volume/"native_sampled_functional_fusion_v10"
V9B_MANIFEST="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
verified_checkpoint(parent_path,V9B_MANIFEST)
verified_checkpoint(v7_path,V7_MANIFEST)
prior_paths={"v7":(v7_path,V7_MANIFEST),"v8":(volume/"native_sampled_progressive_v8","d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1"),"v9":(volume/"native_sampled_retention_v9","4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd"),"v9b":(parent_path,V9B_MANIFEST)}
for path,manifest in prior_paths.values():verified_checkpoint(path,manifest)
prior_report_path=volume/"native_sampled_v7_paired_quality_v1/paired-report.json"
if sha(prior_report_path)!="83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa":raise ValueError("Paired evidence drift")
prior_quality=json.loads(prior_report_path.read_text())
inputs=volume/"native_unification_inputs_v2"
if dest.exists():raise FileExistsError("Preserve existing V10; reconcile before retry")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):raise RuntimeError("One authorized A10G required")
if torch.cuda.mem_get_info()[0]<12*1024**3:raise RuntimeError("Insufficient bounded pilot headroom")
torch.set_num_threads(2);torch.manual_seed(261232);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
receipt=json.loads((root/"vincent/neural_fusion/V9B_RECOVERY_LIVE_RECEIPT.json").read_text())["provider"]
if receipt["run_id"]!=751481939634951 or receipt["report"]["checkpoint_manifest_sha256"]!=V9B_MANIFEST:raise ValueError("V9B receipt drift")
train,_=load_verified_trading_corpus(inputs/"corpus");val,_=load_pinned_validation(inputs/"validation")
partition_pilot_rows(train+val)
candidate,tok,_=restore_expanded_checkpoint(parent_path)
if len(candidate.peer_ids)!=27 or candidate.config["source_backbone"] is not None or candidate.max_seq_len!=512:raise ValueError("Parent architecture drift")
ids,labels=short_probe(candidate)
teacher,teacher_tok,_=restore_expanded_checkpoint(v7_path)
if tok.sha256()!=teacher_tok.sha256():raise ValueError("Tokenizer identity")
groups,generated,coverage,excluded=prepare_replay(tok,train,val)
tasks,provenance=build_panels(train,val)
held,held_coverage=additional_validation(tok,val)
if len(tasks)!=176:raise ValueError("Unexpected fixed evaluation coverage")
forbidden=[r["messages"][0]["content"] for r in train+val+training_rows()]+[t["prompt"] for t in tasks]
# Reconstruct the prior V9/V9B deterministic training prompts for screening.
prior_rng=random.Random(261219)
for i in range(256):
    a,b=1100+i,prior_rng.randrange(1000,1600)
    if i<128:
        forbidden.append(f"Subtract {a} from {b}. Show the expression then the answer.")
    else:
        fee=prior_rng.randrange(1,20)
        forbidden.append(f"A fictional trade earns {a} per unit on {b} units with total fees {fee}. Show the net profit expression then the answer.")
curriculum,curriculum_prov=training_curriculum(forbidden,n=8192)
replay=[r for k in sorted(groups) for r in groups[k]]
if not replay:raise ValueError("Missing registered replay")
encoded=[]
for r in curriculum:
    ids_,labels_,tags=encode_curriculum_row(tok,r,candidate.max_seq_len)
    encoded.append(dict(input_ids=ids_,labels=labels_,tags=tags,op=r["op"]))
candidate=candidate.cuda();teacher=teacher.cuda()
@torch.no_grad()
def fresh_eval(model):
    outs=batch_greedy(model,tok,[t["prompt"] for t in fresh])
    return fresh_score(fresh,[o["generated_text"] for o in outs])
def mcnemar(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
router_before=router_entropy(candidate,ids.cuda())
pre_ce=validation_ce(candidate,tok,held)
training=train_v10_joint(candidate,teacher,tok,replay,encoded,steps=1024,replay_per_step=2,curriculum_per_step=6,trunk_lr=2e-5,bridge_lr=3e-4,kl_weight=0.5,aux_weight=0.3)
del teacher;gc.collect();torch.cuda.empty_cache()
# Draw the held-out seed only after training; no score-based resampling.
heldout_seed=secrets.randbits(48)
training_and_known_prompts=forbidden+[r["messages"][0]["content"] for r in curriculum]
fresh,fresh_prov=fresh_v10_tasks(training_and_known_prompts,seed=heldout_seed,per_family=24)
fresh_prov.update(seed_drawn_after_training=True,external_independent=False,scope="local post-training held-out; exact and 8-gram screen of known prompts only")
post_ce=validation_ce(candidate,tok,held)
outputs,parity=verified_generation(candidate,tok,tasks,batch_size=4)
panel=score_against_v7(tasks,outputs,prior_quality)
panel_summary={k:v for k,v in panel.items() if k!="details"}
panel_summary["mcnemar_vs_v7_p"]=mcnemar(panel["overall"]["wins_vs_v7"],panel["overall"]["regressions_vs_v7"])
v10_fresh=fresh_eval(candidate)
# Evaluate all immutable predecessors serially; keep only one GPU model resident.
candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
prior_fresh={}
for version,(path,manifest) in prior_paths.items():
    baseline,baseline_tok,_=restore_expanded_checkpoint(path)
    if baseline_tok.sha256()!=tok.sha256():raise ValueError("Baseline tokenizer mismatch")
    baseline=baseline.cuda()
    prior_fresh[version]=fresh_eval(baseline)
    del baseline,baseline_tok;gc.collect();torch.cuda.empty_cache()
candidate=candidate.cuda()
comparisons={v:paired(v10_fresh,b) for v,b in prior_fresh.items()}
majorities=majority_report(fresh,v10_fresh)
fresh_summary=dict(v10={k:v for k,v in v10_fresh.items() if k!="details"},
    baselines={v:{k:x for k,x in b.items() if k!="details"} for v,b in prior_fresh.items()},
    comparisons=comparisons,majority=majorities,provenance=fresh_prov)
# Each intervention starts at the intact model, and restores on every exit.
banks=[p for _,p in candidate.iter_peers() if isinstance(p,PeerBlockBank)]
with torch.no_grad(),temporary_zero([p.gains for p in banks]):
    ablate_blocks=fresh_eval(candidate)
if correctness(fresh_eval(candidate))!=correctness(v10_fresh):raise ValueError("Expansion ablation restore mismatch")
with torch.no_grad(),temporary_zero([p.gains for p in banks]+[p.branch_scale for _,p in candidate.iter_peers()]):
    ablate_all=fresh_eval(candidate)
if correctness(fresh_eval(candidate))!=correctness(v10_fresh):raise ValueError("Peer ablation restore mismatch")
ablations=dict(expansion=paired(v10_fresh,ablate_blocks),all_peers=paired(v10_fresh,ablate_all),
    scope="aggregate branch intervention; not source-specific knowledge transfer")
transfer_v10=transfer(candidate,tok,training_and_known_prompts+[t["prompt"] for t in fresh])
x=ids.cuda();y=labels.cuda()
peer_audit=verify_peer_functional_contributions(candidate,x,y)
router_after=router_entropy(candidate,x)
actual_blocks=sum(len(p.blocks) for p in banks)
if peer_audit["peer_count_verified"]!=27 or actual_blocks!=56:raise ValueError("Post-training peer/block coverage")
ledger=build_29_dataset_readiness_ledger()
if ledger["total_datasets"]!=29 or ledger["admitted_external_datasets"]!=0:raise ValueError("Dataset scope drift")
scanner=panel["families"]["scanner"]
if scanner["tested"]!=20:raise ValueError("Scanner panel drift")
fixed_scanner_tasks=[t for t in tasks if t["family"]=="scanner"]
fixed_scanner_result=dict(tested=20,correct=scanner["v8_correct"],details=[
    dict(id=r["id"],correct=r["v8_correct"]) for r in panel["details"] if r["family"]=="scanner"])
scanner_majority=majority_report(fixed_scanner_tasks,fixed_scanner_result)
if scanner_majority["majority_correct"]!=11:raise ValueError("Scanner majority drift")
panel_summary["scanner_majority"]=scanner_majority
beats=dict(panel_over_12=panel["overall"]["v8_correct"]>12,no_regressions=panel["overall"]["regressions_vs_v7"]==0,
    scanner_over_majority=scanner["v8_correct"]>11,
    fresh_over_family_majority=majorities["candidate_correct"]>majorities["majority_correct"],
    fresh_significant_all=all(c["mcnemar_p"]<0.05/len(comparisons) and c["wins"]>c["losses"] for c in comparisons.values()),
    transfer_over_0=sum(transfer_v10["correct"].values())>0,
    peers_contribute=ablations["all_peers"]["delta"]>0 and ablations["all_peers"]["mcnemar_p"]<0.05)
candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
with tempfile.TemporaryDirectory(prefix="vincent-v10-") as tmp:
    cp=Path(tmp)/"candidate"
    saved_ck=save_reload(candidate,tok,cp,ids,{"parent_manifest_sha256":V9B_MANIFEST,"private_research_only":True,"full_fusion":False,"promoted":False,"joint_steps":1024})
    private=preserve_private_checkpoint(cp,dest,max_bytes=1024**3)
report=dict(status="A10G_V10_FUNCTIONAL_FUSION_COMPLETED",source_v9b_run=751481939634951,source_v9_run=1053047541403595,source_v7_run=906575135843923,
    parent_manifest_sha256=V9B_MANIFEST,peers=peer_audit["peer_count_verified"],blocks=actual_blocks,training=training,curriculum=curriculum_prov,registered_replay_coverage=coverage,
    router_before=router_before,router_after=router_after,additional_validation_before=pre_ce,additional_validation_after=post_ce,validation_coverage=held_coverage,
    panel_176=panel_summary,fresh_v10=fresh_summary,ablations=ablations,transfer_v10=transfer_v10,acceptance_checks=beats,
    fresh_item_evidence=dict(v10=v10_fresh["details"],baselines={v:b["details"] for v,b in prior_fresh.items()},expansion=ablate_blocks["details"],all_peers=ablate_all["details"]),
    task_provenance=provenance,unbatched_generation_parity_checks=parity,peer_verification=peer_audit,**saved_ck,checkpoint=private,
    retained_datasets=29,external_datasets_admitted=0,full_fusion=False,quality_acceptance=all(beats.values()),general_phase_locked=True,
    promotion_allowed=False,production_ready=False,gpu=torch.cuda.get_device_name(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    elapsed_seconds=round(time.monotonic()-t0,3),effective_runner_sha256=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest())
p=dest/"v10-report.json"
raw=json.dumps(report,sort_keys=True,indent=2,allow_nan=False)
with p.open("x") as f:f.write(raw)
if p.read_text()!=raw:raise ValueError("Report readback mismatch")
summary={k:v for k,v in report.items() if k not in ("peer_verification","checkpoint","task_provenance","fresh_item_evidence")}
summary["checkpoint"]={k:private[k] for k in ("status","path","bytes","manifest_sha256","public_distribution")}
summary["report_sha256"]=sha(p)
dbutils.notebook.exit(json.dumps(summary,allow_nan=False))

# Databricks notebook source
"""V10 resumable research continuation; separate training and evaluation stages.

Not admitted to any live executor profile. Requires fresh immutable review and separate
owner-authorized execution. Does not modify the original V10 checkpoint directory.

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
from vincent.neural_fusion.v10_resume import (Budget, Store, StagePaused, digest as recovery_digest,
    resumable_generation, CHECKPOINT_EVERY, MAX_CANDIDATES, FIRST_SLICE_STEPS, FIRST_SLICE_MAX_BYTES)
import uuid

def main(mode,invocation,slot):
    volume=Path("/Volumes/workspace/default/vincent_checkpoints")
    v7_path=volume/"native_sampled_all_peer_expansion_v7"
    parent_path=volume/"native_sampled_recovery_v9b"
    recovery_root=volume/"native_sampled_functional_fusion_v10_bounded_v2"
    budget=Budget(1500)
    source_paths=["notebooks/51_vincent_v10_resumable.py","vincent/neural_fusion/v10_resume.py",
        "vincent/neural_fusion/v10_joint.py","vincent/neural_fusion/v10_fusion.py",
        "vincent/neural_fusion/v10_curriculum.py","vincent/neural_fusion/v10_fresh_eval.py",
        "vincent/neural_fusion/v10_acceptance.py","vincent/neural_fusion/paired_checkpoint_eval.py",
        "vincent/neural_fusion/v9_retention.py","vincent/neural_fusion/v8_progressive.py",
        "vincent/neural_fusion/all_peer_expansion.py","vincent/neural_fusion/expanded_fusion.py",
        "vincent/neural_fusion/vincent_native/functional_verification.py",
        "vincent/neural_fusion/vincent_native/pilot_acceptance.py",
        "vincent/neural_fusion/vincent_native/training_and_datasets.py"]
    source_identity=recovery_digest({p:sha(root/p) for p in source_paths})
    invocation["source_identity"]=source_identity
    V9B_MANIFEST="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
    verified_checkpoint(parent_path,V9B_MANIFEST)
    verified_checkpoint(v7_path,V7_MANIFEST)
    prior_paths={"v7":(v7_path,V7_MANIFEST),"v8":(volume/"native_sampled_progressive_v8","d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1"),"v9":(volume/"native_sampled_retention_v9","4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd"),"v9b":(parent_path,V9B_MANIFEST)}
    for path,manifest in prior_paths.values():verified_checkpoint(path,manifest)
    prior_report_path=volume/"native_sampled_v7_paired_quality_v1/paired-report.json"
    if sha(prior_report_path)!="83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa":raise ValueError("Paired evidence drift")
    prior_quality=json.loads(prior_report_path.read_text())
    inputs=volume/"native_unification_inputs_v2"
    # Original V10 and all predecessors are immutable. This continuation has its own namespace.
    first_slice = mode=="train" and slot==1
    # First job is create-only in a new namespace, not an authorization to
    # allocate the entire multi-stage store. Refuse any existing namespace.
    if first_slice and (recovery_root.exists() or recovery_root.is_symlink()):
        raise ValueError("First slice namespace already exists; reconcile")
    store=Store(recovery_root/"training",dict(source=source_identity,parent=V9B_MANIFEST,
        prior={k:m for k,(_,m) in prior_paths.items()},steps=1024),first_slice=first_slice)
    if mode=="train":
        invocation.update(store=store,progress_before=store.progress())
    trained=store.get_json("trained")
    if mode=="evaluate" and trained is None:
        raise ValueError("Training completion receipt required before evaluation")
    if mode=="train" and trained is not None:
        verified_checkpoint(Path(trained["checkpoint"]["path"]),trained["checkpoint_manifest_sha256"])
        return dict(status="V10_TRAINING_COMPLETE_REUSED",checkpoint_manifest_sha256=trained["checkpoint_manifest_sha256"],
            checkpoint_path=trained["checkpoint"]["path"],checkpoint_bytes=trained["checkpoint"]["bytes"],
            reload_exact=trained["reload_exact"],steps=trained["training"]["steps"],
            quality_acceptance=False,promotion_allowed=False)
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
    # Fixed full curriculum and replay identity; no re-drawing after a pause.
    data_identity=recovery_digest(dict(curriculum=curriculum,replay=replay,tasks=tasks,tokenizer=tok.sha256()))
    input_identity=store.get_json("input-identity")
    if input_identity is None:
        if mode!="train":raise ValueError("Missing training input identity")
        store.put_json("input-identity",{"sha256":data_identity})
    elif input_identity!={"sha256":data_identity}:
        raise ValueError("Recovery input identity mismatch")
    if trained is not None and trained["data_identity"]!=data_identity:
        raise ValueError("Training/evaluation data identity mismatch")
    def guarded_generate(model,tok,prompts,**kwargs):
        return batch_greedy(model,tok,prompts,progress_check=lambda:budget.check("generation",reserve=90),**kwargs)
    def fresh_eval(model,name):
        outs=resumable_generation(eval_store,budget,name,model,tok,[t["prompt"] for t in fresh],guarded_generate)
        return fresh_score(fresh,[o["generated_text"] for o in outs])
    def mcnemar(b,c):
        n=b+c
        return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
    if mode=="train":
        print("V10_STAGE_START training_preparation",flush=True)
        def encode_chunk(rows):
            result=[]
            for r in rows:
                budget.check("curriculum_encoding",reserve=240)
                ids_,labels_,tags=encode_curriculum_row(tok,r,candidate.max_seq_len)
                result.append(dict(input_ids=ids_,labels=labels_,tags=tags,op=r["op"]))
            return result
        encoded=[]
        for start in range(0,len(curriculum),128):
            chunk=curriculum[start:start+128]
            values=store.cached(f"curriculum-{start:04d}",budget,lambda:encode_chunk(chunk))
            if len(values)!=len(chunk):raise ValueError("Incomplete encoded curriculum")
            encoded.extend(values)
        teacher,teacher_tok,_=restore_expanded_checkpoint(v7_path)
        if tok.sha256()!=teacher_tok.sha256():raise ValueError("Tokenizer identity")
        candidate=candidate.cuda();teacher=teacher.cuda()
        router_before=store.cached("router-before",budget,lambda:router_entropy(candidate,ids.cuda()))
        pre_ce=store.cached("validation-before",budget,lambda:validation_ce(candidate,tok,held))
        print("V10_STAGE_START joint_training",flush=True)
        training=train_v10_joint(candidate,teacher,tok,replay,encoded,steps=1024,replay_per_step=2,curriculum_per_step=6,
            trunk_lr=2e-5,bridge_lr=3e-4,kl_weight=0.5,aux_weight=0.3,resume_store=store,budget=budget,checkpoint_every=CHECKPOINT_EVERY,stop_after_step=FIRST_SLICE_STEPS if first_slice else None)
        if not training["complete"]:
            result=dict(status="V10_TRAINING_PAUSED",steps=training["steps"],target_steps=1024,
                quality_acceptance=False,promotion_allowed=False)
            if first_slice:
                state=store.latest_step()
                if training["steps"]>0 and (state is None or state["next_step"]!=training["steps"]):
                    raise ValueError("First slice checkpoint readback missing")
                result.update(first_slice=True,checkpoint_readback_verified=state is not None,
                    storage_bytes=store.stored_bytes(),storage_limit_bytes=FIRST_SLICE_MAX_BYTES,
                    remote_quota_verified=False,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    gpu=torch.cuda.get_device_name(0))
                del state
            return result
        if first_slice:
            raise ValueError("First slice cannot complete the full training schedule")
        del teacher;gc.collect();torch.cuda.empty_cache()
        budget.check("training_checkpoint",reserve=240)
        print("V10_STAGE_START training_checkpoint",flush=True)
        candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
        candidates=recovery_root/"candidates"
        candidates.mkdir(parents=True,exist_ok=True)
        if candidates.is_symlink() or len(list(candidates.iterdir()))>=MAX_CANDIDATES:
            raise ValueError("Candidate storage attempt bound")
        dest=candidates/uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix="vincent-v10-resume-") as tmp:
            cp=Path(tmp)/"candidate"
            saved_ck=save_reload(candidate,tok,cp,ids,{"parent_manifest_sha256":V9B_MANIFEST,
                "private_research_only":True,"full_fusion":False,"promoted":False,"joint_steps":1024})
            private=preserve_private_checkpoint(cp,dest,max_bytes=1024**3)
        verified_checkpoint(dest,saved_ck["checkpoint_manifest_sha256"])
        trained=dict(training=training,router_before=router_before,pre_ce=pre_ce,checkpoint=private,
            heldout_seed=secrets.randbits(48),data_identity=data_identity,**saved_ck)
        store.put_json("trained",trained)
        print("V10_STAGE_COMPLETE training_checkpoint",flush=True)
        return dict(status="V10_TRAINING_COMPLETE",steps=1024,checkpoint_manifest_sha256=saved_ck["checkpoint_manifest_sha256"],
            checkpoint_path=private["path"],checkpoint_bytes=private["bytes"],reload_exact=saved_ck["reload_exact"],
            quality_acceptance=False,promotion_allowed=False)
    # Evaluation loads the verified frozen candidate; never invokes training.
    dest=Path(trained["checkpoint"]["path"])
    if dest.parent!=recovery_root/"candidates" or not dest.name.isalnum():
        raise ValueError("Invalid trained checkpoint location")
    verified_checkpoint(dest,trained["checkpoint_manifest_sha256"])
    del candidate;gc.collect()
    candidate,trained_tok,_=restore_expanded_checkpoint(dest)
    if trained_tok.sha256()!=tok.sha256():raise ValueError("Candidate tokenizer mismatch")
    candidate=candidate.cuda()
    training=trained["training"];router_before=trained["router_before"];pre_ce=trained["pre_ce"]
    if training.get("complete") is not True or training["steps"]!=1024:raise ValueError("Incomplete training receipt")
    saved_ck={k:trained[k] for k in ("reload_exact","generated_tokens","checkpoint_payload_bytes","checkpoint_manifest_sha256")}
    private=trained["checkpoint"]
    eval_store=Store(recovery_root/"evaluation",dict(source=source_identity,data=data_identity,
        candidate=trained["checkpoint_manifest_sha256"],seed=trained["heldout_seed"]),allow_snapshots=False)
    invocation.update(store=eval_store,progress_before=eval_store.progress(),candidate_manifest=trained["checkpoint_manifest_sha256"])
    completed=eval_store.get_json("final-summary")
    if completed is not None:return completed
    heldout_seed=trained["heldout_seed"]
    training_and_known_prompts=forbidden+[r["messages"][0]["content"] for r in curriculum]
    fresh,fresh_prov=eval_store.cached("fresh-panel",budget,lambda:fresh_v10_tasks(training_and_known_prompts,seed=heldout_seed,per_family=24))
    fresh_prov.update(seed_drawn_after_training=True,external_independent=False,scope="local post-training held-out; exact and 8-gram screen of known prompts only")
    post_ce=eval_store.cached("validation-after",budget,lambda:validation_ce(candidate,tok,held))
    prompts=[t["prompt"] for t in tasks]
    outputs=resumable_generation(eval_store,budget,"fixed",candidate,tok,prompts,guarded_generate)
    sample=[]
    for panel_name in sorted({t["panel"] for t in tasks}):
        inds=[i for i,t in enumerate(tasks) if t["panel"]==panel_name]
        sample.extend([inds[0],inds[-1]])
    for i in sorted(set(sample)):
        one=eval_store.cached(f"fixed-parity-{i:04d}",budget,
            lambda:candidate.generate(tok,prompts[i],max_new_tokens=64,temperature=0.0)["generated_ids"])
        if one!=outputs[i]["generated_ids"]:raise ValueError("Batched greedy parity mismatch")
    parity=len(set(sample))
    panel=score_against_v7(tasks,outputs,prior_quality)
    panel_summary={k:v for k,v in panel.items() if k!="details"}
    panel_summary["mcnemar_vs_v7_p"]=mcnemar(panel["overall"]["wins_vs_v7"],panel["overall"]["regressions_vs_v7"])
    v10_fresh=fresh_eval(candidate,"fresh-v10")
    # Evaluate all immutable predecessors serially; keep only one GPU model resident.
    candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
    prior_fresh={}
    for version,(path,manifest) in prior_paths.items():
        existing=eval_store.get_json("baseline-score-"+version)
        if existing is not None:
            prior_fresh[version]=existing
            continue
        budget.check("baseline-load-"+version,reserve=180)
        baseline,baseline_tok,_=restore_expanded_checkpoint(path)
        if baseline_tok.sha256()!=tok.sha256():raise ValueError("Baseline tokenizer mismatch")
        baseline=baseline.cuda()
        prior_fresh[version]=fresh_eval(baseline,"fresh-"+version)
        eval_store.put_json("baseline-score-"+version,prior_fresh[version])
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
        ablate_blocks=fresh_eval(candidate,"ablate-blocks")
    if correctness(fresh_eval(candidate,"restore-blocks"))!=correctness(v10_fresh):raise ValueError("Expansion ablation restore mismatch")
    with torch.no_grad(),temporary_zero([p.gains for p in banks]+[p.branch_scale for _,p in candidate.iter_peers()]):
        ablate_all=fresh_eval(candidate,"ablate-all")
    if correctness(fresh_eval(candidate,"restore-all"))!=correctness(v10_fresh):raise ValueError("Peer ablation restore mismatch")
    ablations=dict(expansion=paired(v10_fresh,ablate_blocks),all_peers=paired(v10_fresh,ablate_all),
        scope="aggregate branch intervention; not source-specific knowledge transfer")
    transfer_v10=eval_store.cached("transfer",budget,lambda:transfer(candidate,tok,
        training_and_known_prompts+[t["prompt"] for t in fresh],
        generate=lambda model,tok,prompts:resumable_generation(eval_store,budget,"transfer-items",model,tok,prompts,guarded_generate)))
    x=ids.cuda();y=labels.cuda()
    peer_audit=eval_store.cached("peer-audit",budget,lambda:verify_peer_functional_contributions(candidate,x,y))
    router_after=eval_store.cached("router-after",budget,lambda:router_entropy(candidate,x))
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
    # Verify the already-persisted candidate, do not rewrite it after evaluation.
    candidate=candidate.cpu();gc.collect();torch.cuda.empty_cache()
    budget.check("final_integrity",reserve=120)
    verified_checkpoint(dest,saved_ck["checkpoint_manifest_sha256"])
    report=dict(status="A10G_V10_RESUMABLE_EVALUATION_COMPLETED",source_v9b_run=751481939634951,source_v9_run=1053047541403595,source_v7_run=906575135843923,
        parent_manifest_sha256=V9B_MANIFEST,peers=peer_audit["peer_count_verified"],blocks=actual_blocks,training=training,curriculum=curriculum_prov,registered_replay_coverage=coverage,
        router_before=router_before,router_after=router_after,additional_validation_before=pre_ce,additional_validation_after=post_ce,validation_coverage=held_coverage,
        panel_176=panel_summary,fresh_v10=fresh_summary,ablations=ablations,transfer_v10=transfer_v10,acceptance_checks=beats,
        fresh_item_evidence=dict(v10=v10_fresh["details"],baselines={v:b["details"] for v,b in prior_fresh.items()},expansion=ablate_blocks["details"],all_peers=ablate_all["details"]),
        task_provenance=provenance,unbatched_generation_parity_checks=parity,peer_verification=peer_audit,**saved_ck,checkpoint=private,
        retained_datasets=29,external_datasets_admitted=0,full_fusion=False,quality_acceptance=all(beats.values()),general_phase_locked=True,
        promotion_allowed=False,production_ready=False,gpu=torch.cuda.get_device_name(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        evaluation_invocation_seconds=round(time.monotonic()-t0,3),effective_runner_sha256=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest())
    # Append-only evaluation report; a completed report is never overwritten.
    existing_report=eval_store.get_json("final-report")
    if existing_report is None:
        eval_store.put_json("final-report",report)
    else:
        report=existing_report
    p=eval_store._get("final-report",2*1024**2)
    summary={k:v for k,v in report.items() if k not in ("peer_verification","checkpoint","task_provenance","fresh_item_evidence")}
    summary["checkpoint"]={k:private[k] for k in ("status","path","bytes","manifest_sha256","public_distribution")}
    summary["report_sha256"]=sha(p)
    eval_store.put_json("final-summary",summary)
    return summary

# Only these two explicit, fixed operations are allowed in a future reviewed profile.
dbutils.widgets.dropdown("stage","train",["train","evaluate"])
dbutils.widgets.dropdown("slot","1",["1","2","3"])
stage=dbutils.widgets.get("stage")
slot=dbutils.widgets.get("slot")
if stage not in ("train","evaluate") or slot not in ("1","2","3"):raise ValueError("Invalid fixed V10 stage/slot")
invocation={}
try:
    result=main(stage,invocation,int(slot))
except StagePaused as e:
    print("V10_STAGE_PAUSED",str(e),flush=True)
    result=dict(status="V10_STAGE_PAUSED",interrupted_stage=str(e),quality_acceptance=False,promotion_allowed=False)
active_store=invocation.get("store")
before=invocation.get("progress_before",{"records":0,"steps":0})
after=active_store.progress() if active_store is not None else before
result.update(stage=stage,slot=int(slot),source_identity=invocation.get("source_identity"),
    progress_before=before,progress_after=after,candidate_manifest=invocation.get("candidate_manifest"),
    effective_runner_sha256=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest())
dbutils.notebook.exit(json.dumps(result,allow_nan=False))

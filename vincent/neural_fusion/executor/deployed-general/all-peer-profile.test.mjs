import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {nativeProfile,A10_RUNNER,v10ResultOK,v10TimeoutEvidence,v10InventoryResultOK,v10StagedResultOK,v10SmokeResultOK,v10FirstResultOK,V10_FIRST_SOURCE_IDENTITY,v10Continue2PriorOK,v10Continue2ResultOK,v10Eval1PriorOK,v10Eval1ResultOK,v10Eval2PriorOK,v10Eval2ResultOK,V10_EVAL_CANDIDATE_MANIFEST,V10_EVAL_CANDIDATE_PATH} from './general-native-a10-contract.mjs';
const review=JSON.parse(readFileSync(new URL('../ALL_PEER_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
const p=nativeProfile('allpeer');
test('immutable all-peer profile and review identity',()=>{
 assert.equal(p.commit,review.commit);
 assert.equal(p.bundle,review.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(review.files)).digest('hex'),p.bundle);
 assert.equal(p.timeout,1800);
 assert.equal(p.accelerator,'GPU_1xA10');
 assert.equal(review.ci_conclusion,'success');
 assert.equal(review.cpu_run_id,49184897485);
 assert.equal(review.files.length,10);
 assert.throws(()=>nativeProfile('arbitrary'));
});
test('exact job settings and negative tests',()=>{
 const valid={job_id:1,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(valid),true);
 for(const edit of [j=>j.settings.git_source.git_commit='a'.repeat(40),j=>j.settings.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',j=>j.settings.tasks[0].notebook_task.notebook_path='notebooks/other',j=>j.settings.tasks[0].notebook_task.base_parameters={override:'x'},j=>j.settings.timeout_seconds=7200,j=>j.settings.schedule={},j=>j.run_as_user_name='other',j=>j.settings.tasks[0].max_retries=2,j=>j.settings.queue.enabled=true]){
  const j=structuredClone(valid);edit(j);assert.equal(p.jobOK(j),false);
 }
});
test('prior fixed profiles unchanged',()=>{
 assert.equal(nativeProfile('composition').commit,'d1745717811febdcc1762373dce6679b89a12f8b');
 assert.equal(nativeProfile('structured').commit,'abe6e8d409b04f37c2d8ac66b9a58b8921d0ebc4');
 assert.equal(nativeProfile('stage').accelerator,null);
 assert.notEqual(nativeProfile('composition').request,p.request);
});

test('corrected all-peer V2 is separately pinned; historical V1 retained',()=>{
 const v2=nativeProfile('allpeer2');
 const r=JSON.parse(readFileSync(new URL('../ALL_PEER_RETRY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(v2.commit,r.commit);
 assert.equal(v2.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),v2.bundle);
 assert.equal(r.failed_run_id,785693913359816);
 assert.notEqual(v2.request,p.request);
 assert.notEqual(v2.name,p.name);
 assert.equal(v2.timeout,1800);
 const j={job_id:2,run_as_user_name:A10_RUNNER,settings:v2.settings()};
 assert.equal(v2.jobOK(j),true);
 assert.equal(p.jobOK(j),false);
 assert.equal(v2.jobOK({job_id:1,run_as_user_name:A10_RUNNER,settings:p.settings()}),false);
});

test('V7 read-only quality job pins verified parent and exact source',()=>{
 const q=nativeProfile('v7quality');
 const r=JSON.parse(readFileSync(new URL('../V7_QUALITY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,906575135843923);assert.equal(r.files.length,13);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('allpeer2').request);
 const j={job_id:3,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('allpeer2').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={train:'true'};
 assert.equal(q.jobOK(j),false);
});

test('V8 progressive workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v8progressive');
 const r=JSON.parse(readFileSync(new URL('../V8_PROGRESSIVE_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,906575135843923);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,13);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v7quality').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v7quality').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9 retention workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v9retention');
 const r=JSON.parse(readFileSync(new URL('../V9_RETENTION_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,326076677643233);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,16);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v8progressive').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v8progressive').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9B recovery workload pins parent and quality receipts with unchanged job safeguards',()=>{
 const q=nativeProfile('v9brecovery');
 const r=JSON.parse(readFileSync(new URL('../V9B_RECOVERY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.parent_run_id,1053047541403595);assert.equal(r.quality_run_id,523821585112837);assert.equal(r.files.length,17);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v9retention').request);
 const j={job_id:4,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(j),true);assert.equal(nativeProfile('v9retention').jobOK(j),false);
 j.settings.tasks[0].notebook_task.base_parameters={override:'true'};
 assert.equal(q.jobOK(j),false);
});


test('V9B cannot redirect its source, compute, scope, or replay identity',()=>{
 const p=nativeProfile('v9brecovery');
 const prior=nativeProfile('v9retention');
 const receipt=JSON.parse(readFileSync(new URL('../V9B_RECOVERY_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(receipt.parent_review_digest,prior.bundle);
 assert.equal(receipt.files[0].path,p.path+'.py');
 assert.ok(receipt.files.some(f=>f.path.endsWith('/V9_RETENTION_LIVE_RECEIPT.json')));
 assert.equal(new Set(receipt.files.map(f=>f.path)).size,receipt.files.length);
 assert.ok(receipt.files.every(f=>f.commit===p.commit&&/^[a-f0-9]{64}$/.test(f.sha256)));
 for(const mutate of [
  s=>s.git_source.git_commit=prior.commit,
  s=>s.git_source.git_branch='main',
  s=>s.tasks[0].notebook_task.notebook_path=prior.path,
  s=>s.tasks[0].compute.hardware_accelerator='GPU_1xH100',
  s=>s.tasks[0].max_retries=1,
  s=>s.tasks[0].libraries=[{pypi:{package:'unexpected'}}],
  s=>s.tasks.push({...s.tasks[0]}),
  s=>s.timeout_seconds++,
  s=>s.schedule={}
 ]){
  const settings=p.settings();mutate(settings);
  assert.equal(p.jobOK({job_id:9,run_as_user_name:A10_RUNNER,settings}),false);
 }
});

test('V10 is separately pinned, reviewed and cannot override settings',()=>{
 const q=nativeProfile('v10functional');
 const r=JSON.parse(readFileSync(new URL('../V10_FUNCTIONAL_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(q.commit,r.commit);assert.equal(q.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),q.bundle);
 assert.equal(r.ci_run_id,49215912122);assert.equal(r.ci_conclusion,'success');
 assert.equal(r.parent_run_id,751481939634951);assert.equal(r.parent_review_digest,nativeProfile('v9brecovery').bundle);
 assert.equal(r.files.length,28);assert.equal(new Set(r.files.map(x=>x.path)).size,28);
 assert.equal(q.timeout,1800);assert.equal(q.accelerator,'GPU_1xA10');
 assert.notEqual(q.request,nativeProfile('v9brecovery').request);
 const job={job_id:1,run_as_user_name:A10_RUNNER,settings:q.settings()};
 assert.equal(q.jobOK(job),true);assert.equal(nativeProfile('v9brecovery').jobOK(job),false);
 for(const edit of [j=>j.settings.git_source.git_branch='main',j=>j.settings.git_source.git_commit='a'.repeat(40),j=>j.settings.tasks[0].compute.hardware_accelerator='GPU_1xH100',j=>j.settings.tasks[0].notebook_task.base_parameters={override:'x'},j=>j.settings.timeout_seconds=3600,j=>j.settings.schedule={},j=>j.settings.tasks[0].max_retries=1,j=>j.settings.queue.enabled=true,j=>j.run_as_user_name='other']){
  const bad=structuredClone(job);edit(bad);assert.equal(q.jobOK(bad),false);
 }
});
test('V10 completion and quality are separate; forged acceptance is rejected',()=>{
 const versions=['v7','v8','v9','v9b'],hex='a'.repeat(64),p=()=>({wins:0,losses:0,delta:0,mcnemar_p:1}),count=()=>({tested:168,correct:0});
 const q={status:'A10G_V10_FUNCTIONAL_FUSION_COMPLETED',gpu:'NVIDIA A10G',source_v9b_run:751481939634951,source_v9_run:1053047541403595,source_v7_run:906575135843923,parent_manifest_sha256:'bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661',peers:27,blocks:56,retained_datasets:29,external_datasets_admitted:0,reload_exact:true,full_fusion:false,general_phase_locked:true,promotion_allowed:false,production_ready:false,report_sha256:hex,checkpoint_manifest_sha256:hex,checkpoint:{status:'PRIVATE_CHECKPOINT_READBACK_VERIFIED',path:'/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10',bytes:100,manifest_sha256:hex,public_distribution:false},training:{steps:1024,presentations:8192,replay_presentations:2048,curriculum_presentations:6144,seconds:100},peak_reserved_bytes:1000,elapsed_seconds:200,additional_validation_before:{rows:57,ce:2},additional_validation_after:{rows:57,ce:2},panel_176:{overall:{tested:176,v7_correct:12,v8_correct:12,regressions_vs_v7:0,wins_vs_v7:0},families:{scanner:{tested:20,v8_correct:11}},scanner_majority:{majority_correct:11,candidate_correct:11}},fresh_v10:{v10:count(),baselines:Object.fromEntries(versions.map(v=>[v,count()])),comparisons:Object.fromEntries(versions.map(v=>[v,p()])),provenance:{seed_drawn_after_training:true,external_independent:false,exact_prompt_overlap:0,ngram_overlap:0,task_sha256:hex},majority:{majority_correct:7,candidate_correct:0,families:Object.fromEntries(Array.from({length:7},(_,i)=>[i,{tested:24,majority_correct:1,candidate_correct:0}]))}},ablations:{expansion:p(),all_peers:p()},transfer_v10:{tested:24,correct:{logic:0}},acceptance_checks:{panel_over_12:false,no_regressions:true,scanner_over_majority:false,fresh_over_family_majority:false,fresh_significant_all:false,transfer_over_0:false,peers_contribute:false},quality_acceptance:false};
 assert.equal(v10ResultOK(q),true);
 const staged=structuredClone(q);
 staged.status='A10G_V10_RESUMABLE_EVALUATION_COMPLETED';
 staged.training.complete=true;
 staged.evaluation_invocation_seconds=100;
 staged.checkpoint.path='/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_resumable_v1/candidates/'+'a'.repeat(32);
 assert.equal(v10StagedResultOK(staged,hex),true);
 assert.equal(v10ResultOK(staged),false);
 assert.equal(v10StagedResultOK(staged,'b'.repeat(64)),false);
 const eval1=structuredClone(staged);
 Object.assign(eval1,{stage:'evaluate',slot:1,source_identity:V10_FIRST_SOURCE_IDENTITY,candidate_manifest:V10_EVAL_CANDIDATE_MANIFEST,checkpoint_manifest_sha256:V10_EVAL_CANDIDATE_MANIFEST,progress_before:{records:0,steps:0},progress_after:{records:440,steps:0}});
 Object.assign(eval1.checkpoint,{path:V10_EVAL_CANDIDATE_PATH,bytes:839101659,manifest_sha256:V10_EVAL_CANDIDATE_MANIFEST});
 assert.equal(v10Eval1ResultOK(eval1),true);
 const eval2=structuredClone(eval1);eval2.slot=2;eval2.progress_before.records=267;
 assert.equal(v10Eval2ResultOK(eval2),true);
 for(const edit of [r=>r.slot=1,r=>r.progress_before.records=266,r=>r.progress_after.records=267,r=>r.progress_after.steps=1,r=>r.checkpoint.path='/tmp/other',r=>r.quality_acceptance=true]){
  const bad=structuredClone(eval2);edit(bad);assert.equal(v10Eval2ResultOK(bad),false);
 }
 assert.equal(v10StagedResultOK(eval1,V10_EVAL_CANDIDATE_MANIFEST),false);
 for(const edit of [r=>r.quality_acceptance=true,r=>r.acceptance_checks.peers_contribute=true,r=>r.checkpoint.path='/tmp/other',r=>r.checkpoint.bytes=1,r=>r.candidate_manifest='b'.repeat(64),r=>r.progress_after.steps=1,r=>r.progress_before.records=1,r=>r.slot=2]){
  const bad=structuredClone(eval1);edit(bad);assert.equal(v10Eval1ResultOK(bad),false);
 }
 staged.quality_acceptance=true;
 assert.equal(v10StagedResultOK(staged,hex),false);
 for(const edit of [r=>r.quality_acceptance=true,r=>r.acceptance_checks.scanner_over_majority=true,r=>r.fresh_v10.comparisons.v8.mcnemar_p=0,r=>r.fresh_v10.provenance.exact_prompt_overlap=1,r=>delete r.fresh_v10.baselines.v9b,r=>r.promotion_allowed=true,r=>r.blocks=55,r=>r.checkpoint.bytes=2**31]){
  const bad=structuredClone(q);edit(bad);assert.equal(v10ResultOK(bad),false);
 }
});


test('V10 timeout evidence exposes only bounded allowlisted markers and trace hints',()=>{
 const e=v10TimeoutEvidence({logs:'Bearer secret\nV10_STAGE_START joint_training\nV10_TRAIN_CHECKPOINT 64\nV10_TRAIN_CHECKPOINT 9999\nV10_STAGE_START password=secret\nV10_STAGE_START sensitiveToken123\nV10_STAGE_COMPLETE joint_training 1.2',error_trace:'File "private", line 1, in train_v10_joint\npassword=private',error:'secret',error_code:'TIMEDOUT',notebook_output:{result:'private'}});
 assert.deepEqual(e.stage_markers,[{event:'START',stage:'joint_training'},{event:'CHECKPOINT',step:64},{event:'COMPLETE',stage:'joint_training'}]);
 assert.deepEqual(e.trace_stage_hints,['training']);assert.equal(e.timeout_stage_verified,false);
 assert.equal(e.notebook_result_present,true);assert.equal(e.checkpoint_inspected,false);
 assert.doesNotMatch(JSON.stringify(e),/secret|private|Bearer|password|sensitiveToken123/);
 const no=v10TimeoutEvidence({error_code:'password=secret'});
 assert.equal(no.error_code,null);assert.equal(no.logs_available,false);assert.deepEqual(no.trace_stage_hints,[]);
});


test('V10 inventory is fixed CPU only, no overrides, and cannot certify remote capacity',()=>{
 const p=nativeProfile('v10inventory');
 assert.equal(p.commit,'bc9109cdb91f201fa06323abdfefc88468cc5637');assert.equal(p.bundle,'fb5d188b9a1b9c0a65934dece612cbceeeef674e9c1e69172782b1040ceca7e0');assert.equal(p.accelerator,null);assert.equal(p.timeout,900);
 assert.notEqual(p.request,nativeProfile('v10functional').request);
 const valid={job_id:8,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(valid),true);
 for(const edit of [j=>j.settings.tasks[0].compute={hardware_accelerator:'GPU_1xA10'},j=>j.settings.tasks[0].notebook_task.base_parameters={stage:'train'},j=>j.settings.timeout_seconds=1800,j=>j.settings.tasks[0].max_retries=1,j=>j.settings.git_source.git_commit='a'.repeat(40)]){
  const j=structuredClone(valid);edit(j);assert.equal(p.jobOK(j),false);
 }
 const report={status:'V10_READONLY_INVENTORY_COMPLETED',read_only:true,training_performed:false,gpu_requested:false,original:{checkpoint_status:'ABSENT',provider_run_bound:false},continuation:{status:'ABSENT'},mount_observation:{available_bytes:100000,authoritative_remote_quota:false},remote_storage_capacity_verified:false};
 assert.equal(v10InventoryResultOK(report),true);
 assert.equal(v10InventoryResultOK({...report,remote_storage_capacity_verified:true}),false);
 assert.equal(v10InventoryResultOK({...report,gpu_requested:true}),false);
});

import {nextStagedAction,stagedSettings,stagedJobOK,STAGED_COMMIT,STAGED_CI_RUN,STAGED_MANIFEST_RUN,STAGED_MANIFEST_ARTIFACT,STAGED_BUNDLE_DIGEST,STAGED_SOURCE_IDENTITY,STAGED_RUNNER_SHA256,STAGED_WORKSPACE,REQUIRED_LOGICAL_BYTES,MAX_TOTAL_SECONDS} from './general-v10-staged-contract.mjs';
const stageReview={commit:STAGED_COMMIT,ci_run_id:STAGED_CI_RUN,ci_conclusion:'success',manifest_ci_run_id:STAGED_MANIFEST_RUN,manifest_artifact_id:STAGED_MANIFEST_ARTIFACT,source_identity:STAGED_SOURCE_IDENTITY,bundle_digest:STAGED_BUNDLE_DIGEST,runner_sha256:STAGED_RUNNER_SHA256,workspace:STAGED_WORKSPACE};
const stageCapacity={workspace:stageReview.workspace,bundle_digest:stageReview.bundle_digest,provider_enrollment:'FREE_EDITION',paid_compute:false,remote_quota_verified:true,gpu_availability_verified:true,authoritative_remaining_bytes:REQUIRED_LOGICAL_BYTES,accelerator:'GPU_1xA10',observed_at:100,evidence_digest:'d'.repeat(64)};
const decide=(receipts=[],capacity=stageCapacity,review=stageReview)=>nextStagedAction({review,capacity,receipts,now:101});
const receipt=(stage,slot,before,after,extra={})=>({stage,slot,run_id:slot+(stage==='train'?100:200),job_id:slot+(stage==='train'?300:400),workspace:stageReview.workspace,source_commit:STAGED_COMMIT,bundle_digest:stageReview.bundle_digest,paid_compute:false,journal_status:'TERMINAL',state:'TERMINATED',result:'SUCCESS',task_result:'SUCCESS',
 job:{job_id:slot+(stage==='train'?300:400),run_as_user_name:A10_RUNNER,settings:stagedSettings(stage,slot)},
 report:{stage,slot,source_identity:stageReview.source_identity,effective_runner_sha256:stageReview.runner_sha256,promotion_allowed:false,quality_acceptance:false,status:'V10_STAGE_PAUSED',progress_before:before,progress_after:after,...extra}});
test('staged infrastructure is fixed, bounded and incapable of granting launch authority',()=>{
 assert.equal(MAX_TOTAL_SECONDS,10800);
 const q=decide();assert.equal(q.stage,'train');assert.equal(q.slot,1);assert.equal(q.launch_authorized,false);
 assert.throws(()=>stagedSettings('arbitrary',1));assert.throws(()=>stagedSettings('train',4));
 const j={job_id:1,run_as_user_name:A10_RUNNER,settings:stagedSettings('train',1)};
 assert.equal(stagedJobOK(j,'train',1),true);assert.equal(stagedJobOK(j,'train',2),false);
 j.settings.tasks[0].notebook_task.base_parameters.extra='override';assert.equal(stagedJobOK(j,'train',1),false);
 for(const patch of [{remote_quota_verified:false},{gpu_availability_verified:false},{paid_compute:true},{observed_at:999},{observed_at:-1000},{authoritative_remaining_bytes:1},{workspace:'other'},{bundle_digest:'e'.repeat(64)}]){
  assert.equal(decide([],{...stageCapacity,...patch}).reason,'PROVIDER_CAPACITY_REQUIRED');
 }
 for(const patch of [{ci_conclusion:'failure'},{source_identity:'0'.repeat(64)},{bundle_digest:'0'.repeat(64)},{runner_sha256:'0'.repeat(64)},{workspace:'other'},{manifest_artifact_id:1},{manifest_ci_run_id:1}]){
  assert.equal(decide([],stageCapacity,{...stageReview,...patch}).reason,'IMMUTABLE_REVIEW_REQUIRED');
 }
});
test('staged ledger prevents duplicate, ambiguous, unproductive and out-of-order jobs',()=>{
 const zero={records:0,steps:0},one={records:10,steps:128},two={records:20,steps:256},three={records:30,steps:384};
 const a=receipt('train',1,zero,one),b=receipt('train',2,one,two),c=receipt('train',3,two,three);
 assert.equal(decide([a]).slot,2);assert.equal(decide([a,b]).slot,3);assert.equal(decide([a,b,c]).reason,'STAGE_INVOCATION_CAP');
 assert.equal(decide([a,a]).reason,'LEDGER_IDENTITY_MISMATCH');
 assert.equal(decide([b]).reason,'LEDGER_IDENTITY_MISMATCH');
 assert.equal(decide([{...a,journal_status:'ACTIVE'}]).reason,'RECONCILE_EXISTING_RUN');
 assert.equal(decide([{...a,result:'TIMEDOUT'}]).reason,'TERMINAL_FAILURE_REVIEW');
 assert.equal(decide([receipt('train',1,zero,zero)]).reason,'NO_VERIFIED_PROGRESS');
 assert.equal(decide([receipt('train',1,one,two)]).reason,'REPORT_OR_PROGRESS_MISMATCH');
});
test('evaluation requires exact completed training and immutable candidate',()=>{
 const zero={records:0,steps:0},full={records:100,steps:1024},manifest='f'.repeat(64);
 const done=receipt('train',1,zero,full,{status:'V10_TRAINING_COMPLETE',steps:1024,checkpoint_manifest_sha256:manifest,checkpoint_path:'/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_resumable_v1/candidates/'+'a'.repeat(32),checkpoint_bytes:100,reload_exact:true});
 const q=decide([done]);assert.equal(q.stage,'evaluate');assert.equal(q.slot,1);assert.equal(q.candidate_manifest,manifest);
 const ev=receipt('evaluate',1,zero,{records:12,steps:0},{candidate_manifest:manifest});
 assert.equal(decide([done,ev]).slot,2);assert.equal(decide([ev]).reason,'LEDGER_IDENTITY_MISMATCH');
 assert.equal(decide([done,{...ev,report:{...ev.report,candidate_manifest:'0'.repeat(64)}}]).reason,'CANDIDATE_MISMATCH');
 assert.equal(decide([{...done,report:{...done.report,reload_exact:false}}]).reason,'TRAINING_COMPLETION_INVALID');
});


test('one-shot recovery smoke fixed profile and result never certify quota or intelligence',()=>{
 const p=nativeProfile('v10smoke');
 const r=JSON.parse(readFileSync(new URL('../V10_GPU_SMOKE_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(p.commit,r.commit);assert.equal(p.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),p.bundle);
 assert.equal(p.timeout,900);assert.equal(p.accelerator,'GPU_1xA10');
 assert.notEqual(p.request,nativeProfile('v10functional').request);
 const valid={job_id:9,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(valid),true);assert.equal(nativeProfile('v10functional').jobOK(valid),false);
 for(const edit of [j=>j.settings.tasks[0].notebook_task.base_parameters={override:'x'},j=>j.settings.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',j=>j.settings.tasks[0].max_retries=1,j=>j.settings.timeout_seconds=1800,j=>j.settings.queue.enabled=true]){
  const j=structuredClone(valid);edit(j);assert.equal(p.jobOK(j),false);
 }
 const report={status:'V10_GPU_RECOVERY_SMOKE_COMPLETED',gpu:'NVIDIA A10G',parent_manifest:'bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661',peers:27,resumed_steps:2,total_optimizer_steps:4,exact_resume_parity:true,snapshot_bytes:[100,110],peak_reserved_bytes:1000,persistent_writes:false,remote_quota_verified:false,quality_acceptance:false,promotion_allowed:false};
 assert.equal(v10SmokeResultOK(report),true);
 assert.equal(v10SmokeResultOK({...report,exact_resume_parity:false}),true);
 for(const patch of [{persistent_writes:true},{quality_acceptance:true},{remote_quota_verified:true},{promotion_allowed:true},{snapshot_bytes:[1024**3+1,1]},{exact_resume_parity:'true'}]){
  assert.equal(v10SmokeResultOK({...report,...patch}),false);
 }
});


test('bounded V10 first slice is fixed and cannot certify full training or quota',()=>{
 const p=nativeProfile('v10first');
 const r=JSON.parse(readFileSync(new URL('../V10_FIRST_SLICE_REVIEW_RECEIPT.json',import.meta.url),'utf8'));
 assert.equal(p.commit,r.commit);assert.equal(p.bundle,r.digest);
 assert.equal(createHash('sha256').update(JSON.stringify(r.files)).digest('hex'),p.bundle);
 assert.equal(p.timeout,1800);assert.equal(p.accelerator,'GPU_1xA10');
 assert.notEqual(p.request,nativeProfile('v10smoke').request);
 const job={job_id:10,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(job),true);
 for(const edit of [j=>j.settings.tasks[0].notebook_task.base_parameters={slot:'2'},j=>j.settings.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000',j=>j.settings.tasks[0].max_retries=1,j=>j.settings.timeout_seconds=3600,j=>j.settings.queue.enabled=true]){
  const j=structuredClone(job);edit(j);assert.equal(p.jobOK(j),false);
 }
 const report={status:'V10_TRAINING_PAUSED',stage:'train',slot:1,first_slice:true,source_identity:V10_FIRST_SOURCE_IDENTITY,target_steps:1024,steps:128,progress_before:{steps:0,records:0},progress_after:{steps:128,records:67},checkpoint_readback_verified:true,storage_limit_bytes:1342177280,storage_bytes:1000000000,remote_quota_verified:false,gpu:'NVIDIA A10G',peak_reserved_bytes:6000000000,quality_acceptance:false,promotion_allowed:false,candidate_manifest:null};
 assert.equal(v10FirstResultOK(report),true);
 for(const patch of [{steps:129},{slot:2},{storage_bytes:1342177281},{remote_quota_verified:true},{checkpoint_readback_verified:false},{quality_acceptance:true},{candidate_manifest:'0'.repeat(64)},{progress_before:{steps:1,records:1}}])assert.equal(v10FirstResultOK({...report,...patch}),false);
});


test('V10 continuation slot2 pins exact prior source, stage and candidate identity',()=>{
 const p=nativeProfile('v10continue2'),first=nativeProfile('v10first');
 assert.equal(p.commit,first.commit);assert.equal(p.bundle,first.bundle);assert.notEqual(p.request,first.request);
 const j={job_id:11,run_as_user_name:A10_RUNNER,settings:p.settings()};
 assert.equal(p.jobOK(j),true);assert.equal(first.jobOK(j),false);
 for(const params of [{stage:'train',slot:'1'},{stage:'train',slot:'3'},{stage:'evaluate',slot:'2'},{stage:'train',slot:'2',extra:'x'},{}]){
  const bad=structuredClone(j);bad.settings.tasks[0].notebook_task.base_parameters=params;assert.equal(p.jobOK(bad),false);
 }
 const prior={status:'V10_TRAINING_PAUSED',stage:'train',slot:1,first_slice:true,source_identity:V10_FIRST_SOURCE_IDENTITY,target_steps:1024,steps:128,progress_before:{steps:0,records:0},progress_after:{steps:128,records:68},checkpoint_readback_verified:true,storage_limit_bytes:1342177280,storage_bytes:892574250,remote_quota_verified:false,gpu:'NVIDIA A10G',peak_reserved_bytes:12213813248,quality_acceptance:false,promotion_allowed:false,candidate_manifest:null};
 assert.equal(v10Continue2PriorOK(prior),true);assert.equal(v10Continue2PriorOK({...prior,storage_bytes:1}),false);
 const report={status:'V10_TRAINING_PAUSED',stage:'train',slot:2,source_identity:V10_FIRST_SOURCE_IDENTITY,target_steps:1024,steps:512,progress_before:{steps:128,records:68},progress_after:{steps:512,records:72},quality_acceptance:false,promotion_allowed:false,candidate_manifest:null};
 assert.equal(v10Continue2ResultOK(report),true);
 for(const patch of [{slot:1},{source_identity:'0'.repeat(64)},{progress_before:{steps:0,records:0}},{progress_after:{steps:512,records:68}},{steps:1025},{quality_acceptance:true}])assert.equal(v10Continue2ResultOK({...report,...patch}),false);
 const completed={...report,status:'V10_TRAINING_COMPLETE',steps:1024,progress_after:{steps:1024,records:80},checkpoint_manifest_sha256:'a'.repeat(64),checkpoint_path:'/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_bounded_v2/candidates/'+'a'.repeat(32),checkpoint_bytes:839101658,reload_exact:true};
 assert.equal(v10Continue2ResultOK(completed),true);
 assert.equal(v10Continue2ResultOK({...completed,reload_exact:false}),false);
 assert.equal(v10Continue2ResultOK({...completed,checkpoint_path:'/tmp/other'}),false);
});


test('fixed V10 evaluation only accepts exact trained candidate and monotone evaluation progress',()=>{
 const p=nativeProfile('v10eval1'),train=nativeProfile('v10continue2');
 assert.equal(p.commit,train.commit);assert.equal(p.bundle,train.bundle);assert.notEqual(p.request,train.request);
 const j={job_id:12,run_as_user_name:A10_RUNNER,settings:p.settings()};assert.equal(p.jobOK(j),true);assert.equal(train.jobOK(j),false);
 for(const params of [{stage:'train',slot:'1'},{stage:'evaluate',slot:'2'},{stage:'evaluate',slot:'1',extra:'x'},{}]){
  const bad=structuredClone(j);bad.settings.tasks[0].notebook_task.base_parameters=params;assert.equal(p.jobOK(bad),false);
 }
 const prior={status:'V10_TRAINING_COMPLETE',stage:'train',slot:2,source_identity:V10_FIRST_SOURCE_IDENTITY,steps:1024,progress_before:{steps:128,records:68},progress_after:{steps:1024,records:76},quality_acceptance:false,promotion_allowed:false,candidate_manifest:null,checkpoint_manifest_sha256:V10_EVAL_CANDIDATE_MANIFEST,checkpoint_path:V10_EVAL_CANDIDATE_PATH,checkpoint_bytes:839101659,reload_exact:true};
 assert.equal(v10Eval1PriorOK(prior),true);assert.equal(v10Eval1PriorOK({...prior,steps:1023}),false);assert.equal(v10Eval1PriorOK({...prior,checkpoint_manifest_sha256:'a'.repeat(64)}),false);
 const q={status:'V10_STAGE_PAUSED',stage:'evaluate',slot:1,source_identity:V10_FIRST_SOURCE_IDENTITY,candidate_manifest:V10_EVAL_CANDIDATE_MANIFEST,progress_before:{steps:0,records:0},progress_after:{steps:0,records:42},quality_acceptance:false,promotion_allowed:false};
 assert.equal(v10Eval1ResultOK(q),true);
 for(const patch of [{progress_after:{steps:1,records:42}},{progress_after:{steps:0,records:0}},{candidate_manifest:'a'.repeat(64)},{quality_acceptance:true},{stage:'train'}])assert.equal(v10Eval1ResultOK({...q,...patch}),false);
});


test('V10 evaluation continuation pins exact pause and slot two only',()=>{
 const p=nativeProfile('v10eval2'),first=nativeProfile('v10eval1');
 assert.equal(p.commit,first.commit);assert.equal(p.bundle,first.bundle);assert.notEqual(p.request,first.request);
 const j={job_id:13,run_as_user_name:A10_RUNNER,settings:p.settings()};assert.equal(p.jobOK(j),true);assert.equal(first.jobOK(j),false);
 for(const params of [{stage:'train',slot:'2'},{stage:'evaluate',slot:'1'},{stage:'evaluate',slot:'3'},{stage:'evaluate',slot:'2',extra:'x'},{}]){
  const bad=structuredClone(j);bad.settings.tasks[0].notebook_task.base_parameters=params;assert.equal(p.jobOK(bad),false);
 }
 const q={status:'V10_STAGE_PAUSED',interrupted_stage:'ablate-blocks-0004',stage:'evaluate',slot:1,source_identity:V10_FIRST_SOURCE_IDENTITY,candidate_manifest:V10_EVAL_CANDIDATE_MANIFEST,progress_before:{steps:0,records:0},progress_after:{steps:0,records:267},quality_acceptance:false,promotion_allowed:false};
 assert.equal(v10Eval2PriorOK(q),true);
 assert.equal(v10Eval2PriorOK({...q,interrupted_stage:'other'}),false);
 assert.equal(v10Eval2PriorOK({...q,progress_after:{steps:0,records:266}}),false);
 const next={...q,slot:2,progress_before:{steps:0,records:267},progress_after:{steps:0,records:350}};
 assert.equal(v10Eval2ResultOK(next),true);
 assert.equal(v10Eval2ResultOK({...next,progress_before:{steps:0,records:0}}),false);
 assert.equal(v10Eval2ResultOK({...next,progress_after:{steps:0,records:267}}),false);
});

import {v10Eval2AllocationFailureOK} from './general-native-a10-contract.mjs';
test('one bounded V10 retry accepts only exact zero-execution quota failure and immutable slot 2',()=>{
 const p=nativeProfile('v10eval2retry'),old=nativeProfile('v10eval2');
 assert.notEqual(p.request,old.request);assert.notEqual(p.name,old.name);assert.notEqual(p.gate,old.gate);assert.equal(p.commit,old.commit);assert.equal(p.bundle,old.bundle);assert.equal(p.timeout,1800);assert.equal(p.accelerator,'GPU_1xA10');
 const j={job_id:15,run_as_user_name:A10_RUNNER,settings:p.settings()};assert.equal(p.jobOK(j),true);assert.equal(old.jobOK(j),false);
 for(const edit of [x=>x.settings.tasks[0].notebook_task.base_parameters={stage:'train',slot:'2'},x=>x.settings.tasks[0].max_retries=1,x=>x.settings.tasks[0].compute.hardware_accelerator='GPU_1xRTX6000']){const b=structuredClone(j);edit(b);assert.equal(p.jobOK(b),false);}
 const state={life_cycle_state:'INTERNAL_ERROR',result_state:'TIMEDOUT',state_message:'RESOURCE_EXHAUSTED [ai-compute:gpu-quota-denied]'};
 const f={run_id:440211184674865,job_id:100756112870191,run_type:'JOB_RUN',state,execution_duration:0,setup_duration:1833000,tasks:[{task_key:'vincent',state,notebook_task:{source:'GIT',notebook_path:p.path}}]};
 assert.equal(v10Eval2AllocationFailureOK(f),true);
 for(const patch of [{execution_duration:1},{run_id:1},{job_id:1},{state:{...state,result_state:'SUCCESS'}},{tasks:[{...f.tasks[0],state:{...state,state_message:'ordinary timeout'}}]}])assert.equal(v10Eval2AllocationFailureOK({...f,...patch}),false);
});

import {v10Eval2RecoveryFailureOK,v10Eval2RecoveryHistoryOK,V10_EVAL2_RECOVERY_JOB,V10_EVAL2_RECOVERY_PRIOR} from './general-native-a10-contract.mjs';
test('V10 recovery uses same reviewed job, unique request, and exact terminal zero-execution history',()=>{
 const p=nativeProfile('v10eval2recover'),old=nativeProfile('v10eval2retry');
 assert.equal(p.name,old.name);assert.deepEqual(p.settings(),old.settings());assert.notEqual(p.request,old.request);assert.equal(p.gate,old.gate);assert.equal(p.commit,old.commit);assert.equal(p.timeout,1800);
 const state={life_cycle_state:'INTERNAL_ERROR',result_state:'TIMEDOUT',state_message:'RESOURCE_EXHAUSTED [ai-compute:gpu-quota-denied]'};
 const f={run_id:V10_EVAL2_RECOVERY_PRIOR,job_id:V10_EVAL2_RECOVERY_JOB,run_type:'JOB_RUN',state,execution_duration:0,setup_duration:1827000,tasks:[{task_key:'vincent',state,notebook_task:{source:'GIT',notebook_path:p.path}}]};
 assert.equal(v10Eval2RecoveryFailureOK(f),true);assert.equal(v10Eval2RecoveryFailureOK({...f,execution_duration:1}),false);assert.equal(v10Eval2RecoveryFailureOK({...f,job_id:1}),false);
 const h=[{run_id:f.run_id,state:'INTERNAL_ERROR'}];assert.equal(v10Eval2RecoveryHistoryOK(h),true);assert.equal(v10Eval2RecoveryHistoryOK([...h,{run_id:2,state:'RUNNING'}]),false);assert.equal(v10Eval2RecoveryHistoryOK([]),false);assert.equal(v10Eval2RecoveryHistoryOK([{run_id:f.run_id,state:'RUNNING'}]),false);
});

import {V10_ALLOCATION_TERMINAL_RECEIPTS,v10AllocationHistoryEvidenceOK} from './general-native-a10-contract.mjs';
test('Deleted historical quota refusals require exact consumed terminal journal and empty current history',()=>{
 for(const kind of ['v10eval2','v10eval2recover']){const r=V10_ALLOCATION_TERMINAL_RECEIPTS[kind],rec={status:'TERMINAL',approval_id:r.approval_id,run_id:r.run_id};assert.equal(v10AllocationHistoryEvidenceOK(kind,[],rec,null,400),true);for(const code of [401,403,404,429,500,'contract',null])assert.equal(v10AllocationHistoryEvidenceOK(kind,[],rec,null,code),false);assert.equal(v10AllocationHistoryEvidenceOK(kind,[],{...rec,status:'TRACKING'},null,400),false);assert.equal(v10AllocationHistoryEvidenceOK(kind,[],{...rec,approval_id:'0'.repeat(32)},null,400),false);assert.equal(v10AllocationHistoryEvidenceOK(kind,[{run_id:1,state:'RUNNING'}],rec,null,400),false);assert.equal(v10AllocationHistoryEvidenceOK(kind,[],rec,{run_id:r.run_id},null),false);}
});

// Pure, offline-reviewable staged execution contract. No network, secrets,
// provider submission, or authority to admit a job. The production executor
// must supply independently verified immutable review, provider receipts, and
// the existing shared lease; never accept these objects from caller payloads.
import {A10_RUNNER,A10_REPO,v10StagedResultOK} from './general-native-a10-contract.mjs';

export const STAGED_COMMIT='38efb3c7d8734a326a278387095f15e998ac73f2';
export const STAGED_CI_RUN=49230221397;
export const STAGED_MANIFEST_RUN=49231717060;
export const STAGED_MANIFEST_ARTIFACT=16725771578;
export const STAGED_BUNDLE_DIGEST='b122ab35e62b7b02cadb7784bb23c1d0a00881f04edab41a7fd2fd43b1bdde6e';
export const STAGED_SOURCE_IDENTITY='a7b52f97674e4ec8cf9bf7970842ac28214a5ad7cf25e207a38dc01cc4204f3e';
export const STAGED_RUNNER_SHA256='a529f50e173315f5ece8d858c924a54b5e320aadfb131a75c5011a05629af773';
export const STAGED_WORKSPACE='7474647262437809';
export const STAGED_PATH='notebooks/51_vincent_v10_resumable';
export const STAGE_TIMEOUT=1800;
export const MAX_STAGE_SLOTS=3;
export const MAX_TOTAL_SECONDS=2*MAX_STAGE_SLOTS*STAGE_TIMEOUT;
export const REQUIRED_LOGICAL_BYTES=20*1024**3;
const hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const pos=x=>Number.isSafeInteger(x)&&x>0;
const integer=(x,max)=>Number.isSafeInteger(x)&&x>=0&&x<=max;
const fixed=(stage,slot)=>['train','evaluate'].includes(stage)&&Number.isInteger(slot)&&slot>=1&&slot<=MAX_STAGE_SLOTS;
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
const candidatePath=x=>typeof x==='string'&&/^\/Volumes\/workspace\/default\/vincent_checkpoints\/native_sampled_functional_fusion_v10_resumable_v1\/candidates\/[a-f0-9]{32}$/.test(x);
export function stagedSettings(stage,slot){
 if(!fixed(stage,slot))throw Error('Unknown fixed V10 stage slot');
 return {name:'Vincent-V10-Staged-38efb3c-'+stage+'-'+slot,run_as:{service_principal_name:A10_RUNNER},
  git_source:{git_url:A10_REPO,git_provider:'gitHub',git_commit:STAGED_COMMIT},timeout_seconds:STAGE_TIMEOUT,
  max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],
  tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:STAGED_PATH,base_parameters:{stage,slot:String(slot)}},
  compute:{hardware_accelerator:'GPU_1xA10'},environment_key:'gpu',timeout_seconds:STAGE_TIMEOUT,max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
}
// Exact reviewed settings only; provider normalization requires separately
// reviewed adapter, not accepting extra caller-controlled configuration.
export function stagedJobOK(job,stage,slot){
 return fixed(stage,slot)&&pos(job?.job_id)&&job.run_as_user_name===A10_RUNNER&&
 canonical(job.settings)===canonical(stagedSettings(stage,slot));
}
function progress(p){return p&&integer(p.records,1024)&&integer(p.steps,1024);}
function equalProgress(a,b){return progress(a)&&progress(b)&&a.records===b.records&&a.steps===b.steps;}
function validProgress(a,b){return progress(a)&&progress(b)&&b.records>=a.records&&b.steps>=a.steps;}
const hold=(reason)=>({status:'HOLD',reason,launch_authorized:false});
export function nextStagedAction({review,capacity,receipts,now}={}){
 // All evidence MUST come from trusted runtime adapters, not public requests.
 // This offline contract is deliberately unable to grant launch permission.
 if(!(review?.commit===STAGED_COMMIT&&review.ci_run_id===STAGED_CI_RUN&&review.ci_conclusion==='success'&&
 review.manifest_ci_run_id===STAGED_MANIFEST_RUN&&review.manifest_artifact_id===STAGED_MANIFEST_ARTIFACT&&
 review.source_identity===STAGED_SOURCE_IDENTITY&&review.bundle_digest===STAGED_BUNDLE_DIGEST&&
 review.runner_sha256===STAGED_RUNNER_SHA256&&review.workspace===STAGED_WORKSPACE))
 return hold('IMMUTABLE_REVIEW_REQUIRED');
 if(!Array.isArray(receipts)||receipts.length>2*MAX_STAGE_SLOTS)return hold('LEDGER_INVALID');
 let stage='train',slot=1,manifest=null,last={records:0,steps:0},finished=false,accepted=false;
 const runIDs=new Set(),jobIDs=new Set();
 for(const r of receipts){
  if(finished||!fixed(stage,slot)||r?.stage!==stage||r.slot!==slot||!pos(r.run_id)||!pos(r.job_id)||
   runIDs.has(r.run_id)||jobIDs.has(r.job_id)||r.workspace!==review.workspace||
   r.source_commit!==STAGED_COMMIT||r.bundle_digest!==review.bundle_digest||r.paid_compute!==false||
   !stagedJobOK(r.job,stage,slot)||r.job.job_id!==r.job_id)
   return hold('LEDGER_IDENTITY_MISMATCH');
  runIDs.add(r.run_id);jobIDs.add(r.job_id);
  if(r.journal_status!=='TERMINAL')return hold('RECONCILE_EXISTING_RUN');
  if(r.state!=='TERMINATED'||r.result!=='SUCCESS'||r.task_result!=='SUCCESS')return hold('TERMINAL_FAILURE_REVIEW');
  const q=r.report;
  if(!(q?.stage===stage&&q.slot===slot&&q.source_identity===review.source_identity&&
   q.effective_runner_sha256===review.runner_sha256&&q.promotion_allowed===false&&
   equalProgress(q.progress_before,last)&&validProgress(last,q.progress_after)))
   return hold('REPORT_OR_PROGRESS_MISMATCH');
  if(stage==='evaluate'&&(q.candidate_manifest!==manifest||q.progress_after.steps!==0))return hold('CANDIDATE_MISMATCH');
  if(stage==='train'&&q.status==='V10_TRAINING_COMPLETE'){
   if(q.quality_acceptance!==false||q.steps!==1024||q.progress_after.steps!==1024||
    !hex(q.checkpoint_manifest_sha256)||!candidatePath(q.checkpoint_path)||!pos(q.checkpoint_bytes)||
    q.checkpoint_bytes>1024**3||q.reload_exact!==true)return hold('TRAINING_COMPLETION_INVALID');
   manifest=q.checkpoint_manifest_sha256;stage='evaluate';slot=1;last={records:0,steps:0};continue;
  }
  if(stage==='evaluate'&&q.status==='A10G_V10_RESUMABLE_EVALUATION_COMPLETED'){
   if(!v10StagedResultOK(q,manifest))return hold('EVALUATION_COMPLETION_INVALID');
   finished=true;accepted=q.quality_acceptance;continue;
  }
  if(!(q.quality_acceptance===false&&
    (q.status==='V10_STAGE_PAUSED'||stage==='train'&&q.status==='V10_TRAINING_PAUSED')&&
    (q.progress_after.records>last.records||q.progress_after.steps>last.steps)))return hold('NO_VERIFIED_PROGRESS');
  last=q.progress_after;slot++;
 }
 if(finished)return {status:'EVALUATION_COMPLETE',quality_accepted:accepted,promotion_allowed:false,launch_authorized:false};
 if(!fixed(stage,slot))return hold('STAGE_INVOCATION_CAP');
 // Capacity must be verified by the enrolled provider, fresh and bound to
 // this review. Mount statvfs, mock CI and owner preference cannot satisfy it.
 if(!(Number.isSafeInteger(now)&&capacity?.workspace===review.workspace&&
 capacity.bundle_digest===review.bundle_digest&&capacity.provider_enrollment==='FREE_EDITION'&&
 capacity.paid_compute===false&&capacity.remote_quota_verified===true&&capacity.gpu_availability_verified===true&&
 capacity.authoritative_remaining_bytes>=REQUIRED_LOGICAL_BYTES&&Number.isSafeInteger(capacity.authoritative_remaining_bytes)&&
 capacity.accelerator==='GPU_1xA10'&&Number.isSafeInteger(capacity.observed_at)&&
 capacity.observed_at<=now&&now-capacity.observed_at<=300&&hex(capacity.evidence_digest)))
 return hold('PROVIDER_CAPACITY_REQUIRED');
 return {status:'REVIEWED_NEXT_SLOT_PROPOSAL',stage,slot,candidate_manifest:manifest,settings:stagedSettings(stage,slot),
 max_total_seconds:MAX_TOTAL_SECONDS,launch_authorized:false};
}

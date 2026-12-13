import {freeEditionEnrollment} from './general-native-runtime.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
import {digestHex} from './file-admission.mjs';
import {nativeProfile} from './general-native-a10-contract.mjs';
const id=x=>Number.isSafeInteger(x)&&x>0;
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
export function createA10Runtime(env,{journal,api=makeGeneralDatabricksTransport(env),clock=()=>Math.floor(Date.now()/1000),inspect=inspectReadiness,kind='a10'}={}){
 const profile=nativeProfile(kind);
 const {commit:A10_COMMIT,path:A10_PATH,runner:A10_RUNNER,repo:A10_REPO,timeout:A10_TIMEOUT,request:A10_REQUEST,bundle:A10_BUNDLE,jobOK:a10JobOK}=profile;
 const enabled=()=>env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&env[profile.gate]==='true'&&!!freeEditionEnrollment(env);
 async function reviewed(){
  if(kind==='stage'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_STAGE_REVIEW??'null');
   return r?.schema==='vincent-reviewed-stage-v1'&&r.commit===A10_COMMIT&&r.ci_run_id===49126302208&&
    r.ci_conclusion==='success'&&r.metadata_commit==='9fc244a5c4058aec477c338a7ea37a6cebe83574'&&
    r.digest===A10_BUNDLE&&Array.isArray(r.files)&&r.files.length===6&&
    r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&
    await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE;
  }
  const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_REVIEW_RECEIPT??'null');
  return r?.schema==='vincent-immutable-source-review-v1'&&r.commit===A10_COMMIT&&r.path===A10_PATH+'.py'&&
    r.repository==='ahmednabeelshah/vincent-ai'&&r.bundle_digest===A10_BUNDLE&&r.review_workflow==='vincent-native-runtime-check-20261213-v41';
 }
 const approvalDigest=(jobId,sha)=>digestHex('SHA-256',JSON.stringify([kind==='a10'?'vincent-native-a10-preflight-v1':'vincent-native-input-stage-v1',jobId,A10_REQUEST,A10_BUNDLE,sha]));
 async function register(){
  if(!enabled()||!await reviewed())return {status:'DENIED'};
  const e=await inspect(env,api);
  if(e.status!=='SCOPED_EVIDENCE_VERIFIED'||!e.runner_verified||!e.both_registries_idle||e.visible_active_count!==0)return {status:'HOLD_MANAGED_INVENTORY'};
  const {job,created}=await api.ensureNativeA10Job(kind);
  if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  return {status:profile.registered,job_id:job.job_id,canonical_digest:await settingsDigest(job.settings),created,
    source_commit:A10_COMMIT,bundle_digest:A10_BUNDLE,accelerator:profile.accelerator,timeout_seconds:A10_TIMEOUT,paid_compute:false};
 }
 async function submit(reg){
  if(!enabled()||!await reviewed()||reg?.status!==profile.registered||!id(reg.job_id))return {status:'DENIED'};
  const cur=await journal.current();if(cur?.status!=='IDLE')return {status:'HOLD_JOURNAL',state:cur?.status,run_id:cur?.run_id??null};
  const job=await api.findNativeA10Job(kind);
  if(job?.job_id!==reg.job_id||!a10JobOK(job)||await settingsDigest(job.settings)!==reg.canonical_digest)return {status:'HOLD_JOB_SETTINGS'};
  const history=await api.listNativeA10Runs(job.job_id,kind);
  if(history.length)return {status:kind==='stage'?'EXISTING_STAGE_RUN':'EXISTING_A10_RUN',...history[0],job_id:job.job_id};
  const active=await api.listActiveRuns(),now=clock();
  if(active.length)return {status:'HOLD_ACTIVE_RUN'};
  const approval_sha256=await approvalDigest(job.job_id,reg.canonical_digest);
  const lease=await journal.reserve({approval:{approval_id:A10_REQUEST,approval_sha256,expires:now+A10_TIMEOUT+120,verified:true},
   inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:active},now});
  if(lease?.status!=='RESERVED')return {status:lease?.status??'HOLD_LEASE'};
  if((await journal.markSubmissionUncertain({approval_id:A10_REQUEST,now:clock()}))?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
  try{
   const r=await api.runNativeA10({job_id:job.job_id,idempotency_token:approval_sha256},reg.canonical_digest,kind);
   const o=await journal.registerObservedRun({approval_id:A10_REQUEST,approval_sha256,run_id:r.run_id});
   return {status:o?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',job_id:job.job_id,run_id:r.run_id,accelerator:profile.accelerator,settings_digest:reg.canonical_digest};
  }catch(e){return {status:'RECONCILE_SUBMISSION',provider_http_status:e.httpStatus??null,job_id:job.job_id};}
 }
 async function status(runId){
  if(!id(runId))return {status:'DENIED'};
  const cur=await journal.current(),rec=await journal.lookupRun({run_id:runId});
  if(!(rec?.run_id===runId&&rec.approval_id===A10_REQUEST)&&!(cur?.run_id===runId&&cur.approval_id===A10_REQUEST&&cur.recovery_required))return {status:'DENIED'};
  const job=await api.findNativeA10Job(kind);if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  const sha=await settingsDigest(job.settings);
  if(cur?.run_id===runId&&cur.approval_sha256!==await approvalDigest(job.job_id,sha))return {status:'HOLD_JOB_DIGEST'};
  const j=await api.getRun(runId),t=j.tasks?.[0];
  if(j.run_id!==runId||j.job_id!==job.job_id||j.run_type!=='JOB_RUN'||j.tasks?.length!==1||t?.task_key!=='vincent'||
     t.notebook_task?.source!=='GIT'||t.notebook_task?.notebook_path!==A10_PATH||
     (j.run_as_user_name!=null&&j.run_as_user_name!==A10_RUNNER)||(j.git_source?.git_url!=null&&j.git_source.git_url!==A10_REPO)||
     (j.git_source?.git_commit!=null&&j.git_source.git_commit!==A10_COMMIT)||
     (j.git_source?.git_snapshot?.used_commit!=null&&j.git_source.git_snapshot.used_commit!==A10_COMMIT)||
     (t.compute?.hardware_accelerator!=null&&t.compute.hardware_accelerator!==profile.accelerator))return {status:'HOLD_RUN_IDENTITY'};
  const out={status:profile.runStatus,run_id:runId,job_id:job.job_id,state:j.state?.life_cycle_state,result:j.state?.result_state??null,
   setup_duration_ms:j.setup_duration??null,execution_duration_ms:j.execution_duration??null,run_duration_ms:j.run_duration??null,
   task_state:t.state?.life_cycle_state??null,task_result:t.state?.result_state??null,provider_message:String(t.state?.state_message??j.state?.state_message??'').slice(0,400)};
  if(terminal.has(out.state)&&cur?.run_id===runId){
   const a=await api.listActiveRuns(),now=clock();
   if(!a.length)out.journal_status=(await journal.observeTerminal({approval_id:A10_REQUEST,run_id:runId,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[{run_id:runId,state:out.state}]}})).status;
  }
  if(out.result==='SUCCESS'&&id(t.run_id)){const o=await api.getOutput(t.run_id);if(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<32768){try{out.report=JSON.parse(o.notebook_output.result);}catch{out.report_status='INVALID_JSON';}}}
  if(kind==='stage'&&out.report){
   const q=out.report,files=q.files??{};
   const expected={'expert-chunks.json':'c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646',
     'terms/receipt.json':'af712da8c472e0c477bb63ac91e1e07bbd5d7690bff00dd14d60a99de92cf7d6',
     'corpus/reference-structured-clean.jsonl':'de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c',
     'corpus/receipt.json':'7a06981049e7c20bf953ccf8c9ac37497eab10b4f1e8be8173bf283a62c245ed',
     'validation/data/quant/corpus_v1/validation.jsonl':'0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343',
     'validation/data/quant/real_v2/validation.jsonl':'855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0'};
   out.staging_verified=q.status==='NATIVE_INPUTS_STAGED_VERIFIED'&&q.training_rows===30509&&q.validation_rows===2069&&
    q.staged_bytes===33427040&&q.frozen_test_copied===false&&q.weights_downloaded===false&&q.training_performed===false&&
    Object.keys(files).length===6&&Object.entries(expected).every(([k,h])=>files[k]?.sha256===h)&&
    q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  return out;
 }
 return Object.freeze({register,submit,status});
}

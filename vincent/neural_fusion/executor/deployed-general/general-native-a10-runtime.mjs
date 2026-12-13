import {freeEditionEnrollment} from './general-native-runtime.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
import {digestHex} from './file-admission.mjs';
import {A10_NAME,A10_COMMIT,A10_PATH,A10_RUNNER,A10_REPO,A10_TIMEOUT,A10_REQUEST,A10_BUNDLE,a10JobOK} from './general-native-a10-contract.mjs';
const id=x=>Number.isSafeInteger(x)&&x>0;
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
export function createA10Runtime(env,{journal,api=makeGeneralDatabricksTransport(env),clock=()=>Math.floor(Date.now()/1000),inspect=inspectReadiness}={}){
 const enabled=()=>env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&env.VINCENT_GENERAL_A10_PREFLIGHT_ENABLED==='true'&&!!freeEditionEnrollment(env);
 function reviewed(){
  const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_REVIEW_RECEIPT??'null');
  return r?.schema==='vincent-immutable-source-review-v1'&&r.commit===A10_COMMIT&&r.path===A10_PATH+'.py'&&
    r.repository==='ahmednabeelshah/vincent-ai'&&r.bundle_digest===A10_BUNDLE&&r.review_workflow==='vincent-native-runtime-check-20261213-v41';
 }
 const approvalDigest=(jobId,sha)=>digestHex('SHA-256',JSON.stringify(['vincent-native-a10-preflight-v1',jobId,A10_REQUEST,A10_BUNDLE,sha]));
 async function register(){
  if(!enabled()||!reviewed())return {status:'DENIED'};
  const e=await inspect(env,api);
  if(e.status!=='SCOPED_EVIDENCE_VERIFIED'||!e.runner_verified||!e.both_registries_idle||e.visible_active_count!==0)return {status:'HOLD_MANAGED_INVENTORY'};
  const {job,created}=await api.ensureNativeA10Job();
  if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  return {status:'REGISTERED_A10',job_id:job.job_id,canonical_digest:await settingsDigest(job.settings),created,
    source_commit:A10_COMMIT,bundle_digest:A10_BUNDLE,accelerator:'GPU_1xA10',timeout_seconds:A10_TIMEOUT,paid_compute:false};
 }
 async function submit(reg){
  if(!enabled()||!reviewed()||reg?.status!=='REGISTERED_A10'||!id(reg.job_id))return {status:'DENIED'};
  const cur=await journal.current();if(cur?.status!=='IDLE')return {status:'HOLD_JOURNAL',state:cur?.status,run_id:cur?.run_id??null};
  const job=await api.findNativeA10Job();
  if(job?.job_id!==reg.job_id||!a10JobOK(job)||await settingsDigest(job.settings)!==reg.canonical_digest)return {status:'HOLD_JOB_SETTINGS'};
  const history=await api.listNativeA10Runs(job.job_id);
  if(history.length)return {status:'EXISTING_A10_RUN',...history[0],job_id:job.job_id};
  const active=await api.listActiveRuns(),now=clock();
  if(active.length)return {status:'HOLD_ACTIVE_RUN'};
  const approval_sha256=await approvalDigest(job.job_id,reg.canonical_digest);
  const lease=await journal.reserve({approval:{approval_id:A10_REQUEST,approval_sha256,expires:now+A10_TIMEOUT+120,verified:true},
   inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:active},now});
  if(lease?.status!=='RESERVED')return {status:lease?.status??'HOLD_LEASE'};
  if((await journal.markSubmissionUncertain({approval_id:A10_REQUEST,now:clock()}))?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
  try{
   const r=await api.runNativeA10({job_id:job.job_id,idempotency_token:approval_sha256},reg.canonical_digest);
   const o=await journal.registerObservedRun({approval_id:A10_REQUEST,approval_sha256,run_id:r.run_id});
   return {status:o?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',job_id:job.job_id,run_id:r.run_id,accelerator:'GPU_1xA10',settings_digest:reg.canonical_digest};
  }catch(e){return {status:'RECONCILE_SUBMISSION',provider_http_status:e.httpStatus??null,job_id:job.job_id};}
 }
 async function status(runId){
  if(!id(runId))return {status:'DENIED'};
  const cur=await journal.current(),rec=await journal.lookupRun({run_id:runId});
  if(!(rec?.run_id===runId&&rec.approval_id===A10_REQUEST)&&!(cur?.run_id===runId&&cur.approval_id===A10_REQUEST&&cur.recovery_required))return {status:'DENIED'};
  const job=await api.findNativeA10Job();if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  const sha=await settingsDigest(job.settings);
  if(cur?.run_id===runId&&cur.approval_sha256!==await approvalDigest(job.job_id,sha))return {status:'HOLD_JOB_DIGEST'};
  const j=await api.getRun(runId),t=j.tasks?.[0];
  if(j.run_id!==runId||j.job_id!==job.job_id||j.run_type!=='JOB_RUN'||j.tasks?.length!==1||t?.task_key!=='vincent'||
     t.notebook_task?.source!=='GIT'||t.notebook_task?.notebook_path!==A10_PATH||
     (j.run_as_user_name!=null&&j.run_as_user_name!==A10_RUNNER)||(j.git_source?.git_url!=null&&j.git_source.git_url!==A10_REPO)||
     (j.git_source?.git_commit!=null&&j.git_source.git_commit!==A10_COMMIT)||
     (j.git_source?.git_snapshot?.used_commit!=null&&j.git_source.git_snapshot.used_commit!==A10_COMMIT)||
     (t.compute?.hardware_accelerator!=null&&t.compute.hardware_accelerator!=='GPU_1xA10'))return {status:'HOLD_RUN_IDENTITY'};
  const out={status:'REGISTERED_A10_RUN',run_id:runId,job_id:job.job_id,state:j.state?.life_cycle_state,result:j.state?.result_state??null,
   setup_duration_ms:j.setup_duration??null,execution_duration_ms:j.execution_duration??null,run_duration_ms:j.run_duration??null,
   task_state:t.state?.life_cycle_state??null,task_result:t.state?.result_state??null,provider_message:String(t.state?.state_message??j.state?.state_message??'').slice(0,400)};
  if(terminal.has(out.state)&&cur?.run_id===runId){
   const a=await api.listActiveRuns(),now=clock();
   if(!a.length)out.journal_status=(await journal.observeTerminal({approval_id:A10_REQUEST,run_id:runId,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[{run_id:runId,state:out.state}]}})).status;
  }
  if(out.result==='SUCCESS'&&id(t.run_id)){const o=await api.getOutput(t.run_id);if(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<32768){try{out.report=JSON.parse(o.notebook_output.result);}catch{out.report_status='INVALID_JSON';}}}
  return out;
 }
 return Object.freeze({register,submit,status});
}

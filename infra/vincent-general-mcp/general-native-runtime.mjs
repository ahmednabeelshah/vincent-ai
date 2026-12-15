// Production composition for the reviewed native GPU preflight.
// Free Edition enrollment is a protected, workspace-specific owner decision,
// supported by the provider's visible edition label. It is not a fabricated
// credit balance, quota measurement, or claim of currently available GPU capacity.
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {verifyPreflight} from './general-preflight-registration.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {submitPreflight} from './general-preflight-submit.mjs';
import {reviewFileRequest} from './file-review-tool.mjs';
import {digestHex} from './file-admission.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
const ID=721781345840708, HOST='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
const COMMIT='168fc27e8adf4ac7f3e3f72c9a499ea1bb1a88b9', PATH='notebooks/36_vincent_native_gpu_preflight';
const RUNNER='25bdd244-46f5-4d44-a661-d040d7624235', EXECUTOR='15e99066-240e-4337-9ba3-c3bfdc164ed7';
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
const FIRST='72178134584070800000000000000001';
const validId=x=>Number.isSafeInteger(x)&&x>0;
const nowSeconds=()=>Math.floor(Date.now()/1000);
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
export function freeEditionEnrollment(env){
 try{
  const p=JSON.parse(env.VINCENT_GENERAL_FREE_EDITION_POLICY??'null');
  const keys=['schema','host','workspace_id','account_id','edition','paid_compute','native_quota','authorization','edition_evidence_sha256','ownership_evidence_sha256'];
  if(!p||Object.keys(p).sort().join(',')!==keys.sort().join(',')||
     p.schema!=='vincent-free-edition-enrollment-v1'||p.host!==HOST||
     p.workspace_id!=='7474647262437809'||p.account_id!=='2183cafe-3540-4737-ac93-de3eb0d59d2b'||
     p.edition!=='FREE_EDITION'||p.paid_compute!==false||p.native_quota!==true||
     p.authorization!=='owner-standing'||p.edition_evidence_sha256!=='a739d20c8a958cca9b83763e0e11a81fb6b845075ebc635562c0d6192a7f5fcf'||
     p.ownership_evidence_sha256!=='7bb0d2a9200b6509e9722883c0542e95d1bc454d3d627b99eb139f835ab1173e'||
     env.VINCENT_GENERAL_EXEC_CLIENT_ID!==EXECUTOR)return null;
  return p;
 }catch{return null;}
}
export const statusDefinition={name:'vincent_general_preflight_status',description:'Read and reconcile the registered native preflight run through the shared journal; no new compute.',inputSchema:{type:'object',properties:{run_id:{type:'integer',minimum:1,maximum:Number.MAX_SAFE_INTEGER}},required:['run_id'],additionalProperties:false},annotations:{readOnlyHint:false,idempotentHint:true}};
export function createNativeRuntime(env,{journal,api=makeGeneralDatabricksTransport(env),clock=nowSeconds,review=reviewFileRequest,verify=verifyPreflight,inspect=inspectReadiness}={}){
 const pin=()=>JSON.parse(env.VINCENT_GENERAL_SAVED_JOB_REGISTRY??'null');
 const enrollment=()=>freeEditionEnrollment(env);
 async function readiness(){
  if(!enrollment())return {status:'HOLD_FREE_EDITION_ENROLLMENT'};
  const registration=await verify(env,api);
  if(registration.status!=='REGISTRATION_VERIFIED'||registration.job_id!==ID||
     registration.capacity?.bounded_write_read_verified!==true)return {status:'HOLD_REGISTRATION'};
  const e=await inspect(env,api);
  if(e.status!=='SCOPED_EVIDENCE_VERIFIED'||e.general_executor_oauth_verified!==true||
     e.runner_verified!==true||e.both_registries_idle!==true||e.visible_active_count!==0)
   return {status:'HOLD_MANAGED_INVENTORY'};
  const j=await api.getSavedJob(ID),s=j.settings,t=s?.tasks?.[0],p=pin();
  if(j.job_id!==ID||j.run_as_user_name!==RUNNER||s?.git_source?.git_commit!==COMMIT||
     s.git_source?.git_url!==REPO||s.tasks?.length!==1||t?.notebook_task?.source!=='GIT'||
     t.notebook_task.notebook_path!==PATH||t.compute?.hardware_accelerator!=='GPU_1xRTX6000'||
     t.disable_auto_optimization!==true||t.timeout_seconds!==600||t.max_retries!==0||t.retry_on_timeout===true||
     s.timeout_seconds!==600||s.queue?.enabled!==false||s.max_concurrent_runs!==1||s.schedule||s.trigger||s.continuous||
     await settingsDigest(s)!==p.canonical_digest)return {status:'HOLD_SETTINGS'};
  // Git commits are immutable. Reuse the exact prior verified review receipt
  // from the administrator control plane; never accept a caller's review claim.
  let bundleDigest;
  if(env.VINCENT_GENERAL_NATIVE_REVIEW_RECEIPT){
   const a=JSON.parse(env.VINCENT_GENERAL_NATIVE_REVIEW_RECEIPT);
   if(a.schema!=='vincent-immutable-source-review-v1'||a.commit!==COMMIT||
      a.path!==PATH+'.py'||a.repository!=='ahmednabeelshah/vincent-ai'||
      a.settings_digest!==p.canonical_digest||a.review_workflow!=='vincent-native-runtime-check-20261213-v41'||
      a.bundle_digest!=='160cba6bd56890819a20109853a587df5471006766b19e66c4825ceecbc9f1f4')
    return {status:'HOLD_REVIEW_RECEIPT'};
   bundleDigest=a.bundle_digest;
  }else{
   const source=await review(env,{commit:COMMIT,path:PATH+'.py',dependencies:[]});
   if(source?.files?.length!==1||source.files[0].repository!=='ahmednabeelshah/vincent-ai'||
      source.files[0].commit!==COMMIT||source.files[0].path!==PATH+'.py'||
      await digestHex('SHA-256',JSON.stringify(source.files))!==source.digest)
    return {status:'HOLD_SOURCE'};
   bundleDigest=source.digest;
  }
  return {status:'READY_FOR_PROVIDER_ADMISSION',bundle_digest:bundleDigest,settings_digest:p.canonical_digest,
   billing_basis:'owner-enrolled provider Free Edition label; native quota enforcement',
   inventory_scope:'Vincent managed launch paths and runner-visible active inventory',
   remote_quota_verified:false,gpu_availability_verified:false,paid_compute:false};
 }
 async function launch(requestId){
  if(!/^[a-f0-9]{32}$/.test(requestId??'')||env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||!enrollment())return {status:'DENIED'};
  if(!journal)throw Error('Missing coordinated journal');
  const current=await journal.current();
  if(current?.status!=='IDLE')return {status:'HOLD_MANAGED_JOURNAL',state:current?.status,run_id:current?.run_id??null};
  const r=await readiness();if(r.status!=='READY_FOR_PROVIDER_ADMISSION')return r;
  const history=await api.listSavedJobRuns(ID);
  if(history.length)return {status:'EXISTING_PREFLIGHT_RUN',run_id:history[0].run_id,state:history[0].state};
  const active=await api.listActiveRuns(),now=clock();
  if(active.length)return {status:'HOLD_ACTIVE_RUN'};
  // All Vincent MCP submissions use the same shared legacy active key. Do not
  // assert account-wide inventory visibility: external jobs are provider-limited.
  const inventory={account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:active};
  const approval_sha256=await digestHex('SHA-256',JSON.stringify(['vincent-native-preflight-v1',ID,requestId,r.bundle_digest,r.settings_digest]));
  const claim={approval_id:requestId,approval_sha256,expires:now+720,verified:true};
  const lease=await journal.reserve({approval:claim,inventory,now});
  if(lease?.status!=='RESERVED')return {status:lease?.status??'HOLD_LEASE'};
  const sent=await journal.markSubmissionUncertain({approval_id:requestId,now:clock()});
  if(sent?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
  try{
   const run=await api.runNow({job_id:ID,idempotency_token:approval_sha256});
   if(!validId(run?.run_id))return {status:'RECONCILE_SUBMISSION'};
   const observed=await journal.registerObservedRun({approval_id:requestId,approval_sha256,run_id:run.run_id});
   return {status:observed?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',run_id:run.run_id,job_id:ID};
  }catch(e){return {status:'RECONCILE_SUBMISSION',provider_http_status:Number.isInteger(e?.httpStatus)?e.httpStatus:null};}
 }
 async function status(runId){
  if(!validId(runId))return {status:'DENIED'};
  const lease=await journal.current(),record=await journal.lookupRun({run_id:runId});
  if(record?.run_id!==runId&&!(lease?.run_id===runId&&lease?.recovery_required===true))return {status:'DENIED'};
  const j=await api.getRun(runId);
  // The provider omits run-as, git_source, and compute on some JOB_RUN
  // responses. The exact saved-job ID and coordinated-journal receipt are
  // authoritative for the launch identity. Re-read the immutable job settings;
  // reject explicit contradictions, and never claim absent runtime metadata
  // was observed. A terminal job can be reconciled only with exact task identity.
  const saved=await api.getSavedJob(ID),p=pin(),ss=saved.settings,task=j.tasks?.[0];
  const snap=j.git_source?.git_snapshot?.used_commit,git=j.git_source?.git_commit;
  const configurationPinned=saved.job_id===ID&&saved.run_as_user_name===RUNNER&&
    ss?.git_source?.git_url===REPO&&ss?.git_source?.git_commit===COMMIT&&
    await settingsDigest(ss)===p.canonical_digest;
  const taskPinned=j.tasks?.length===1&&task?.task_key==='vincent'&&
    task.notebook_task?.source==='GIT'&&task.notebook_task?.notebook_path===PATH;
  const mismatch=j.run_id!==runId||j.job_id!==ID||j.run_type!=='JOB_RUN'||
    (j.run_as_user_name!=null&&j.run_as_user_name!==RUNNER)||
    (j.git_source?.git_url!=null&&j.git_source.git_url!==REPO)||
    (git!=null&&git!==COMMIT)||(snap!=null&&snap!==COMMIT)||
    (task?.compute?.hardware_accelerator!=null&&task.compute.hardware_accelerator!=='GPU_1xRTX6000');
  if(mismatch||!configurationPinned||!taskPinned)return {status:'HOLD_RUN_IDENTITY',run_id:runId,
    job_id_matches:j.job_id===ID,configuration_pinned:configurationPinned,task_pinned:taskPinned,
    contradictory_metadata:mismatch,state:j.state?.life_cycle_state??null,result:j.state?.result_state??null};
  const out={status:'REGISTERED_RUN',run_id:runId,job_id:ID,state:j.state?.life_cycle_state,result:j.state?.result_state??null,
   saved_job_settings_verified:true,journal_identity_verified:true,
   runtime_git_metadata_present:!!j.git_source,runtime_run_as_metadata_present:j.run_as_user_name!=null,
   runtime_accelerator_metadata_present:task.compute?.hardware_accelerator!=null};
  if(terminal.has(out.state)&&lease?.run_id===runId){
   const active=await api.listActiveRuns(),now=clock();
   if(!active.length){const released=await journal.observeTerminal({approval_id:lease.approval_id,run_id:runId,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[{run_id:runId,state:out.state}]}});out.journal_status=released.status;}
  }
  if(out.result==='SUCCESS'&&j.tasks?.length===1&&validId(j.tasks[0].run_id)){
   const o=await api.getOutput(j.tasks[0].run_id);
   if(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<=32768){
    try{const p=JSON.parse(o.notebook_output.result);out.report=p;}catch{out.report_status='INVALID_JSON';}
   }
  }
  return out;
 }
 return Object.freeze({readiness,launch,status,
  async submit(args,authorization,verifyExecuteScope){
   return submitPreflight({env,args,authorization,verifyExecuteScope,verifyRegistration:()=>verify(env,api),
    billingProvider:async()=>({zeroCostVerified:!!enrollment()}),launch:requestId=>launch(requestId)});
  },
  // Only the authenticated Cloudflare Workflow entrypoint may invoke this
  // first acceptance operation. A protected exact request id prevents replay.
  async firstAcceptance(){
   if(env.VINCENT_GENERAL_FIRST_PREFLIGHT_REQUEST!==FIRST)return {status:'DENIED'};
   return launch(FIRST);
  }});
}

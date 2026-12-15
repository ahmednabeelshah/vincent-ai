// Reusable, fail-closed reviewed GPU controller. No caller-selected code,
// workspace, job ID, accelerator, notebook path, or runtime overrides.
import {A10_RUNNER,A10_REPO} from './general-native-a10-contract.mjs';
import {admitReviewedWorkload,reviewedSettings,exactReviewedSettings,workloadIdentity,timeoutRetry,TIMEOUT_RETRY_RUN} from './reviewed-gpu-workload-contract.mjs';
const id=x=>Number.isSafeInteger(x)&&x>0;
const exact=(o,k)=>o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join('|')===k.slice().sort().join('|');
const hex=(v,n)=>typeof v==='string'&&v.length===n&&/^[0-9a-f]+$/.test(v);
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const selector=x=>exact(x,['workload_id'])&&typeof x.workload_id==='string'&&/^[a-z0-9][a-z0-9-]{2,63}$/.test(x.workload_id);
export const reviewedDefinitions=[
 {name:'vincent_general_reviewed_gpu_workloads',description:'List protected reviewed GPU workload identities and execution gate. No compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
 {name:'vincent_general_reviewed_gpu_submit',description:'Submit a source-verified, administrator-authorized workload from the protected registry through the existing free-only coordinated executor. No caller job, folder or settings overrides.',inputSchema:{type:'object',properties:{workload_id:{type:'string',pattern:'^[a-z0-9][a-z0-9-]{2,63}$'}},required:['workload_id'],additionalProperties:false},annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}},
 {name:'vincent_general_reviewed_gpu_status',description:'Read and reconcile a registered reviewed GPU run, without submitting or canceling compute.',inputSchema:{type:'object',properties:{workload_id:{type:'string',pattern:'^[a-z0-9][a-z0-9-]{2,63}$'},run_id:{type:'integer',minimum:1,maximum:Number.MAX_SAFE_INTEGER}},required:['workload_id','run_id'],additionalProperties:false},annotations:{readOnlyHint:false,idempotentHint:true,openWorldHint:true}}
];
export function loadReviewedRegistry(env){
 const raw=env.VINCENT_GENERAL_REVIEWED_GPU_REGISTRY??'[]';
 if(typeof raw!=='string'||raw.length>32768)throw Error('registry unavailable');
 const r=JSON.parse(raw);
 if(!Array.isArray(r)||r.length>32)throw Error('registry unavailable');
 const keys=r.map(p=>p?.workload_id),identities=r.map(p=>[p?.commit,p?.notebook_path,p?.accelerator].join(':'));
 if(new Set(keys).size!==keys.length||new Set(identities).size!==identities.length)throw Error('duplicate workload');
 return r;
}
export function admissionEvidence(env,p,now){
 // Independently reviewed provider admission evidence is time-bounded and
 // tied to the exact workload, not inferred from an owner grant or a new job.
 const raw=env.VINCENT_GENERAL_REVIEWED_GPU_ADMISSION;
 if(typeof raw!=='string'||raw.length>32768)return null;
 let records;
 try{records=JSON.parse(raw);}catch{return null;}
 if(!Array.isArray(records)||records.length>32)return null;
 const match=records.filter(x=>x?.workload_id===p.workload_id);
 if(match.length!==1)return null;
 const e=match[0];
 if(!exact(e,['workload_id','commit','review_digest','accelerator','observed_at','expires','evidence_sha256','provider_admission_permitted','storage_verified','credit_coverage_verified','duplicate_or_unreconciled'])||
 e.commit!==p.commit||e.review_digest!==p.review_digest||e.accelerator!==p.accelerator||
 !hex(e.evidence_sha256,64)||!Number.isSafeInteger(e.observed_at)||!Number.isSafeInteger(e.expires)||
 e.observed_at>now||now-e.observed_at>3600||e.expires<=now+p.timeout_seconds||e.expires-e.observed_at>7200||
 e.provider_admission_permitted!==true||e.duplicate_or_unreconciled!==false||
 typeof e.storage_verified!=='boolean'||typeof e.credit_coverage_verified!=='boolean')return null;
 return e;
}
// Staged native admission mode: permission to request a bounded allocation
// is not proof of quota availability or provider acceptance. Existing negative,
// expired or ambiguous records never become permission via this route.
// A separately reviewed administrator policy must explicitly opt in a precise
// already-approved immutable workload. This is not a caller override.
export function submissionAuthority(env,p,now,freeEnrollmentVerified){
 if(freeEnrollmentVerified!==true||p?.approved!==true||p?.paid_compute!==false)return null;
 try{
  const existing=admissionEvidence(env,p,now);
  if(existing)return {mode:'VERIFIED_ADMISSION_RECORD',provider_admission_permitted:true,storage_verified:existing.storage_verified,credit_coverage_verified:existing.credit_coverage_verified};
  if(p.accelerator!=='GPU_1xA10'||p.persistent_storage!==false||!id(p.timeout_seconds)||(p.timeout_seconds>900&&!timeoutRetry(p)))return null;
  const raw=env.VINCENT_GENERAL_REVIEWED_GPU_ADMISSION;
  if(typeof raw!=='string'||raw.length>32768)return null;
  const records=JSON.parse(raw);
  if(!Array.isArray(records)||records.length>32||records.some(r=>!r||typeof r.workload_id!=='string'||r.workload_id===p.workload_id))return null;
  const policyRaw=env.VINCENT_GENERAL_NATIVE_ADMISSION_POLICY;
  if(typeof policyRaw!=='string'||policyRaw.length>32768)return null;
  const policy=JSON.parse(policyRaw);
  if(!exact(policy,['schema','workloads'])||policy.schema!=='vincent-native-free-a10-submission-v1'||!Array.isArray(policy.workloads)||policy.workloads.length>32)return null;
  const matches=policy.workloads.filter(r=>r?.workload_id===p.workload_id);
  if(matches.length!==1)return null;
  const r=matches[0];
  if(!exact(r,['workload_id','commit','review_digest','source_sha256','timeout_seconds'])||r.commit!==p.commit||r.review_digest!==p.review_digest||r.source_sha256!==p.source_sha256||r.timeout_seconds!==p.timeout_seconds)return null;
  return {mode:'NATIVE_FREE_EDITION_REQUEST',provider_admission_permitted:false,storage_verified:false,credit_coverage_verified:false};
 }catch{return null;}
}
export function createReviewedRuntime(env,{api,journal,freeEnrollment,inspect,verifySource,digest,clock=()=>Math.floor(Date.now()/1000)}){
 const enabled=()=>env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&env.VINCENT_GENERAL_REVIEWED_GPU_ENABLED==='true';
 const registry=()=>loadReviewedRegistry(env);
 async function identity(p){
  const approval_id=(await digest(workloadIdentity(p))).slice(0,32);
  return approval_id;
 }
 function inventory(now,runs){return {account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs};}
 function list(){
  return {status:'CONFIGURED',execution_enabled:enabled(),workloads:registry().map(p=>({workload_id:p.workload_id,commit:p.commit,accelerator:p.accelerator,timeout_seconds:p.timeout_seconds,approved:p.approved===true,admission_record_current:!!admissionEvidence(env,p,clock()),registration_state:p.approved!==true?'PENDING_INDEPENDENT_REVIEW':admissionEvidence(env,p,clock())?'ADMISSION_RECORD_PRESENT':submissionAuthority(env,p,clock(),freeEnrollment(env)===true)?.mode==='NATIVE_FREE_EDITION_REQUEST'?'NATIVE_REQUEST_AUTHORIZED':'PENDING_PROVIDER_ADMISSION'})),provider_capacity_verified:false,paid_compute:false};
 }
 async function submit(request,executeScope){
  if(executeScope!==true||!enabled()||!selector(request)||freeEnrollment(env)!==true)return {status:'DENIED'};
  const records=registry(),p=records.find(r=>r.workload_id===request.workload_id);
  if(!p)return {status:'HOLD_WORKLOAD_NOT_REGISTERED'};
  if(p.approved!==true)return {status:'HOLD_INDEPENDENT_REVIEW'};
  const now=clock(),ev=submissionAuthority(env,p,now,freeEnrollment(env)===true);
  if(!ev)return {status:'HOLD_PROVIDER_ADMISSION'};
  const e=await inspect(env,api);
  const ready=e.status==='SCOPED_EVIDENCE_VERIFIED'&&e.runner_verified===true&&e.general_executor_oauth_verified===true&&e.visible_active_count===0;
  if(!ready)return {status:'HOLD_MANAGED_INVENTORY'};
  if(e.both_registries_idle!==true){
   // Explicit resubmission of the same registered immutable workload, under
   // the original shared lease and idempotency token. Never clear either lease.
   if(p.accelerator!=='GPU_1xA10'||p.persistent_storage!==false||p.timeout_seconds>900||
     typeof journal.inspectUncertain!=='function'||typeof journal.claimUncertainRecovery!=='function')return {status:'HOLD_MANAGED_INVENTORY'};
   const approval_id=await identity(p),settings_sha256=await digest(JSON.stringify(reviewedSettings(p)));
   const approval_sha256=await digest(JSON.stringify([approval_id,settings_sha256,p.review_digest]));
   if(await journal.inspectUncertain({approval_id,approval_sha256})!==true)return {status:'HOLD_RECONCILE'};
   if(await verifySource(env,p)!==true)return {status:'HOLD_SOURCE_REVIEW'};
   const proof=await api.inspectReviewedSubmission(p);
   if(proof?.status!=='MATCHING_JOB_OBSERVED'||!id(proof.job_id)||proof.settings_verified!==true||proof.runner_verified!==true||
     proof.history_complete!==true||!Array.isArray(proof.runs)||proof.runs.length||proof.visible_active_count!==0)return {status:'HOLD_RECOVERY_EVIDENCE',job_id:proof?.job_id??null,settings_difference_keys:proof?.settings_difference_keys??[],task_difference_keys:proof?.task_difference_keys??[],extra_task_keys:proof?.extra_task_keys??[]};
   const approved=admitReviewedWorkload(request,records,{execute_scope:true,free_enrollment_verified:true,same_uncertain_lease_verified:true,source_review_verified:true,provider_admission_permitted:ev.provider_admission_permitted,native_submission_authorized:ev.mode==='NATIVE_FREE_EDITION_REQUEST',duplicate_or_unreconciled:false,storage_verified:ev.storage_verified,credit_coverage_verified:ev.credit_coverage_verified});
   if(submissionAuthority(env,approved,clock(),freeEnrollment(env)===true)?.mode!==ev.mode)return {status:'HOLD_PROVIDER_ADMISSION'};
   const claim=await journal.claimUncertainRecovery({approval_id,approval_sha256,now:clock()});
   if(claim?.status!=='RECOVERY_CLAIMED')return {status:'HOLD_RECONCILE'};
   try{
    const run=await api.runReviewedJob({job_id:proof.job_id,idempotency_token:approval_sha256},approved);
    if(!id(run?.run_id))return {status:'RECONCILE_SUBMISSION',job_id:proof.job_id};
    const tracked=await journal.registerObservedRun({approval_id,approval_sha256,run_id:run.run_id});
    return {status:tracked?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',workload_id:p.workload_id,job_id:proof.job_id,run_id:run.run_id,recovered:true,created:false,settings_sha256,accelerator:p.accelerator,submission_policy:ev.mode,provider_capacity_verified:false,paid_compute:false};
   }catch(e){return {status:'RECONCILE_SUBMISSION',job_id:proof.job_id,provider_http_status:Number.isInteger(e?.httpStatus)?e.httpStatus:null};}
  }
  const source=await verifySource(env,p);
  if(source!==true)return {status:'HOLD_SOURCE_REVIEW'};
  const approved=admitReviewedWorkload(request,records,{execute_scope:true,free_enrollment_verified:true,shared_registry_idle:true,source_review_verified:true,provider_admission_permitted:ev.provider_admission_permitted,native_submission_authorized:ev.mode==='NATIVE_FREE_EDITION_REQUEST',duplicate_or_unreconciled:false,storage_verified:ev.storage_verified,credit_coverage_verified:ev.credit_coverage_verified});
  const approval_id=await identity(approved);
  const cur=await journal.current();
  if(cur?.status!=='IDLE')return {status:'HOLD_JOURNAL',state:cur?.status,run_id:cur?.run_id??null};
  // Inspect existing metadata before the shared lease; serialize creation
  // and submission under that lease. Ambiguous creation is never retried.
  const retry=timeoutRetry(approved);
  if(retry&&typeof api.prepareTimeoutRetry!=='function')return {status:'HOLD_RETRY_TRANSPORT'};
  const existing=retry?await api.prepareTimeoutRetry(approved,false):await api.findReviewedJob(approved);
  if(retry&&!existing)return {status:'HOLD_RETRY_EVIDENCE'};
  if(existing&&!retry){
   if(!id(existing.job_id)||!exactReviewedSettings(existing.settings,approved))return {status:'HOLD_JOB_SETTINGS'};
   const h=await api.listReviewedRuns(existing.job_id,approved);
   if(h.length)return {status:'EXISTING_REVIEWED_RUN',job_id:existing.job_id,run_id:h[0].run_id,state:h[0].state};
  }
  const active=await api.listActiveRuns(),t=clock();
  if(active.length)return {status:'HOLD_ACTIVE_RUN'};
  if(submissionAuthority(env,approved,t,freeEnrollment(env)===true)?.mode!==ev.mode)return {status:'HOLD_PROVIDER_ADMISSION'};
  const settings_sha256=await digest(JSON.stringify(reviewedSettings(approved)));
  const approval_sha256=await digest(JSON.stringify([approval_id,settings_sha256,approved.review_digest]));
  const lease=await journal.reserve({approval:{approval_id,approval_sha256,expires:t+approved.timeout_seconds+120,verified:true},inventory:inventory(t,active),now:t});
  if(lease?.status!=='RESERVED')return {status:lease?.status??'HOLD_LEASE'};
  if((await journal.markSubmissionUncertain({approval_id,now:clock()}))?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
  let job,created;
  try{
   if(retry){job=await api.prepareTimeoutRetry(approved,true);created=false;}else ({job,created}=await api.ensureReviewedJob(approved));
   if(!id(job?.job_id)||!exactReviewedSettings(job.settings,approved))return {status:'RECONCILE_SUBMISSION'};
   const run=await api.runReviewedJob({job_id:job.job_id,idempotency_token:approval_sha256},approved);
   if(!id(run?.run_id))return {status:'RECONCILE_SUBMISSION',job_id:job.job_id};
   const tracked=await journal.registerObservedRun({approval_id,approval_sha256,run_id:run.run_id});
   return {status:tracked?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',workload_id:approved.workload_id,job_id:job.job_id,run_id:run.run_id,created,settings_sha256,accelerator:approved.accelerator,submission_policy:ev.mode,provider_capacity_verified:false,paid_compute:false};
  }catch(e){return {status:'RECONCILE_SUBMISSION',job_id:job?.job_id??null,provider_http_status:Number.isInteger(e?.httpStatus)?e.httpStatus:null};}
 }
 async function status(request,executeScope){
  if(executeScope!==true||!exact(request,['workload_id','run_id'])||!selector({workload_id:request.workload_id})||!id(request.run_id))return {status:'DENIED'};
  const p=registry().find(r=>r.workload_id===request.workload_id);
  if(!p)return {status:'DENIED'};
  const approval_id=await identity(timeoutRetry(p)&&request.run_id===TIMEOUT_RETRY_RUN?{...p,timeout_seconds:900}:p),rec=await journal.lookupRun({run_id:request.run_id}),cur=await journal.current();
  if(!(rec?.run_id===request.run_id&&rec.approval_id===approval_id)&&!(cur?.run_id===request.run_id&&cur.approval_id===approval_id&&cur.recovery_required))return {status:'DENIED'};
  const job=await api.findReviewedJob(p);
  if(!id(job?.job_id)||!exactReviewedSettings(job.settings,p))return {status:'HOLD_JOB_SETTINGS'};
  const settings_sha256=await digest(JSON.stringify(reviewedSettings(p)));
  const expectedApproval=await digest(JSON.stringify([approval_id,settings_sha256,p.review_digest]));
  if(cur?.run_id===request.run_id&&cur.approval_sha256!==expectedApproval)return {status:'HOLD_JOB_DIGEST'};
  const j=await api.getRun(request.run_id),t=j.tasks?.[0];
  if(j.run_id!==request.run_id||j.job_id!==job.job_id||j.run_type!=='JOB_RUN'||j.tasks?.length!==1||t?.task_key!=='vincent'||
     t.notebook_task?.source!=='GIT'||t.notebook_task?.notebook_path!==p.notebook_path||
     (j.run_as_user_name!=null&&j.run_as_user_name!==A10_RUNNER)||
     (j.git_source?.git_url!=null&&j.git_source.git_url!==A10_REPO)||
     (j.git_source?.git_commit!=null&&j.git_source.git_commit!==p.commit)||
     (j.git_source?.git_snapshot?.used_commit!=null&&j.git_source.git_snapshot.used_commit!==p.commit)||
     (t.compute?.hardware_accelerator!=null&&t.compute.hardware_accelerator!==p.accelerator))return {status:'HOLD_RUN_IDENTITY'};
  const out={status:'REGISTERED_REVIEWED_RUN',workload_id:p.workload_id,job_id:job.job_id,run_id:j.run_id,state:j.state?.life_cycle_state,result:j.state?.result_state??null,execution_duration_ms:j.execution_duration??null,quality_accepted:false};
  if(terminal.has(out.state)&&cur?.run_id===j.run_id){
   const active=await api.listActiveRuns(),now=clock();
   if(!active.length)out.journal_status=(await journal.observeTerminal({approval_id,run_id:j.run_id,now,inventory:inventory(now,[{run_id:j.run_id,state:out.state}])})).status;
  }
  return out;
 }
 return {list,submit,status};
}

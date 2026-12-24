import {nativeGateEnabled} from './native-gate-config.mjs';
import {cpuResearchPolicy,cpuProfileOK,cpuSettings,verifyCPUJob} from './cpu-research-runtime.mjs';
import {researchPolicy,verifyJob,priorEvidence,quotaFailureEvidence,ownerCancellationEvidence} from './research-runtime.mjs';
import {zeroTimeoutGrant,providerZeroTimeout} from './owner-zero-timeout.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
import {nativeProfile,v10Eval2RecoveryHistoryOK,v10Eval2RecoveryFailureOK,V10_EVAL2_RECOVERY_JOB,V10_EVAL2_RECOVERY_PRIOR,V10_ALLOCATION_TERMINAL_RECEIPTS,v10AllocationHistoryEvidenceOK} from './general-native-a10-contract.mjs';
import {reviewedSettings,exactReviewedSettings,timeoutRetry,TIMEOUT_RETRY_JOB,TIMEOUT_RETRY_RUN} from './reviewed-gpu-workload-contract.mjs';
import {loadReviewedRegistry,submissionAuthority} from './reviewed-gpu-workload-runtime.mjs';
// Secondary-only Databricks transport for the reviewed general job controller.
// No public HTTP dispatch. Never call submit except through the signed-manifest,
// evidence and shared-journal controller. No generic API proxy, mutation retries or redirects. Bounded read recovery only.
const HOST='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
const EXECUTOR='15e99066-240e-4337-9ba3-c3bfdc164ed7';
const RUNNER='25bdd244-46f5-4d44-a661-d040d7624235';
const REPO='https://github.com/ahmednabeelshah/vincent-ai';
const id=n=>Number.isSafeInteger(n)&&n>0;
const hex=(s,n)=>typeof s==='string'&&s.length===n&&/^[a-f0-9]+$/.test(s);
const token=s=>typeof s==='string'&&s.length>0&&s.length<=16384&&!/\s/.test(s);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const fail=()=>{throw Error('Databricks request blocked or ambiguous; reconcile before retry');};
const exact=(a,k)=>!!a&&typeof a==='object'&&!Array.isArray(a)&&Object.keys(a).sort().join(',')===k.slice().sort().join(',');
async function bounded(r,max){
 if(!r.ok){await r.body?.cancel();const e=Error('Databricks request blocked or ambiguous; reconcile before retry');e.httpStatus=r.status;throw e;}
 const reader=r.body?.getReader();if(!reader)fail();
 let size=0;const chunks=[];
 try{while(true){const x=await reader.read();if(x.done)break;size+=x.value.length;if(size>max)fail();chunks.push(x.value);}
 const bytes=new Uint8Array(size);let off=0;for(const c of chunks){bytes.set(c,off);off+=c.length;}
 return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
 }finally{await reader.cancel().catch(()=>{});}
}
// View only, for the completion watcher, on the CPU research jobs this gateway creates. Never run, manage or ownership.
export function watcherViewACL(env){
 const sp=env.VINCENT_WATCHER_SP_ID;
 if(typeof sp!=='string'||!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(sp)||sp===EXECUTOR||sp===RUNNER)return {};
 return {access_control_list:[{service_principal_name:sp,permission_level:'CAN_VIEW'}]};
}
export function validSubmitPayload(p){
 if(!exact(p,['run_name','idempotency_token','timeout_seconds','run_as','git_source','environments','tasks'])||
 !/^vincent-general-[a-f0-9]{32}$/.test(p.run_name)||!hex(p.idempotency_token,64)||
 !Number.isSafeInteger(p.timeout_seconds)||p.timeout_seconds<600||p.timeout_seconds>43200||
 !exact(p.run_as,['service_principal_name'])||p.run_as.service_principal_name!==RUNNER||
 !exact(p.git_source,['git_url','git_provider','git_commit'])||p.git_source.git_url!==REPO||p.git_source.git_provider!=='gitHub'||!hex(p.git_source.git_commit,40)||
 !Array.isArray(p.environments)||p.environments.length!==1||!exact(p.environments[0],['environment_key','spec'])||
 p.environments[0].environment_key!=='gpu'||!exact(p.environments[0].spec,['base_environment'])||p.environments[0].spec.base_environment!=='databricks_ai_v6'||
 !Array.isArray(p.tasks)||p.tasks.length!==1)return false;
 const t=p.tasks[0],n=t?.notebook_task;
 return exact(t,['task_key','timeout_seconds','max_retries','disable_auto_optimization','compute','environment_key','notebook_task'])&&
 ['validate','train','resume'].includes(t.task_key)&&t.timeout_seconds===p.timeout_seconds&&(t.task_key!=='validate'||p.timeout_seconds<=14400)&&
 t.max_retries===0&&t.disable_auto_optimization===true&&t.environment_key==='gpu'&&exact(t.compute,['hardware_accelerator'])&&
 ['GPU_1xA10','GPU_1xRTX6000'].includes(t.compute.hardware_accelerator)&&
 exact(n,['source','notebook_path','base_parameters'])&&n.source==='GIT'&&typeof n.notebook_path==='string'&&
 /^notebooks\/(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*\/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:ipynb|py)$/.test(n.notebook_path)&&
 n.base_parameters?.REPO_COMMIT===p.git_source.git_commit&&hex(n.base_parameters?.EXPECT_NOTEBOOK_SHA256,64)&&hex(n.base_parameters?.EXPECT_CONFIG_SHA256,64)&&
 typeof n.base_parameters?.VINCENT_CONFIG_PATH==='string'&&/^configs\/(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*\/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:yaml|yml|json)$/.test(n.base_parameters.VINCENT_CONFIG_PATH)&&
 n.base_parameters?.ALLOW_A10G_FALLBACK==='no'&&n.base_parameters?.RUN==='yes'&&n.base_parameters?.DRY_RUN==='no'&&
 n.base_parameters?.CONFIRM_GPU===(t.task_key==='validate'?'I-AUTHORIZE-GPU-VALIDATION':'I-AUTHORIZE-GPU-TRAINING')&&
 /^\d{1,12}$/.test(n.base_parameters?.AUTH_EXPIRES_UNIX||'');
}
export function makeGeneralDatabricksTransport(env,{fetcher=(...a)=>globalThis.fetch(...a),clock=()=>Math.floor(Date.now()/1000),freeEnrollment=()=>false,cpuPermit=null}={}){
 const cid=env.VINCENT_GENERAL_EXEC_CLIENT_ID,secret=env.VINCENT_GENERAL_EXEC_CLIENT_SECRET;
 if(cid!==EXECUTOR||!token(secret)||secret.length>2048)fail();
 let access,expiry=0;
 async function request(url,options){
  try{return await fetcher(url,options);}catch{const e=Error('Databricks transport unavailable');e.transportUnavailable=true;throw e;}
 }
 async function accessToken(){
  if(access&&clock()<expiry)return access;
  const r=await request(HOST+'/oidc/v1/token',{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),
    headers:{Authorization:'Basic '+btoa(cid+':'+secret),'Content-Type':'application/x-www-form-urlencoded'},
    body:'grant_type=client_credentials&scope=jobs'});
  const x=await bounded(r,65536);
  if(!token(x.access_token)||String(x.token_type).toLowerCase()!=='bearer'||!Number.isFinite(x.expires_in)||x.expires_in<=0||x.expires_in>86400||(x.scope!==undefined&&x.scope!=='jobs'))fail();
  access=x.access_token;expiry=clock()+Math.max(0,Math.floor(x.expires_in)-60);return access;
 }
 // Only these private call sites select endpoint. GET recovery never repeats a
 // job creation, submission, update, cancel or other mutation. A 401 from a
 // previously acquired token renews with the same jobs-scoped M2M grant once.
 async function providerCall(path,params,body,max){
  const read=body===undefined||body===null;
  const url=HOST+'/api/2.2/jobs/'+path+(params?'?'+new URLSearchParams(params):'');
  let refreshed=false;
  for(let attempt=0;attempt<(read?3:1);attempt++){
   let used=null;
   try{
    used=await accessToken();
    const headers={Authorization:'Bearer '+used,Accept:'application/json',...(!read?{'Content-Type':'application/json'}:{})};
    return await bounded(await request(url,{method:read?'GET':'POST',headers,...(!read?{body:JSON.stringify(body)}:{}),redirect:'error',signal:AbortSignal.timeout(15000)}),max);
   }catch(e){
    if(!read||attempt===2)throw e;
    if(e.httpStatus===401&&used&&!refreshed){
     refreshed=true;
     if(access===used){access=undefined;expiry=0;}
     continue;
    }
    // Never retry permission failures, quotas, malformed provider replies
    // or a failed credential grant. Only transient availability is recoverable.
    if(e.transportUnavailable===true||[408,425,500,502,503,504].includes(e.httpStatus)){
     await new Promise(resolve=>setTimeout(resolve,250*2**attempt));
     continue;
    }
    throw e;
   }
  }
  fail();
 }
 async function call(endpoint,params,body){
  return providerCall('runs/'+endpoint,params,body,6*1024*1024);
 }
 async function jobCall(endpoint,params,body){
  return providerCall(endpoint,params,body,1048576);
 }
 async function findA10(kind='a10'){
  const {name:A10_NAME}=nativeProfile(kind);
  const ids=[],tokens=new Set();let next;
  for(let page=0;page<20;page++){
   const q=await jobCall('list',{name:A10_NAME,limit:'25',...(next?{page_token:next}:{})});
   if(!Array.isArray(q.jobs)&&!(q.jobs===undefined&&!q.next_page_token&&q.has_more!==true))fail();
   for(const j of q.jobs||[])if(j.settings?.name===A10_NAME){if(!id(j.job_id))fail();ids.push(j.job_id);}
   next=q.next_page_token;if(!next){if(q.has_more===true)fail();if(ids.length>1)fail();return ids[0]??null;}
   if(typeof next!=='string'||tokens.has(next)||next.length>4096)fail();tokens.add(next);
  }fail();
 }
 async function readA10(jobId,kind='a10'){
  const {jobOK:a10JobOK}=nativeProfile(kind);
  if(!id(jobId))fail();
  const j=await jobCall('get',{job_id:String(jobId)});
  if(j.job_id!==jobId||!a10JobOK(j))fail();
  return j;
 }
 async function reviewedProfile(p,mutation=false){
  // No new generic provider proxy. Every profile must match trusted registry
  // exactly, even when called internally. Mutation requires current admission.
  const rows=loadReviewedRegistry(env).filter(r=>r.workload_id===p?.workload_id);
  if(rows.length!==1||JSON.stringify(rows[0])!==JSON.stringify(p))fail();
  if(mutation&&(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||env.VINCENT_GENERAL_REVIEWED_GPU_ENABLED!=='true'||!submissionAuthority(env,p,clock(),freeEnrollment(env)===true)))fail();
  return reviewedSettings(p);
 }
 async function readReviewed(jobId,p){
  if(!id(jobId))fail();
  await reviewedProfile(p);
  const j=await jobCall('get',{job_id:String(jobId)});
  if(j.job_id!==jobId||j.run_as_user_name!==RUNNER||!exactReviewedSettings(j.settings,p))fail();
  return j;
 }
 async function findReviewed(p){
  const s=await reviewedProfile(p),name=s.name,ids=[],tokens=new Set();let next;
  for(let page=0;page<20;page++){
   const r=await jobCall('list',{name,limit:'25',...(next?{page_token:next}:{})});
   if(!Array.isArray(r.jobs)&&!(r.jobs===undefined&&!r.next_page_token&&r.has_more!==true))fail();
   for(const j of r.jobs||[])if(j.settings?.name===name){if(!id(j.job_id))fail();ids.push(j.job_id);}
   next=r.next_page_token;
   if(!next){if(r.has_more===true||ids.length>1)fail();return ids[0]??null;}
   if(typeof next!=='string'||next.length>4096||tokens.has(next))fail();tokens.add(next);
  }fail();
 }
 return Object.freeze({
  // Reconcile exact registered job identity without requiring a successful settings readback.
  // This path is read-only; it never creates a job, clears a lease or submits compute.
  async inspectReviewedSubmission(p){
   await reviewedProfile(p);
   const job_id=await findReviewed(p);
   const active=await this.listActiveRuns();
   if(job_id===null)return {status:'NO_VISIBLE_MATCHING_JOB',job_id:null,visible_active_count:active.length,compute_submitted:false};
   const job=await jobCall('get',{job_id:String(job_id)});
   if(job.job_id!==job_id||job.settings?.name!==reviewedSettings(p).name)fail();
   const r=await call('list',{job_id:String(job_id),limit:'25'});
   if(!Array.isArray(r.runs)&&!(r.runs===undefined&&!r.next_page_token&&r.has_more!==true))fail();
   const runs=(r.runs||[]).map(x=>{if(!id(x.run_id)||x.job_id!==job_id||typeof x.state?.life_cycle_state!=='string')fail();return {run_id:x.run_id,state:x.state.life_cycle_state};});
   const expected=reviewedSettings(p),actual=job.settings;
   const differences=Object.keys(expected).filter(k=>JSON.stringify(expected[k])!==JSON.stringify(actual[k]));
   const extra=Object.keys(actual).filter(k=>!(k in expected));
   const task=actual.tasks?.[0]??{},expectedTask=expected.tasks[0];
   const task_difference_keys=Object.keys(expectedTask).filter(k=>JSON.stringify(expectedTask[k])!==JSON.stringify(task[k]));
   const extra_task_keys=Object.keys(task).filter(k=>!(k in expectedTask));
   return {status:'MATCHING_JOB_OBSERVED',job_id,settings_verified:exactReviewedSettings(actual,p),runner_verified:job.run_as_user_name===RUNNER,history_complete:!r.next_page_token&&r.has_more!==true,runs,visible_active_count:active.length,settings_difference_keys:differences,extra_settings_keys:extra,task_difference_keys,extra_task_keys,compute_submitted:false};
  },
  // Exact existing-job timeout update; no new job or generic provider update.
  async prepareTimeoutRetry(p,mutate=false){
   await reviewedProfile(p,mutate);
   if(!timeoutRetry(p)||await findReviewed(p)!==TIMEOUT_RETRY_JOB||(await this.listActiveRuns()).length)fail();
   const j=await jobCall('get',{job_id:String(TIMEOUT_RETRY_JOB)});
   if(j.job_id!==TIMEOUT_RETRY_JOB||j.run_as_user_name!==RUNNER||!(exactReviewedSettings(j.settings,p)||exactReviewedSettings(j.settings,{...p,timeout_seconds:900})))fail();
   const h=await call('list',{job_id:String(TIMEOUT_RETRY_JOB),limit:'25'});
   if(h.next_page_token||h.has_more===true||!Array.isArray(h.runs)||h.runs.length!==1||h.runs[0].run_id!==TIMEOUT_RETRY_RUN||h.runs[0].job_id!==TIMEOUT_RETRY_JOB)fail();
   const old=await this.getRun(TIMEOUT_RETRY_RUN),task=old.tasks?.[0];
   if(old.job_id!==TIMEOUT_RETRY_JOB||old.run_type!=='JOB_RUN'||!terminal.has(old.state?.life_cycle_state)||old.state?.result_state!=='TIMEDOUT'||old.execution_duration!==0||old.tasks?.length!==1||task?.task_key!=='vincent'||task.notebook_task?.source!=='GIT'||task.notebook_task?.notebook_path!==p.notebook_path||(old.git_source?.git_commit!=null&&old.git_source.git_commit!==p.commit)||(old.git_source?.git_snapshot?.used_commit!=null&&old.git_source.git_snapshot.used_commit!==p.commit))fail();
   if(/quota|resource.limit|billing|credit.exhaust/i.test([old.state?.state_message,task.state?.state_message].join(' ')))fail();
   if(!mutate)return j;
   if(!exactReviewedSettings(j.settings,p)){
    const desired=reviewedSettings(p);
    await jobCall('update',null,{job_id:TIMEOUT_RETRY_JOB,new_settings:{timeout_seconds:p.timeout_seconds,tasks:desired.tasks}});
   }
   return readReviewed(TIMEOUT_RETRY_JOB,p);
  },
  async findReviewedJob(p){const j=await findReviewed(p);return j===null?null:readReviewed(j,p);},
  async ensureReviewedJob(p){
   const s=await reviewedProfile(p,true),existing=await findReviewed(p);
   if(existing!==null)return {job:await readReviewed(existing,p),created:false};
   const r=await jobCall('create',null,s);if(!id(r.job_id))fail();
   return {job:await readReviewed(r.job_id,p),created:true};
  },
  async listReviewedRuns(jobId,p){
   await readReviewed(jobId,p);const r=await call('list',{job_id:String(jobId),limit:'1'});
   if(!Array.isArray(r.runs)&&!(r.runs===undefined&&!r.next_page_token&&r.has_more!==true))fail();
   return (r.runs||[]).map(x=>{if(!id(x.run_id)||x.job_id!==jobId)fail();return {run_id:x.run_id,state:x.state?.life_cycle_state};});
  },
  async runReviewedJob(payload,p){
   await reviewedProfile(p,true);
   if(!exact(payload,['job_id','idempotency_token'])||!id(payload.job_id)||!hex(payload.idempotency_token,64))fail();
   if((await this.listActiveRuns()).length)fail();
   if(timeoutRetry(p)){if(payload.job_id!==TIMEOUT_RETRY_JOB)fail();const j=await this.prepareTimeoutRetry(p,false);if(!exactReviewedSettings(j.settings,p))fail();}
   else if((await this.listReviewedRuns(payload.job_id,p)).length)fail();
   await reviewedProfile(p,true);
   const r=await jobCall('run-now',null,payload);if(!id(r.run_id))fail();return {run_id:r.run_id};
  },
  // Fixed historical V10 readback only. Report normalized settings and scope failures
  // without disclosing tokens, notebook contents or any other job inventory.
  async verifyV10AllocationHistory(kind){
   const prior=V10_ALLOCATION_TERMINAL_RECEIPTS[kind];if(!prior)return false;
   const job=await this.findNativeA10Job(kind);if(job?.job_id!==prior.job_id)return false;
   const h=await call('list',{job_id:String(prior.job_id),limit:'2'});
   if(h.has_more===true||h.next_page_token||!Array.isArray(h.runs)&&h.runs!==undefined)return false;
   const history=(h.runs??[]).map(x=>({run_id:x.run_id,state:x.state?.life_cycle_state}));
   if((h.runs??[]).some(x=>x.job_id!==prior.job_id))return false;
   const journal=env.VINCENT_GPU_JOURNAL?.getByName('vincent-secondary-gpu');
   if(!journal)return false;
   const record=await journal.lookupRun({run_id:prior.run_id});
   let run=null,readStatus=null;
   try{run=await this.getRun(prior.run_id);}catch(e){readStatus=e.httpStatus??'contract';}
   return v10AllocationHistoryEvidenceOK(kind,history,record,run,readStatus);
  },
  async inspectV10Recovery(){
   const rows=[];
   for(const [kind,jobId,runId] of [['v10eval1',1124694869619994,24405354338342],['v10eval2',100756112870191,440211184674865],['v10eval2recover',V10_EVAL2_RECOVERY_JOB,V10_EVAL2_RECOVERY_PRIOR]]){
    const p=nativeProfile(kind),out={kind,job_id:jobId,run_id:runId};rows.push(out);
    try{out.name_lookup=await findA10(kind);}catch(e){out.name_lookup_error=e.httpStatus??'contract';}
    try{
     const j=await jobCall('get',{job_id:String(jobId)}),s=j.settings??{},t=s.tasks?.[0]??{},n=t.notebook_task??{},g=s.git_source??{},e=s.environments?.[0]??{},expected=p.settings();
     out.job_identity=j.job_id===jobId;out.job_verified=p.jobOK(j);out.runner_verified=j.run_as_user_name===RUNNER;
     const canon=x=>JSON.stringify(x,(k,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.entries(v).sort(([a],[b])=>a.localeCompare(b))):v);
     out.settings_differences=Object.keys(expected).filter(k=>canon(expected[k])!==canon(s[k]));
     out.task_differences=Object.keys(expected.tasks[0]).filter(k=>canon(expected.tasks[0][k])!==canon(t[k]));
     out.safe_settings={name_matches:s.name===p.name,timeout_seconds:s.timeout_seconds,task_timeout:t.timeout_seconds,queue:s.queue?.enabled,max_concurrent_runs:s.max_concurrent_runs,max_retries:t.max_retries,auto_optimization_disabled:t.disable_auto_optimization,accelerator:t.compute?.hardware_accelerator,source:n.source,path_matches:n.notebook_path===p.path,stage:n.base_parameters?.stage,slot:n.base_parameters?.slot,git_commit_matches:g.git_commit===p.commit,git_provider:g.git_provider,git_repo_matches:g.git_url===p.repo,base_environment:e.spec?.base_environment,environment_key:t.environment_key,disabled:t.disabled??false};
    }catch(e){out.job_read_error=e.httpStatus??'contract';}
    try{
     const h=await call('list',{job_id:String(jobId),limit:'10'});out.history_complete=!h.next_page_token&&h.has_more!==true;
     out.history=(h.runs??[]).map(x=>({run_id:x.run_id,state:x.state?.life_cycle_state,result:x.state?.result_state,execution_duration:x.execution_duration??null}));
    }catch(e){out.history_error=e.httpStatus??'contract';}
    try{
     const r=await this.getRun(runId),t=r.tasks?.[0],msg=String(t?.state?.state_message??r.state?.state_message??'');
     out.run_identity=r.job_id===jobId;out.run_state=r.state?.life_cycle_state;out.run_result=r.state?.result_state;out.execution_duration=r.execution_duration;out.setup_duration=r.setup_duration;
     out.quota_refusal=/gpu-quota-denied/.test(msg);out.task_source=t?.notebook_task?.source;out.task_path_matches=t?.notebook_task?.notebook_path===p.path;
     if(kind==='v10eval2recover')out.recovery_failure_verified=v10Eval2RecoveryFailureOK(r);
    }catch(e){out.run_read_error=e.httpStatus??'contract';}
   }
   return rows;
  },
  async findNativeA10Job(kind='a10'){const j=await findA10(kind);return j===null?null:readA10(j,kind);},
  async ensureNativeA10Job(kind='a10'){
   const profile=nativeProfile(kind);
   if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||!nativeGateEnabled(env,profile.gate))fail();
   if(kind==='v10eval2recover')fail();
   const existing=await findA10(kind);
   if(existing!==null)return {job:await readA10(existing,kind),created:false};
   const r=await jobCall('create',null,profile.settings());if(!id(r.job_id))fail();
   return {job:await readA10(r.job_id,kind),created:true};
  },
  async listNativeA10Runs(jobId,kind='a10'){
   await readA10(jobId,kind);
   const r=await call('list',{job_id:String(jobId),limit:kind==='v10eval2recover'?'2':'1'});
   if(!Array.isArray(r.runs)&&!(r.runs===undefined&&!r.next_page_token&&r.has_more!==true))fail();
   if(kind==='v10eval2recover'&&(r.has_more===true||r.next_page_token))fail();
   return (r.runs||[]).map(x=>{if(!id(x.run_id)||x.job_id!==jobId)fail();return {run_id:x.run_id,state:x.state?.life_cycle_state};});
  },
  async runNativeA10(payload,expectedDigest,kind='a10'){
   const profile=nativeProfile(kind);
   if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||!nativeGateEnabled(env,profile.gate)||
      !exact(payload,['job_id','idempotency_token'])||!id(payload.job_id)||!hex(payload.idempotency_token,64)||!hex(expectedDigest,64))fail();
   if((await this.listActiveRuns()).length)fail();
   const j=await readA10(payload.job_id,kind);
   if(await settingsDigest(j.settings)!==expectedDigest)fail();
   const history=await call('list',{job_id:String(payload.job_id),limit:kind==='v10eval2recover'?'2':'1'});
   if(!Array.isArray(history.runs)&&!(history.runs===undefined&&!history.next_page_token&&history.has_more!==true))fail();
   if(kind==='v10eval2recover'){
    if(payload.job_id!==V10_EVAL2_RECOVERY_JOB||history.has_more===true||history.next_page_token||!await this.verifyV10AllocationHistory(kind))fail();
   }else if((history.runs||[]).length)fail();
   const response=await jobCall('run-now',null,payload);
   if(!id(response.run_id))fail();
   return {run_id:response.run_id};
  },
  async findCPUResearch(name){
   if(!/^Vincent-CPU-[a-f0-9]{16}-[a-f0-9]{16}$/.test(name))fail();
   const q=await jobCall('list',{name,limit:'25'});
   if(q.has_more||q.next_page_token||q.jobs!==undefined&&!Array.isArray(q.jobs))fail();
   if(!q.jobs?.length)return null;
   if(q.jobs.length!==1||!id(q.jobs[0].job_id)||q.jobs[0].settings?.name!==name)fail();
   const j=await jobCall('get',{job_id:String(q.jobs[0].job_id)});
   if(j.job_id!==q.jobs[0].job_id)fail();
   return j;
  },
  async createCPUResearch(profile){
   if(!cpuResearchPolicy(env)||!cpuProfileOK(profile))fail();
   const s=cpuSettings(profile);
   if(await this.findCPUResearch(s.name))fail();
   const activeCPU=await this.listActiveRuns();
   if(profile.lineage?typeof cpuPermit!=='function'||await cpuPermit(profile,'CREATE',activeCPU)!==true:activeCPU.length!==0)fail();
   const acl=watcherViewACL(env);
   let j;
   try{j=await jobCall('create',null,{...s,...acl});}
   catch(e){
    // A refused grant must not block research: a failed create leaves the submission lease held. 400, 403 and 404
    // mean no job was made, so create once without the grant. Anything else stays ambiguous and is not retried.
    if(!acl.access_control_list||![400,403,404].includes(e.httpStatus)||await this.findCPUResearch(s.name))throw e;
    j=await jobCall('create',null,s);
   }
   if(!id(j.job_id))fail();return j.job_id;
  },
  async startCPUResearch(jobId,profile,key){
   if(!cpuResearchPolicy(env)||!cpuProfileOK(profile)||!id(jobId)||!hex(key,64))fail();
   const j=await jobCall('get',{job_id:String(jobId)});
   if(j.job_id!==jobId||!verifyCPUJob(j,profile)||!await this.researchUnused(jobId))fail();
   const activeCPU=await this.listActiveRuns();
   if(profile.lineage?typeof cpuPermit!=='function'||await cpuPermit(profile,'START',activeCPU)!==true:activeCPU.length!==0)fail();
   const r=await jobCall('run-now',null,{job_id:jobId,idempotency_token:key});
   if(!id(r.run_id))fail();return r.run_id;
  },
  async researchPrior(runId,retry=false){
   if(!id(runId))fail();
   const r=await this.getRun(runId);
   if(!id(r.job_id)||!terminal.has(r.state?.life_cycle_state)||!['CANCELED','TIMEDOUT','FAILED'].includes(r.state.result_state))
    return {ok:false,reason:'PRIOR_IDENTITY'};
   const q=await call('list',{job_id:String(r.job_id),limit:'25'});
   const job=await jobCall('get',{job_id:String(r.job_id)});
   const proof=retry?(r.state.result_state==='CANCELED'?ownerCancellationEvidence(r,q,job):quotaFailureEvidence(r,q,job)):priorEvidence(r,q.runs,job);
   return {...proof,job_name:job.settings?.name};
  },
  async researchStatus(runId){
   if(!id(runId))fail();
   const r=await this.getRun(runId);
   if(!id(r.job_id)||r.tasks?.length!==1)fail();
   const j=await jobCall('get',{job_id:String(r.job_id)});
   const s=j.settings,t=s?.tasks?.[0],rt=r.tasks[0];
   if(j.job_id!==r.job_id||j.run_as_user_name!==RUNNER||s?.tasks?.length!==1||t?.task_key!=='vincent'||
      rt.task_key!==t.task_key||rt.notebook_task?.notebook_path!==t.notebook_task?.notebook_path||
      s.git_source?.git_url!==REPO||!hex(s.git_source?.git_commit,40)||t.notebook_task?.source!=='GIT')fail();
   const msg=[r.state?.state_message,rt.state?.state_message].join(' ');
   return {job_id:r.job_id,commit:s.git_source.git_commit,job_timeout_seconds:Object.hasOwn(s,'timeout_seconds')?s.timeout_seconds:0,
    task_timeout_seconds:Object.hasOwn(t,'timeout_seconds')?t.timeout_seconds:0,
    a10:t.compute?.hardware_accelerator==='GPU_1xA10',cpu_only:!t.compute?.hardware_accelerator&&!t.existing_cluster_id&&!t.new_cluster&&!t.job_cluster_key&&!rt.compute?.hardware_accelerator&&/^Vincent-CPU-[a-f0-9]{16}-[a-f0-9]{16}$/.test(s.name)&&t.environment_key==='default'&&s.environments?.length===1&&s.environments[0].spec?.environment_version==='6',task_execution_ms:rt.execution_duration??null,
    quota_signal:/quota|resource.limit|billing|credit.exhaust/i.test(msg),
    provider_quota_denied:/gpu-quota-denied|quota exceeded/i.test(msg)};
  },
  async findResearch(name){
   if(!/^Vincent-Reviewed-[a-f0-9]{16}-[a-f0-9]{16}-GPU_1xA10(?:-R[1-9][0-9]{0,15})?$/.test(name))fail();
   const q=await jobCall('list',{name,limit:'25'});
   if(q.has_more||q.next_page_token||q.jobs!==undefined&&!Array.isArray(q.jobs))fail();
   if(!q.jobs?.length)return null;
   if(q.jobs.length!==1||!id(q.jobs[0].job_id)||q.jobs[0].settings?.name!==name)fail();
   const j=await jobCall('get',{job_id:String(q.jobs[0].job_id)});
   if(j.job_id!==q.jobs[0].job_id)fail();
   return j;
  },
  async researchUnused(jobId){
   if(!id(jobId))fail();
   const h=await call('list',{job_id:String(jobId),limit:'1'});
   return !h.next_page_token&&!h.has_more&&(h.runs===undefined||Array.isArray(h.runs)&&!h.runs.length);
  },
  async createResearch(profile){
   if(!researchPolicy(env)||profile.timeout_seconds!==0||profile.accelerator!=='GPU_1xA10'||!hex(profile.commit,40)||
      !hex(profile.source_sha256,64)||!hex(profile.review_digest,64))fail();
   const s=reviewedSettings(profile);
   if(await this.findResearch(s.name)||(await this.listActiveRuns()).length)fail();
   const j=await jobCall('create',null,s);
   if(!id(j.job_id))fail();
   return j.job_id;
  },
  async startResearch(jobId,profile,key,priorId=null){
   if(!researchPolicy(env)||!id(jobId)||profile.timeout_seconds!==0||profile.accelerator!=='GPU_1xA10'||!hex(key,64))fail();
   const j=await jobCall('get',{job_id:String(jobId)});
   if(j.job_id!==jobId||!verifyJob(j,profile))fail();
   if(priorId!==null){
    if(!id(priorId))fail();
    const prior=await this.researchPrior(priorId,true);
    if(prior.ok!==true||prior.run_id!==priorId)fail();
    if(profile.replacement_run_id!==undefined){
      if(profile.replacement_run_id!==priorId||prior.job_id===jobId||!await this.researchUnused(jobId))fail();
    }else if(prior.job_id!==jobId)fail();
   }else if(!await this.researchUnused(jobId))fail();
   if((await this.listActiveRuns()).length)fail();
   const result=await jobCall('run-now',null,{job_id:jobId,idempotency_token:key});
   if(!id(result.run_id))fail();
   return result.run_id;
  },
  async getSavedJob(jobId){
   if(jobId!==721781345840708)fail();
   return providerCall('get',{job_id:String(jobId)},null,262144);
  },
  async getRun(run_id){if(!id(run_id))fail();const r=await call('get',{run_id:String(run_id)});if(r.run_id!==run_id)fail();return r;},
  async getOutput(run_id){if(!id(run_id))fail();return call('get-output',{run_id:String(run_id)});},
  async listActiveRuns(){
   const runs=[],seen=new Set(),tokens=new Set();let next;
   for(let page=0;page<20;page++){
    const r=await call('list',{active_only:'true',limit:'25',...(next?{page_token:next}:{})});
    if(!Array.isArray(r.runs)&&!(r.runs===undefined&&r.has_more!==true&&!r.next_page_token))fail();
    for(const x of r.runs||[]){if(!id(x.run_id)||seen.has(x.run_id)||!active.has(x.state?.life_cycle_state)||runs.length>=1024)fail();seen.add(x.run_id);runs.push({run_id:x.run_id,state:x.state.life_cycle_state});}
    next=r.next_page_token;if(next===undefined||next===null||next===''){if(r.has_more===true)fail();return runs;}
    if(typeof next!=='string'||next.length>4096||tokens.has(next))fail();tokens.add(next);
   }
   fail();
  },
  async listSavedJobRuns(jobId){
   if(jobId!==721781345840708)fail();
   const r=await call('list',{job_id:String(jobId),limit:'1'});
   if(!Array.isArray(r.runs)&&!(r.runs===undefined&&!r.next_page_token&&r.has_more!==true))fail();
   return (r.runs||[]).map(x=>{if(!id(x.run_id)||x.job_id!==jobId)fail();return {run_id:x.run_id,state:x.state?.life_cycle_state};});
  },
  async runNow(payload){
   if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||
      !exact(payload,['job_id','idempotency_token'])||
      !id(payload.job_id)||!hex(payload.idempotency_token,64))fail();
   const registration=JSON.parse(env.VINCENT_GENERAL_SAVED_JOB_REGISTRY??'null');
   if(registration?.job_id!==payload.job_id||!hex(registration.canonical_digest,64))fail();
   if((await this.listActiveRuns()).length)fail();
   const job=await this.getSavedJob(payload.job_id);
   if(job.job_id!==payload.job_id||job.run_as_user_name!==RUNNER||
      !job.settings||await settingsDigest(job.settings)!==registration.canonical_digest)fail();
   const response=await bounded(await fetcher(HOST+'/api/2.2/jobs/run-now',{
    method:'POST',redirect:'error',signal:AbortSignal.timeout(15000),
    headers:{Authorization:'Bearer '+await accessToken(),'Content-Type':'application/json'},
    body:JSON.stringify(payload)
   }),262144);
   if(!id(response.run_id))fail();
   return {run_id:response.run_id};
  },
  async submitOwnerZeroTimeoutPayload(payload,workloadId){
   const check=()=>{
    if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||env.VINCENT_GENERAL_AUTHORIZATION_MODE!=='owner-standing-v1'||!validSubmitPayload(payload))fail();
    const n=payload.tasks[0].notebook_task.base_parameters,plan={operation:payload.tasks[0].task_key,platform:payload.tasks[0].compute.hardware_accelerator==='GPU_1xA10'?'a10g':'rtx6000',repo_commit:payload.git_source.git_commit,notebook_sha256:n.EXPECT_NOTEBOOK_SHA256,config_sha256:n.EXPECT_CONFIG_SHA256,timeout_seconds:payload.timeout_seconds};
    if(!zeroTimeoutGrant(env.VINCENT_GENERAL_ZERO_TIMEOUT_POLICY,workloadId,plan,clock())||Number(n.AUTH_EXPIRES_UNIX)-clock()<payload.timeout_seconds)fail();
   };
   check();
   if((await this.listActiveRuns()).length)fail();
   check();
   const r=await call('submit',null,providerZeroTimeout(payload));
   if(!id(r.run_id))fail();
   return {run_id:r.run_id};
  },
  async submitApprovedPayload(payload){
   // Deployment approval and all launch-path coordination must be independently
   // established by the controller and signed administrator grant before this call.
   if(env.VINCENT_GENERAL_EXECUTION_ENABLED!=='true'||!validSubmitPayload(payload)||
    Number(payload.tasks[0].notebook_task.base_parameters.AUTH_EXPIRES_UNIX)-clock()<payload.timeout_seconds)fail();
   // Last-moment check of the visible active inventory; not a substitute for global lease.
   if((await this.listActiveRuns()).length)fail();
   if(Number(payload.tasks[0].notebook_task.base_parameters.AUTH_EXPIRES_UNIX)-clock()<payload.timeout_seconds)fail();
   const r=await call('submit',null,payload);
   if(!id(r.run_id))fail();
   // No retry of a submit or claim of success on an unrecognized reply.
   return {run_id:r.run_id};
  }
 });
}

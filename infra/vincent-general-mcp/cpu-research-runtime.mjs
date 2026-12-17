// Independent reviewed CPU jobs. Uses the same owner review and shared leases
// as the existing executor, without enabling or invoking a GPU pathway.
import {digestHex} from './file-admission.mjs';
import {isolatedProfile,executeParallelCPU} from './cpu-group-runtime.mjs';
import {reviewedProfile} from './research-runtime.mjs';
import {freeEditionEnrollment} from './general-native-runtime.mjs';
import {A10_RUNNER,A10_REPO} from './general-native-a10-contract.mjs';
const id=x=>Number.isSafeInteger(x)&&x>0;
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).sort().join('|')===keys.slice().sort().join('|');
const pathOK=x=>typeof x==='string'&&/^notebooks\/research\/cpu_[A-Za-z0-9_-]+\.py$/.test(x)&&x.length<=240;
const clock=()=>Math.floor(Date.now()/1000);
const sha=x=>digestHex('SHA-256',x);
export const cpuResearchContract=Object.freeze({workload_id:'research-cpu-v1',workspace:'secondary',accelerator:'CPU',environment_version:'6',timeout_seconds:0,task_timeout_seconds:0,paid_compute:false,automatic_registration:true,parameters:['action','commit','path','ci_run','digest'],actions:['prepare','submit'],request_id:'first 32 hex of review_file digest with dependencies=[]',source:'owner push to research/**, CPU notebook prefix, Vincent-Review trailer and successful pinned workflow'});
export function cpuResearchPolicy(env){
 return env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&env.VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE==='single-owner-v1'&&env.VINCENT_GENERAL_AUTHORIZATION_MODE==='owner-standing-v1'&&!!freeEditionEnrollment(env);
}
export function validCPURequest(a){
 const p=a?.parameters;
 return exact(a,['request_id','workload_id','timeout_seconds','parameters'])&&a.workload_id==='research-cpu-v1'&&[0,600].includes(a.timeout_seconds)&&exact(p,cpuResearchContract.parameters)&&cpuResearchContract.actions.includes(p.action)&&hex(p.commit,40)&&pathOK(p.path)&&id(p.ci_run)&&hex(p.digest,64)&&a.request_id===p.digest.slice(0,32);
}
export function cpuProfileOK(p){
 return !!p&&p.accelerator==='CPU'&&p.timeout_seconds===0&&hex(p.commit,40)&&hex(p.source_sha256,64)&&hex(p.review_digest,64)&&pathOK(p.notebook_path+'.py');
}
export function cpuSettings(p){
 if(!cpuProfileOK(p))throw Error('CPU profile');
 return {name:'Vincent-CPU-'+p.commit.slice(0,16)+'-'+p.source_sha256.slice(0,16),
 run_as:{service_principal_name:A10_RUNNER},git_source:{git_url:A10_REPO,git_provider:'gitHub',git_commit:p.commit},
 timeout_seconds:0,max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'default',spec:{environment_version:'6'}}],
 tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:p.notebook_path},environment_key:'default',
 timeout_seconds:0,max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
}
const canon=x=>Array.isArray(x)?x.map(canon):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canon(x[k])])):x;
export function verifyCPUJob(j,p){
 if(!cpuProfileOK(p)||!id(j?.job_id)||j.run_as_user_name!==A10_RUNNER||j.has_more||j.next_page_token)return false;
 const s=structuredClone(j.settings),t=s?.tasks?.[0];
 if(!t||s.tasks.length!==1)return false;
 const empty=x=>!!x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===0;
 const remove=(o,k,f)=>{if(Object.hasOwn(o,k)&&f(o[k]))delete o[k];};
 for(const o of [s,t]){
  if(!Object.hasOwn(o,'timeout_seconds'))o.timeout_seconds=0;
  for(const k of ['email_notifications','webhook_notifications','notification_settings'])remove(o,k,empty);
 }
 remove(s,'format',x=>x==='MULTI_TASK');
 remove(t,'run_if',x=>x==='ALL_SUCCESS');remove(t,'disabled',x=>x===false);
 for(const k of ['depends_on','libraries'])remove(t,k,x=>Array.isArray(x)&&x.length===0);
 if(t.max_retries===0)remove(t,'min_retry_interval_millis',x=>Number.isSafeInteger(x)&&x>=0);
 if(t.notebook_task)remove(t.notebook_task,'base_parameters',empty);
 return JSON.stringify(canon(s))===JSON.stringify(canon(cpuSettings(p)));
}
export async function executeCPUResearch(env,a,{api,journal,inspect,parallel=null,enabled=cpuResearchPolicy,verify=reviewedProfile}){
 if(!enabled(env)||!validCPURequest(a))return {status:'DENIED'};
 const p=a.parameters;let stage='SOURCE',job_id,run_id;
 try{
  const reviewed=await verify(env,p);
  if(reviewed.commit!==p.commit||reviewed.notebook_path!==p.path.slice(0,-3)||reviewed.review_digest!==p.digest)throw Error('source');
  const isolated=isolatedProfile(env,reviewed);
  if(isolated){
   if(!parallel?.group||!parallel?.shared)return {status:'HOLD_PARALLEL_RUNTIME'};
   return executeParallelCPU(env,p,{api,inspect,enabled,settings:cpuSettings,verifyJob:verifyCPUJob,...parallel,...isolated});
  }
  const profile=Object.freeze({...reviewed,accelerator:'CPU',timeout_seconds:0});
  const settings=cpuSettings(profile);
  // Same source content cannot be submitted twice, even on a new commit.
  const approval_sha256=await sha('vincent-research-cpu-v1:'+profile.source_sha256);
  const approval_id=approval_sha256.slice(0,32);
  stage='READINESS';
  const ready=await inspect(env,api);
  if(ready.status!=='SCOPED_EVIDENCE_VERIFIED'||!ready.runner_verified||!ready.volume_read_write_verified||
     !ready.general_executor_oauth_verified||ready.visible_active_count!==0||!ready.both_registries_idle)
   return {status:'HOLD_READINESS',evidence:ready.status,active:ready.visible_active_count};
  if((await journal.current()).status!=='IDLE')return {status:'HOLD_LEASE'};
  stage='LOOKUP';
  let job=await api.findCPUResearch(settings.name);
  if(job&&(!verifyCPUJob(job,profile)||!await api.researchUnused(job.job_id)))return {status:'HOLD_HISTORY'};
  const info={commit:p.commit,digest:p.digest,accelerator:'CPU',paid_compute:false,job_timeout_seconds:0,task_timeout_seconds:0};
  if(p.action==='prepare')return {status:'READY',...info,existing_job_id:job?.job_id??null,compute_submitted:false};
  if((await api.listActiveRuns()).length)return {status:'HOLD_ACTIVE_RUN'};
  stage='RESERVE';
  const claim=await journal.reserve({approval:{approval_id,approval_sha256,verified:true,expires:clock()+300},now:clock(),
   inventory:{account:'secondary',project:'vincent',complete:true,observed_at:clock(),unresolved_submission:false,unresolved_cancellation:false,runs:[]},research:true});
  if(claim.status!=='RESERVED')return {status:'HOLD_RESERVATION',reason:claim.status};
  stage='CREATE';
  job_id=job?.job_id??await api.createCPUResearch(profile);
  stage='READBACK';
  job=await api.findCPUResearch(settings.name);
  if(!id(job_id)||job?.job_id!==job_id||!verifyCPUJob(job,profile))return {status:'HOLD_READBACK',job_id};
  if(!await api.researchUnused(job_id)||(await api.listActiveRuns()).length||!enabled(env))return {status:'HOLD_HISTORY',job_id};
  stage='MARK';
  if((await journal.markSubmissionUncertain({approval_id,now:clock()})).status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE',job_id};
  stage='SUBMISSION';
  run_id=await api.startCPUResearch(job_id,profile,approval_sha256);
  if(!id(run_id))throw Error('receipt');
  stage='REGISTRATION';
  if((await journal.registerObservedRun({approval_id,approval_sha256,run_id})).status!=='TRACKING')throw Error('journal');
  stage='MONITOR';
  const run=await api.getRun(run_id),t=run.tasks?.[0];
  if(run.run_id!==run_id||run.job_id!==job_id||run.tasks?.length!==1||t.task_key!=='vincent'||t.notebook_task?.notebook_path!==profile.notebook_path||
    t.compute?.hardware_accelerator||(run.git_source?.git_commit&&run.git_source.git_commit!==p.commit))throw Error('identity');
  return {status:'SUBMITTED',...info,job_id,run_id,task_run_id:t.run_id,registered:true,settings_verified:true,state:run.state?.life_cycle_state};
 }catch(e){return {status:'HOLD_'+stage,job_id,run_id,http_status:e.httpStatus??null};}
}
